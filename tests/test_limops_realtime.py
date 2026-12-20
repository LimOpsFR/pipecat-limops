#
# Copyright (c) 2026, LimOps
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for what LimOpsRealtimeLLMService does differently from OpenAIRealtimeLLMService."""

import asyncio
import base64
import json

import pytest
from openai_realtime_helpers import (
    SESSION_CREATED,
    SESSION_UPDATED,
    FakeRealtimeServer,
    ServerEventFrame,
    ServerEventSender,
    run_realtime,
)
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InputImageRawFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMRunFrame,
    TextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.services.openai.realtime import events
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.errors import ErrorCategory

from pipecat_limops import LimOpsRealtimeLLMService

PAUSE = SleepFrame(sleep=0.02)


def _service(**session_properties) -> LimOpsRealtimeLLMService:
    return LimOpsRealtimeLLMService(
        api_key="test",
        settings=LimOpsRealtimeLLMService.Settings(
            session_properties=events.SessionProperties(**session_properties)
        ),
    )


def _server(**answers) -> FakeRealtimeServer:
    return FakeRealtimeServer(
        greeting=[SESSION_CREATED], answers={"session.update": [SESSION_UPDATED], **answers}
    )


def _context(*messages, **kwargs) -> LLMContextFrame:
    return LLMContextFrame(context=LLMContext(list(messages), **kwargs))


def _response(event_type: str, status: str = "in_progress") -> ServerEventFrame:
    return ServerEventFrame(
        {
            "type": event_type,
            "response": {
                "id": "resp_1",
                "object": "realtime.response",
                "status": status,
                "status_details": None,
                "output": [],
                "usage": None,
            },
        }
    )


CREATED = _response("response.created")
DONE = _response("response.done", "completed")
CANCELLED = _response("response.done", "cancelled")


def _item_added(item_id: str) -> ServerEventFrame:
    return ServerEventFrame(
        {
            "type": "conversation.item.added",
            "previous_item_id": None,
            "item": {"id": item_id, "type": "message", "role": "assistant", "content": []},
        }
    )


def _error(code: str, event_id: str | None = None) -> ServerEventFrame:
    return ServerEventFrame(
        {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "code": code,
                "message": f"{code} happened",
                "event_id": event_id,
            },
        }
    )


class SpeakingServer(FakeRealtimeServer):
    """A server that speaks each text it is asked to, as a response of its own."""

    def __init__(self):
        super().__init__(greeting=[SESSION_CREATED], answers={"session.update": [SESSION_UPDATED]})

    async def connect(self, *args, **kwargs):
        connection = await super().connect(*args, **kwargs)
        send = connection.send

        async def send_and_speak(message: str):
            await send(message)
            item = json.loads(message).get("item") or {}
            if item.get("speak"):
                delta = {"item_id": item["id"], "response_id": "resp_1"}
                delta |= {"output_index": 0, "content_index": 0}
                audio = base64.b64encode(bytes(480)).decode()
                text = item["content"][0]["text"]
                connection.receive(CREATED.event)
                connection.receive(_item_added(item["id"]).event)
                connection.receive(
                    {"type": "response.output_audio_transcript.delta", "delta": text, **delta}
                )
                connection.receive({"type": "response.output_audio.delta", "delta": audio, **delta})
                connection.receive(DONE.event)

        connection.send = send_and_speak
        return connection


def _created_items(server: FakeRealtimeServer) -> list[dict]:
    return [e["item"] for e in server.events("conversation.item.create")]


def _spoken(server: FakeRealtimeServer) -> list[str]:
    return [i["content"][0]["text"] for i in _created_items(server) if i.get("speak")]


def _of(frames, frame_type) -> list:
    return [f for f in frames if isinstance(f, frame_type)]


@pytest.mark.asyncio
async def test_the_session_connects_to_the_limops_model():
    server = _server()
    await run_realtime(_service(), server, [PAUSE])

    (connection,) = server.connections
    assert connection.uri == "wss://realtime.limops.net/v1/realtime?model=limops-realtime"
    assert connection.headers == {"Authorization": "Bearer test"}


@pytest.mark.asyncio
async def test_a_text_is_spoken_as_written_and_recorded():
    server = SpeakingServer()
    down, _ = await run_realtime(_service(), server, [PAUSE, TTSSpeakFrame("Hello!"), PAUSE])

    assert _spoken(server) == ["Hello!"]
    assert _of(down, TTSAudioRawFrame)
    (text,) = _of(down, TTSTextFrame)
    assert (text.text, text.append_to_context) == ("Hello!", True)
    assert not _of(down, TTSSpeakFrame)


@pytest.mark.asyncio
async def test_a_text_can_stay_out_of_the_context():
    server = SpeakingServer()
    down, _ = await run_realtime(
        _service(),
        server,
        [
            PAUSE,
            TTSSpeakFrame("Wait.", append_to_context=False),
            PAUSE,
            TTSSpeakFrame("Hi."),
            PAUSE,
        ],
    )

    recorded = [(f.text, f.append_to_context) for f in _of(down, TTSTextFrame)]
    assert recorded == [("Wait.", False), ("Hi.", True)]


@pytest.mark.asyncio
async def test_a_text_kept_out_of_the_context_leaves_other_texts_in():
    down, _ = await run_realtime(
        _service(),
        SpeakingServer(),
        [
            PAUSE,
            TTSSpeakFrame("Wait.", append_to_context=False),
            PAUSE,
            TextFrame("From the app."),
            PAUSE,
        ],
    )

    [text] = [f for f in down if type(f) is TextFrame]
    assert text.append_to_context


@pytest.mark.asyncio
async def test_a_text_waits_for_the_session_to_be_configured():
    server = FakeRealtimeServer(greeting=[SESSION_CREATED])
    await run_realtime(_service(), server, [PAUSE, TTSSpeakFrame("Hello!"), PAUSE])
    assert _spoken(server) == []

    server = FakeRealtimeServer(greeting=[SESSION_CREATED])
    await run_realtime(
        _service(),
        server,
        [PAUSE, TTSSpeakFrame("Hello!"), ServerEventFrame(SESSION_UPDATED), PAUSE],
    )
    assert _spoken(server) == ["Hello!"]


@pytest.mark.asyncio
async def test_texts_wait_for_the_response_before_them():
    server = SpeakingServer()
    frames = [PAUSE, _context({"role": "user", "content": "Hi"}), PAUSE, CREATED, PAUSE]
    frames += [TTSSpeakFrame("One."), TTSSpeakFrame("Two."), PAUSE]
    await run_realtime(_service(), server, frames)
    assert _spoken(server) == []

    server = SpeakingServer()
    await run_realtime(_service(), server, [*frames, DONE, PAUSE])
    assert _spoken(server) == ["One.", "Two."]


@pytest.mark.asyncio
async def test_an_interruption_drops_the_texts_waiting():
    server = SpeakingServer()
    last_words = TTSSpeakFrame("Goodbye.")
    last_words.interruptible = False
    await run_realtime(
        _service(),
        server,
        [
            *(PAUSE, _context({"role": "user", "content": "Hi"}), PAUSE, CREATED, PAUSE),
            *(TTSSpeakFrame("Dropped."), last_words, PAUSE, InterruptionFrame(), PAUSE),
            *(CANCELLED, PAUSE),
        ],
    )
    assert _spoken(server) == ["Goodbye."]


@pytest.mark.asyncio
async def test_a_text_spoken_first_sets_the_conversation_up_for_the_answer():
    async def get_weather(params, city: str):
        """Get the weather.

        Args:
            city: The city.
        """

    context = LLMContext([{"role": "user", "content": "I am Ada."}], [get_weather])
    server = SpeakingServer()
    await run_realtime(_service(), server, [PAUSE, TTSSpeakFrame("Hello!"), PAUSE], context=context)

    assert [i["content"][0]["text"] for i in _created_items(server)] == ["I am Ada.", "Hello!"]
    assert [t["name"] for t in server.events("session.update")[-1]["session"]["tools"]] == [
        "get_weather"
    ]
    assert server.events("response.create") == []


@pytest.mark.asyncio
async def test_the_first_run_after_a_text_gets_a_response():
    context = LLMContext([{"role": "developer", "content": "Ask for a name."}])
    server = SpeakingServer()
    await run_realtime(
        _service(),
        server,
        [
            PAUSE,
            TTSSpeakFrame("This call is recorded."),
            LLMRunFrame(),
            PAUSE,
        ],
        context=context,
    )

    assert server.sent_types("conversation.item.create", "response.create") == [
        "conversation.item.create",
        "conversation.item.create",
        "response.create",
    ]


@pytest.mark.asyncio
async def test_the_turn_after_a_text_gets_one_response():
    """The API answers the user's turn itself, then the result of the function it called."""

    async def get_hours(params):
        """Get the opening hours."""
        await asyncio.sleep(0.1)
        await params.result_callback("9 to 5")

    service = _service()
    server = SpeakingServer()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(LLMContext(tools=[get_hours]))
    user_item = {"id": "user_1", "type": "message", "role": "user", "content": []}
    call = {"id": "fc_1", "type": "function_call", "call_id": "call_1", "name": "get_hours"}
    server_events = [
        {"type": "input_audio_buffer.speech_started", "audio_start_ms": 0, "item_id": "user_1"},
        {"type": "input_audio_buffer.speech_stopped", "audio_end_ms": 500, "item_id": "user_1"},
        {"type": "conversation.item.added", "previous_item_id": None, "item": user_item},
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "item_id": "user_1",
            "content_index": 0,
            "transcript": "When do you open?",
        },
        CREATED.event,
        {
            "type": "conversation.item.added",
            "previous_item_id": "user_1",
            "item": call | {"arguments": ""},
        },
        {
            "type": "response.function_call_arguments.done",
            "call_id": "call_1",
            "arguments": "{}",
            "item_id": "fc_1",
            "output_index": 0,
            "response_id": "resp_1",
        },
        DONE.event,
    ]
    frames: list[Frame] = [PAUSE, TTSSpeakFrame("Hello!"), PAUSE]
    for event in server_events:
        frames += [ServerEventFrame(event), PAUSE]
    with server.serving():
        await run_test(
            Pipeline([user_aggregator, service, ServerEventSender(server), assistant_aggregator]),
            frames_to_send=[*frames, SleepFrame(sleep=0.3)],
        )

    sent = server.sent_types("conversation.item.create", "response.create")
    assert sent == ["conversation.item.create", "conversation.item.create", "response.create"]
    assert _created_items(server)[-1]["type"] == "function_call_output"


@pytest.mark.asyncio
async def test_text_output_leaves_a_text_to_the_tts_service():
    server = _server()
    down, _ = await run_realtime(
        _service(output_modalities=["text"]), server, [PAUSE, TTSSpeakFrame("Hello!"), PAUSE]
    )

    assert _spoken(server) == []
    assert len(_of(down, TTSSpeakFrame)) == 1


@pytest.mark.asyncio
async def test_the_function_calls_of_a_history_go_in_as_system_messages():
    call = {"name": "book", "arguments": '{"size": 2}'}
    server = _server()
    await run_realtime(
        _service(),
        server,
        [
            PAUSE,
            _context(
                {"role": "user", "content": "Book a table."},
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "call_1", "type": "function", "function": call}],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "booked"},
            ),
            PAUSE,
        ],
    )

    items = _created_items(server)
    assert [(i["type"], i["role"]) for i in items] == [
        ("message", "user"),
        ("message", "system"),
        ("message", "system"),
    ]
    call_text, result_text = (i["content"][0]["text"] for i in items[1:])
    assert "call_1" in call_text and 'book({"size": 2})' in call_text
    assert "call_1" in result_text and "booked" in result_text


@pytest.mark.asyncio
async def test_an_error_the_session_survives_is_not_permanent():
    service = _service()
    down, up = await run_realtime(
        service,
        SpeakingServer(),
        [PAUSE, _error("invalid_value"), PAUSE, TTSSpeakFrame("Still here."), PAUSE],
    )

    (error,) = _of(up, ErrorFrame)
    assert "invalid_value happened" in error.error
    assert service.is_usable
    assert _of(down, TTSTextFrame)


@pytest.mark.asyncio
async def test_a_refused_response_ends_and_lets_the_next_text_through():
    class RefusingServer(SpeakingServer):
        async def connect(self, *args, **kwargs):
            connection = await super().connect(*args, **kwargs)
            send = connection.send

            async def send_and_refuse(message: str):
                await send(message)
                event = json.loads(message)
                if event["type"] == "response.create":
                    connection.receive(_error("invalid_value", event["event_id"]).event)

            connection.send = send_and_refuse
            return connection

    server = RefusingServer()
    down, _ = await run_realtime(
        _service(),
        server,
        [PAUSE, _context({"role": "user", "content": "Hi"}), PAUSE, TTSSpeakFrame("Sorry."), PAUSE],
    )

    assert _spoken(server) == ["Sorry."]
    assert len(_of(down, LLMFullResponseStartFrame)) == len(_of(down, LLMFullResponseEndFrame))


@pytest.mark.parametrize("code", ["session_closed", "session_unavailable"])
@pytest.mark.asyncio
async def test_the_end_of_the_session_is_a_permanent_error(code):
    service = _service()
    server = _server()
    _, up = await run_realtime(service, server, [PAUSE, _error(code), PAUSE])

    (error,) = _of(up, ErrorFrame)
    assert f"{code} happened" in error.error
    assert not service.is_usable


@pytest.mark.asyncio
async def test_refused_session_settings_are_an_invalid_request():
    class RefusingServer(FakeRealtimeServer):
        async def connect(self, *args, **kwargs):
            connection = await super().connect(*args, **kwargs)
            send = connection.send

            async def send_and_refuse(message: str):
                await send(message)
                event = json.loads(message)
                if event["type"] == "session.update":
                    connection.receive(_error("invalid_value", event["event_id"]).event)

            connection.send = send_and_refuse
            return connection

    service = _service()
    _, up = await run_realtime(service, RefusingServer(greeting=[SESSION_CREATED]), [PAUSE, PAUSE])

    (error,) = _of(up, ErrorFrame)
    assert error.category == ErrorCategory.INVALID_REQUEST
    assert not service.is_usable


@pytest.mark.asyncio
async def test_images_are_not_sent():
    server = _server()
    image = InputImageRawFrame(image=bytes(12), size=(2, 2), format="RGB")
    await run_realtime(_service(), server, [PAUSE, image, PAUSE])

    assert _created_items(server) == []


@pytest.mark.asyncio
async def test_the_context_of_a_conversation_under_way_is_not_sent_again():
    """The user spoke before the app ran the model, so the API has the conversation already."""

    async def get_weather(params):
        """Get the weather."""

    said = {"id": "user_1", "type": "message", "role": "user", "content": []}
    added = {"type": "conversation.item.added", "previous_item_id": None, "item": said}
    server = _server()
    await run_realtime(
        _service(),
        server,
        [
            PAUSE,
            ServerEventFrame(added),
            CREATED,
            DONE,
            PAUSE,
            _context({"role": "user", "content": "Hi"}, tools=[get_weather]),
            PAUSE,
        ],
    )

    assert server.sent_types("conversation.item.create", "response.create") == []
    assert [t["name"] for t in server.events("session.update")[-1]["session"]["tools"]] == [
        "get_weather"
    ]


@pytest.mark.asyncio
async def test_a_result_the_api_is_not_waiting_on_goes_in_as_a_system_message():
    question = {"role": "user", "content": "Hi"}
    result = {"role": "tool", "tool_call_id": "call_1", "content": "booked"}
    server = _server()
    await run_realtime(
        _service(), server, [PAUSE, _context(question), PAUSE, _context(question, result), PAUSE]
    )

    item = _created_items(server)[-1]
    assert (item["type"], item["role"]) == ("message", "system")
    assert "booked" in item["content"][0]["text"]


@pytest.mark.asyncio
async def test_a_history_keeps_the_role_of_each_message():
    server = _server()
    context = _context(
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "developer", "content": "Go on."},
    )
    await run_realtime(_service(), server, [PAUSE, context, PAUSE])

    assert [(i["role"], i["content"][0]["type"]) for i in _created_items(server)] == [
        ("user", "input_text"),
        ("assistant", "output_text"),
        ("system", "input_text"),
    ]
    assert server.events("session.update")[-1]["session"]["instructions"] == "Be brief."
