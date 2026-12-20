#
# Copyright (c) 2026, LimOps
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""LimOps Realtime speech-to-speech service.

LimOps Realtime runs the whole voice loop on its side: noise reduction, turn
detection, speech recognition, the model and speech synthesis. It follows the
OpenAI Realtime protocol, so :class:`LimOpsRealtimeLLMService` builds on
:class:`~pipecat.services.openai.realtime.llm.OpenAIRealtimeLLMService`.
"""

import uuid
from dataclasses import dataclass
from typing import Any

from loguru import logger
from pipecat.frames.frames import (
    Frame,
    InputImageRawFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregator
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.openai.realtime import events
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.text.base_text_aggregator import TextType
from websockets.exceptions import ConnectionClosed

from pipecat_limops.adapter import LimOpsRealtimeLLMAdapter

# The errors after which the server closes the connection. The session carries
# on after any other.
_TERMINAL_ERROR_CODES = ("session_closed", "session_unavailable")


class _SpokenItem(events.ConversationItem):
    """An assistant message for the API to speak as written."""

    speak: bool = True


class _SpeakEvent(events.ConversationItemCreateEvent):
    """Request to speak a text as written, as a response of its own."""

    item: _SpokenItem


@dataclass
class LimOpsRealtimeLLMSettings(OpenAIRealtimeLLMService.Settings):
    """Settings for LimOpsRealtimeLLMService."""

    pass


class LimOpsRealtimeLLMService(OpenAIRealtimeLLMService):
    """LimOps Realtime speech-to-speech service.

    Replaces speech-to-text, the LLM and text-to-speech in a pipeline.
    Function calling, interruptions, transcripts and locally-driven turns work
    as for :class:`~pipecat.services.openai.realtime.llm.OpenAIRealtimeLLMService`.

    A ``TTSSpeakFrame`` is spoken as written, in the session's voice, without
    the model, after the response being spoken if there is one. The model knows
    what was said, even with ``append_to_context=False``, which keeps the text
    out of the ``LLMContext`` only. With text output, the frame goes on to the
    pipeline's TTS service instead.

    Without a language in the session properties, the agent starts in French,
    then follows the language of the user.

    The API takes no images, so image frames are not sent.

    An error the session survives is pushed as a non-fatal error. When the
    session ends unexpectedly, the service pushes a permanent error.

    The model answers from the API's own conversation. Messages added with an
    ``LLMMessagesAppendFrame`` go there too, but with this version of Pipecat
    an ``LLMMessagesUpdateFrame`` or an ``LLMMessagesTransformFrame`` only
    changes the ``LLMContext``.

    Example::

        from pipecat_limops import LimOpsRealtimeLLMService
        from pipecat.services.openai.realtime.events import (
            AudioConfiguration,
            AudioInput,
            AudioOutput,
            InputAudioTranscription,
            SessionProperties,
        )

        llm = LimOpsRealtimeLLMService(
            api_key=os.getenv("LIMOPS_API_KEY"),
            settings=LimOpsRealtimeLLMService.Settings(
                system_instruction="You are a helpful assistant.",
                session_properties=SessionProperties(
                    audio=AudioConfiguration(
                        input=AudioInput(transcription=InputAudioTranscription(language="fr")),
                        output=AudioOutput(voice="limops"),
                    ),
                ),
            ),
        )
    """

    Settings = LimOpsRealtimeLLMSettings
    _settings: Settings

    adapter_class = LimOpsRealtimeLLMAdapter

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "wss://realtime.limops.net/v1/realtime",
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the LimOps Realtime service.

        Args:
            api_key: LimOps API key.
            base_url: WebSocket base URL for the API.
            settings: Session settings. Defaults to the ``limops-realtime``
                model and the server's default voice.
            **kwargs: Additional arguments passed to the parent
                :class:`~pipecat.services.openai.realtime.llm.OpenAIRealtimeLLMService`.
        """
        default_settings = self.Settings(
            model="limops-realtime",
            session_properties=events.SessionProperties(),
        )
        if settings is not None:
            default_settings.apply_update(settings)
        super().__init__(api_key=api_key, base_url=base_url, settings=default_settings, **kwargs)

        # Whether the API answered the user before the app ran the model.
        self._user_has_spoken = False
        # Whether the conversation was set up for a spoken text, and the model
        # hasn't been run since.
        self._set_up_without_response = False
        # Texts to speak, one at a time, once the session is ready and no
        # response is active.
        self._texts_to_speak: list[TTSSpeakFrame] = []
        # The item id of the text sent to be spoken, until its response is done.
        self._spoken_item_id: str | None = None
        # Whether that text stays out of the context.
        self._spoken_outside_context = False
        # Whether response.created has come for a response that isn't done.
        self._response_open = False
        # Whether the open response speaks the text sent. None until its first
        # item tells.
        self._response_speaks_text: bool | None = False
        # event_ids of the latest requests, which an error names.
        self._response_create_event_id: str | None = None
        self._session_update_event_id: str | None = None
        # The message of the error that ended the session, if one did.
        self._end_reason: str | None = None
        # Whether the API refused the session's settings.
        self._settings_refused = False
        self._image_warning_logged = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames from the pipeline.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        if isinstance(frame, TTSSpeakFrame) and self._is_modality_enabled("audio"):
            if frame.text.strip():
                self._texts_to_speak.append(frame)
                await self._speak_next_text()
            return
        if isinstance(frame, LLMContextFrame) and self._context is None and self._user_has_spoken:
            # The conversation is under way, so this context isn't there to
            # start it. The session only lacks its tools.
            self._context = frame.context
            self._llm_needs_conversation_setup = False
            await self._process_completed_function_calls(send_new_results=False)
            await self._send_session_update()
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and self._set_up_without_response:
            # The app runs the model for the first time. The base class creates
            # no response, as the conversation is set up already.
            self._set_up_without_response = False
            if direction == FrameDirection.DOWNSTREAM:
                await self._create_response()

    async def _handle_evt_audio_transcript_delta(self, evt):
        if not (self._spoken_outside_context and evt.item_id == self._spoken_item_id):
            await super()._handle_evt_audio_transcript_delta(evt)
        elif evt.delta:
            tts_text_frame = TTSTextFrame(evt.delta, text_type=TextType.SENTENCE)
            tts_text_frame.includes_inter_frame_spaces = True
            for frame in (LLMTextFrame(evt.delta), tts_text_frame):
                frame.append_to_context = False
                await self.push_frame(frame)

    async def send_client_event(self, event: events.ClientEvent):
        """Send a client event to the LimOps Realtime API.

        Args:
            event: The client event to send.
        """
        if isinstance(event, events.ResponseCreateEvent):
            self._response_create_event_id = event.event_id
        elif isinstance(event, events.SessionUpdateEvent):
            self._session_update_event_id = event.event_id
        await super().send_client_event(event)

    async def _speak_next_text(self):
        """Have the API speak the next text, unless a response is active."""
        # A voice can't change once the API has spoken, so a text waits for the
        # session to be configured.
        if not self._texts_to_speak or not self._api_session_ready or self._response_active:
            return
        frame = self._texts_to_speak.pop(0)
        # The text is spoken as a response of its own.
        self._response_active = True
        await self._set_up_conversation()
        item = _SpokenItem(
            id=f"speak_{uuid.uuid4().hex}",
            type="message",
            role="assistant",
            content=[events.ItemContent(type="output_text", text=frame.text)],
        )
        self._spoken_item_id = item.id
        self._spoken_outside_context = not frame.append_to_context
        await self.send_client_event(_SpeakEvent(event_id=item.id, item=item))

    async def _set_up_conversation(self):
        """Set the conversation up from the context, for a text spoken before the model has run.

        The model answers the user once the text is spoken, so it needs the
        context's messages and tools by then.
        """
        if self._context is not None or self._user_has_spoken:
            return
        context = self._find_context()
        if context is None:
            return
        self._context = context
        self._sync_registered_tool_handlers(context.tools)
        self._set_up_without_response = True
        await self._process_completed_function_calls(send_new_results=False)
        params = await self.get_llm_adapter().get_llm_invocation_params(context)
        for item in params["messages"]:
            self._messages_added_manually[item.id] = True
            await self.send_client_event(events.ConversationItemCreateEvent(item=item))
        await self._send_session_update()
        self._llm_needs_conversation_setup = False

    def _find_context(self) -> LLMContext | None:
        """Get the context of the aggregator that comes before this service in the pipeline."""
        processor: FrameProcessor | None = self.previous
        while processor is not None:
            if isinstance(processor, LLMContextAggregator):
                return processor.context
            processor = processor.previous
        return None

    async def _send_tool_result(self, tool_call_id: str, result: str | None):
        if tool_call_id in self._open_function_calls:
            await super()._send_tool_result(tool_call_id, result)
        else:
            # The API only takes the result of a call it is waiting on.
            await self._send_message_item(f"Result of function call {tool_call_id}: {result}")

    async def _settle_response(self):
        """Move on from a response that is over or won't come.

        The next text is spoken, or else the response owed is created.
        """
        self._response_active = bool(
            self._response_open or self._spoken_item_id or self._response_create_event_id
        )
        await self._speak_next_text()
        if self._response_create_owed and not self._response_active:
            self._response_create_owed = False
            await self._create_response()

    async def _handle_interruption(self):
        self._texts_to_speak = [frame for frame in self._texts_to_speak if not frame.interruptible]
        await super()._handle_interruption()

    async def _handle_evt_session_updated(self, evt):
        await super()._handle_evt_session_updated(evt)
        await self._speak_next_text()

    async def _handle_evt_response_created(self, evt):
        self._response_active = True
        self._response_open = True
        if self._spoken_item_id:
            # The event doesn't say whether the response speaks the text or
            # answers the user. Its first item does.
            self._response_speaks_text = None
        else:
            self._note_response_answers()

    def _note_response_answers(self):
        """Note that the open response answers what the conversation holds."""
        self._response_speaks_text = False
        self._response_create_event_id = None
        self._results_awaiting_response = False

    async def _handle_evt_conversation_item_added(self, evt):
        item = evt.item
        if item.role == "user" and item.id not in self._messages_added_manually:
            # The user's turn runs the model, so the context frame that follows
            # it isn't a first run the app asks for.
            self._set_up_without_response = False
            self._user_has_spoken = True
        if self._response_speaks_text is None:
            if item.id == self._spoken_item_id:
                self._response_speaks_text = True
            elif item.id not in self._messages_added_manually and (
                item.role == "assistant" or item.type == "function_call"
            ):
                self._note_response_answers()
        await super()._handle_evt_conversation_item_added(evt)

    async def _handle_evt_response_done(self, evt):
        # A text cancelled before it was spoken has no item.
        spoke_text = self._response_speaks_text is not False
        owed = self._response_create_owed
        if spoke_text:
            self._spoken_item_id = None
            # The text answered nothing, so a response owed behind it still is.
            self._response_create_owed = False
        else:
            self._response_create_event_id = None
        self._response_open = False
        self._response_speaks_text = False
        await super()._handle_evt_response_done(evt)
        if spoke_text:
            self._response_create_owed = owed
        await self._settle_response()

    async def _maybe_handle_evt_retrieve_conversation_item_error(self, evt: events.ErrorEvent):
        # The base class calls this first for each error, and ends the session
        # when it returns False.
        if (evt.error.event_id or "").startswith("rci_"):
            # The API has no code of its own for this one.
            evt.error.code = "item_retrieve_invalid_item_id"
            return await super()._maybe_handle_evt_retrieve_conversation_item_error(evt)
        return not await self._error_ends_session(evt)

    async def _handle_evt_error(self, evt):
        # The error is reported already.
        pass

    async def _error_ends_session(self, evt: events.ErrorEvent) -> bool:
        """Handle an error event, and return whether the session ends with it."""
        error = evt.error
        if error.code in _TERMINAL_ERROR_CODES:
            self._end_reason = error.message
            return True
        if error.event_id == self._session_update_event_id and not self._api_session_ready:
            # The same settings would be refused again.
            self._settings_refused = True
            await self.push_error(
                error_msg=f"LimOps Realtime refused the session settings: {error.message}",
                category=ErrorCategory.INVALID_REQUEST,
            )
            return True
        if error.code == "conversation_already_has_active_response":
            logger.debug(f"{self} {error.message}")
            self._response_create_event_id = None
            self._response_create_owed = True
            return False

        await self.push_error(error_msg=f"LimOps Realtime error: {error.message}")
        # Some errors don't name the request they answer.
        unnamed = error.code == "command_failed" and not self._response_open
        if self._spoken_item_id and (unnamed or error.event_id == self._spoken_item_id):
            self._spoken_item_id = None
        elif self._response_create_event_id and (
            unnamed or error.event_id == self._response_create_event_id
        ):
            self._response_create_event_id = None
            await self.stop_all_metrics()
            await self.push_frame(LLMFullResponseEndFrame())
        else:
            return False
        await self._settle_response()
        return False

    async def _receive_task_handler(self):
        closed: ConnectionClosed | None = None
        try:
            await super()._receive_task_handler()
        except ConnectionClosed as e:
            closed = e
        if self._disconnecting or not self._websocket:
            return
        websocket: Any = self._websocket
        self._websocket = None
        await self._end_session()
        try:
            await websocket.close()
        except Exception as e:
            logger.debug(f"{self} error closing the connection: {e}")
        if not self._settings_refused:
            reason = self._end_reason or (str(closed) if closed else "connection closed")
            await self.push_error(
                error_msg=f"LimOps Realtime session ended: {reason}",
                exception=closed,
                force_treat_as_permanent=True,
            )

    async def _end_session(self):
        """Settle what the ended session left open."""
        self._api_session_ready = False
        if self._current_audio_response:
            self._current_audio_response = None
            await self.push_frame(TTSStoppedFrame())
        if self._response_open or self._response_create_event_id:
            await self.push_frame(LLMFullResponseEndFrame())
        await self.stop_all_metrics()
        self._current_assistant_response = None
        self._open_function_calls = set()
        self._response_active = False
        self._response_create_owed = False
        self._reset_session_state()
        futures = self._retrieve_conversation_item_futures
        self._retrieve_conversation_item_futures = {}
        for future in (future for waiting in futures.values() for future in waiting):
            if not future.done():
                future.set_exception(Exception("LimOps Realtime session ended"))

    def _reset_session_state(self):
        self._texts_to_speak = []
        self._spoken_item_id = None
        self._response_open = False
        self._response_speaks_text = False
        self._response_create_event_id = None
        self._user_has_spoken = False

    async def _connect(self):
        self._end_reason = None
        self._settings_refused = False
        await super()._connect()

    async def _disconnect(self):
        await super()._disconnect()
        self._reset_session_state()

    async def _send_user_video(self, frame: InputImageRawFrame):
        if not self._image_warning_logged:
            logger.warning(f"{self}: LimOps Realtime takes no images; ignoring image frames")
            self._image_warning_logged = True
