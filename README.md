# LimOps service for Pipecat

Use the [LimOps Realtime API](https://www.limops.net/api/docs/realtime) as the speech-to-speech
service of a [Pipecat](https://www.pipecat.ai/) pipeline. LimOps detects turns, transcribes the user,
runs the model and speaks the reply, in 15 languages, with function calling and interruptions.

This package is maintained by LimOps.

## Installation

```bash
pip install pipecat-limops
```

Tested with Pipecat 1.18.0 and 1.19.0.

## Prerequisites

1. [Create a LimOps account](https://www.limops.net/inscription).
2. [Create an API key](https://www.limops.net/settings/api-tokens) with the `voiceai:realtime` scope, which isn't granted by default.
3. Set it as `LIMOPS_API_KEY` in your environment.

The voices, languages and events are in the [API documentation](https://www.limops.net/api/docs/realtime).

## Usage

```python
import os

from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.services.openai.realtime.events import (
    AudioConfiguration,
    AudioInput,
    AudioOutput,
    InputAudioTranscription,
    SessionProperties,
)
from pipecat_limops import LimOpsRealtimeLLMService

llm = LimOpsRealtimeLLMService(
    api_key=os.environ["LIMOPS_API_KEY"],
    settings=LimOpsRealtimeLLMService.Settings(
        system_instruction="You are a helpful assistant.",
        session_properties=SessionProperties(
            audio=AudioConfiguration(
                input=AudioInput(transcription=InputAudioTranscription(language="en")),
                output=AudioOutput(voice="limops"),
            ),
        ),
    ),
)

context = LLMContext()
user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)

pipeline = Pipeline(
    [transport.input(), user_aggregator, llm, transport.output(), assistant_aggregator]
)
```

The pipeline needs no speech-to-text, text-to-speech or VAD. Set `language` to the language the agent
starts in. Without it, the agent starts in French, then follows the language of the user.

### Speak a fixed text

Queue a `TTSSpeakFrame` to have a text spoken as written, in the session's voice:

```python
await worker.queue_frame(TTSSpeakFrame("Hello, how can I help you?"))
```

It is spoken after the reply in progress, if there is one, and the model knows what was said.

## Run the example

[`examples/realtime-limops.py`](examples/realtime-limops.py) talks and calls functions:

```bash
export LIMOPS_API_KEY=...
uv run --with "pipecat-ai[runner,webrtc]" examples/realtime-limops.py -t webrtc
```

Then open http://localhost:7860/client. To build your own agent, start from
[limops-realtime-pipecat-starter](https://github.com/LimOpsFR/limops-realtime-pipecat-starter).

## Good to know

- **Changes to the context**: the model sees the messages you add with an `LLMMessagesAppendFrame`. An
  `LLMMessagesUpdateFrame` or an `LLMMessagesTransformFrame` only changes the `LLMContext`.
- **Function calls of a history**: the API only takes the calls that its model makes, so those of a
  restored conversation, and their results, go in as system messages.
- **Images**: they are ignored, with a warning.
- **Session length**: the API ends a session after one hour. The service then pushes a permanent error.

## Development

```bash
uv run pytest
```

## License

[BSD 2-Clause](LICENSE)
