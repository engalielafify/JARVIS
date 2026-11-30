# Claude controller tests

Tests for the Claude backend (`claude_llm.py`) and the HuggingGPT stages in
`awesome_chat.py` that use it: task planning, model selection and response
generation. The Anthropic client is mocked, so no API key, network or GPU is
needed.

The end-to-end run through all four stages is `../test_claude_pipeline.py`
(it can also call the real API with `--live`). The tests here go stage by stage
and cover the error and fallback paths. Running `python -m pytest` from
`hugginggpt/server` collects both.

```bash
cd hugginggpt/server
pip install -r tests/requirements.txt
python -m pytest            # both suites
python -m pytest tests      # just this one
```

How it works:

- `FakeAnthropic` in `conftest.py` records every `beta.messages.create` call
  and answers from a handler, so tests can check what was sent and choose what
  comes back. `stage_of()` tells the stages apart by their structured-output
  schema.
- `awesome_chat` is imported once from a scratch directory that holds a copy
  of `configs/config.claude.yaml` (under the name `config.gradio.yaml`, which
  is the config the module loads when it is imported rather than run).
- `requests.get` and `requests.post` raise during tests, so anything that
  would reach the network fails instead of hanging.
