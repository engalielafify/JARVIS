"""End-to-end check of HuggingGPT with Claude as the controller.

Runs awesome_chat.chat_huggingface() with configs/config.claude.yaml through all
four stages: task planning, model selection, task execution and response
generation. Hugging Face calls are mocked. The Anthropic API is mocked too, unless
you pass --live (or set CLAUDE_LIVE=1), which sends real requests to Claude using
ANTHROPIC_API_KEY or an `ant auth login` profile.

    cd hugginggpt/server
    python test_claude_pipeline.py          # mocked
    python test_claude_pipeline.py --live   # real Claude calls, mocked Hugging Face
    pytest test_claude_pipeline.py          # mocked, as a test

The heavy model-serving dependencies (diffusers, pydub, tiktoken) are stubbed, so
this only needs: anthropic, pydantic, flask, flask_cors, waitress, pillow, pyyaml,
requests.
"""

import json
import os
import runpy
import sys
import types
from io import BytesIO
from unittest import mock

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE_URL = "https://example.com/cat.jpg"
USER_INPUT = (
    f"Look at the picture {IMAGE_URL}, describe it, and then tag the named entities "
    "in your description."
)

PLAN = {
    "tasks": [
        {"task": "image-to-text", "id": 0, "dep": [-1], "args": {"image": IMAGE_URL}},
        {"task": "token-classification", "id": 1, "dep": [0], "args": {"text": "<GENERATED>-0"}},
    ]
}


# -- stubs for modules that only matter for local model serving -----------------

def _install_stubs():
    diffusers = types.ModuleType("diffusers")
    diffusers_utils = types.ModuleType("diffusers.utils")
    diffusers_utils.load_image = lambda url: Image.new("RGB", (8, 8), "white")
    diffusers.utils = diffusers_utils
    pydub = types.ModuleType("pydub")
    pydub.AudioSegment = object
    token_ids = types.ModuleType("get_token_ids")
    for name in ("get_token_ids_for_task_parsing", "get_token_ids_for_choose_model",
                 "count_tokens", "get_max_context_length"):
        setattr(token_ids, name, lambda *a, **k: [])
    sys.modules.update({"diffusers": diffusers, "diffusers.utils": diffusers_utils,
                        "pydub": pydub, "get_token_ids": token_ids})


# -- fake Hugging Face --------------------------------------------------------------

class _Resp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status
        self.headers = {"content-type": "application/json"}
        self.content = json.dumps(payload).encode()

    def json(self):
        return self._payload


def fake_get(url, *args, **kwargs):
    if "huggingface.co/api/models/" in url:
        return _Resp({"inferenceProviderMapping": {"hf-inference": {"status": "live"}}})
    raise AssertionError(f"unexpected GET {url}")


def fake_post(url, *args, **kwargs):
    if "router.huggingface.co/hf-inference/models/" in url:
        if kwargs.get("data") is not None:  # image-to-text sends image bytes
            return _Resp([{"generated_text": "a cat named Tom sitting in Paris"}])
        return _Resp([
            {"entity_group": "PER", "word": "Tom", "score": 0.99},
            {"entity_group": "LOC", "word": "Paris", "score": 0.98},
        ])
    raise AssertionError(f"unexpected POST {url}")


# -- fake Anthropic client -----------------------------------------------------------

class FakeAnthropic:
    """Stands in for anthropic.Anthropic and records every request."""

    instances = []

    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.requests = []
        self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(create=self._create))
        FakeAnthropic.instances.append(self)

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        system = kwargs.get("system") or ""
        fmt = kwargs["output_config"].get("format")
        if "Task Planning Stage" in system:
            assert fmt and fmt["type"] == "json_schema", "planning must use structured output"
            text = json.dumps(PLAN)
        elif "Model Selection Stage" in system:
            ids = fmt["schema"]["properties"]["id"]["enum"]
            assert len(ids) > 1, "model selection should offer several candidates"
            # Pick the second candidate so the test proves Claude's choice is used.
            text = json.dumps({"id": ids[1], "reason": "Best fit for the task."})
        elif "Response Generation Stage" in system:
            assert fmt is None
            text = "The picture shows a cat named Tom in Paris. Entities: Tom (PER), Paris (LOC)."
        else:
            text = "Hello from Claude."
        return types.SimpleNamespace(
            stop_reason="end_turn", stop_details=None, usage={},
            content=[types.SimpleNamespace(type="text", text=text)],
        )


# -- the run ---------------------------------------------------------------------

def load_awesome_chat():
    _install_stubs()
    os.chdir(HERE)
    sys.path.insert(0, HERE)
    os.environ.setdefault("HUGGINGFACE_ACCESS_TOKEN", "hf_test_token")
    argv = sys.argv
    # run_name "__main__" keeps awesome_chat from switching to the gradio config;
    # an unknown --mode means nothing starts after the module loads.
    sys.argv = ["awesome_chat.py", "--config", "configs/config.claude.yaml", "--mode", "library"]
    try:
        return runpy.run_path(os.path.join(HERE, "awesome_chat.py"), run_name="__main__")
    finally:
        sys.argv = argv


def run_pipeline(live=False):
    FakeAnthropic.instances.clear()
    patches = [mock.patch("requests.get", fake_get), mock.patch("requests.post", fake_post)]
    if not live:
        import anthropic
        patches.append(mock.patch.object(anthropic, "Anthropic", FakeAnthropic))
    for p in patches:
        p.start()
    try:
        ns = load_awesome_chat()
        assert ns["API_TYPE"] == "anthropic"
        assert ns["LLM"] == "claude-opus-5-5"
        messages = [{"role": "user", "content": USER_INPUT}]
        results = ns["chat_huggingface"](messages, ns["API_KEY"], ns["API_TYPE"], ns["API_ENDPOINT"],
                                         return_results=True)
        answer = ns["chat_huggingface"](messages, ns["API_KEY"], ns["API_TYPE"], ns["API_ENDPOINT"])
        return ns, results, answer
    finally:
        for p in reversed(patches):
            p.stop()


def check(ns, results, answer, live=False):
    assert set(results) == {0, 1}, results
    caption = results[0]["inference result"]
    assert caption == {"generated text": "a cat named Tom sitting in Paris"}, caption
    # The <GENERATED>-0 placeholder was filled in from the first task's output.
    assert results[1]["task"]["args"]["text"] == "a cat named Tom sitting in Paris"
    assert isinstance(answer["message"], str) and answer["message"]

    if live:
        return
    client = FakeAnthropic.instances[0]
    # No api_key in the config: the SDK resolves ANTHROPIC_API_KEY itself.
    assert client.init_kwargs == {}, client.init_kwargs
    for req in client.requests:
        assert req["model"] == "claude-opus-5-5"
        assert req["fallbacks"] == "default"
        assert "temperature" not in req and "logit_bias" not in req
        assert req["messages"][0]["role"] == "user"
    efforts = [r["output_config"]["effort"] for r in client.requests]
    assert set(efforts) <= {"low", "medium"}, efforts
    # Model selection ran for both tasks, and Claude's pick (the 2nd candidate) was used.
    for res in results.values():
        assert res["choose model result"]["reason"] == "Best fit for the task."
    assert "Tom (PER)" in answer["message"]


def test_claude_pipeline_mocked():
    ns, results, answer = run_pipeline(live=False)
    check(ns, results, answer)


if __name__ == "__main__":
    live = "--live" in sys.argv or os.getenv("CLAUDE_LIVE") == "1"
    ns, results, answer = run_pipeline(live=live)
    print(json.dumps({str(k): v for k, v in results.items()}, indent=2, default=str))
    print("\n[ Jarvis ]:", answer["message"])
    check(ns, results, answer, live=live)
    print(f"\nOK: Claude pipeline ran end to end ({'live' if live else 'mocked'} Claude).")


# -- claude_llm unit checks ---------------------------------------------------------

def _reply(text, stop_reason="end_turn", category=None):
    return types.SimpleNamespace(
        stop_reason=stop_reason, usage={},
        stop_details=types.SimpleNamespace(category=category) if category else None,
        content=[types.SimpleNamespace(type="text", text=text)],
    )


def _controller(reply):
    import claude_llm
    client = types.SimpleNamespace(beta=types.SimpleNamespace(
        messages=types.SimpleNamespace(create=lambda **kw: reply)))
    return claude_llm.ClaudeController(client=client)


def test_empty_plan_is_empty_list():
    sys.path.insert(0, HERE)
    controller = _controller(_reply('{"tasks": []}'))
    assert controller.plan([{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]) == []


def test_refusal_becomes_error():
    sys.path.insert(0, HERE)
    import claude_llm
    controller = _controller(_reply("", stop_reason="refusal", category="cyber"))
    with mock.patch.object(claude_llm, "get_controller", lambda *a, **k: controller):
        out = claude_llm.claude_request(
            {"stage": "parse_task", "messages": [{"role": "user", "content": "x"}]}, {})
    assert isinstance(out, dict) and "declined" in out["error"]["message"]


def test_truncated_reply_becomes_error():
    sys.path.insert(0, HERE)
    import claude_llm
    controller = _controller(_reply("partial", stop_reason="max_tokens"))
    with mock.patch.object(claude_llm, "get_controller", lambda *a, **k: controller):
        out = claude_llm.claude_request(
            {"stage": "response_results", "messages": [{"role": "user", "content": "x"}]}, {})
    assert "max_tokens" in out["error"]["message"]
