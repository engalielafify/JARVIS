"""Shared fixtures for the Claude controller tests.

Everything here runs offline and on CPU:
  * The Anthropic client is replaced by FakeAnthropic, which records each
    request and returns canned replies.
  * awesome_chat.py pulls in diffusers, pydub, flask, waitress and tiktoken at
    import time. None of them are used by the Claude path, so any that are not
    installed are replaced by empty stand-ins. get_token_ids is always replaced,
    because tiktoken downloads its encodings on first use.
  * requests.get / requests.post fail loudly, so a test that would reach the
    network fails instead of hanging.
"""

import json
import os
import shutil
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))


# ---------------------------------------------------------------------------
# Stand-ins for heavy or network-bound imports
# ---------------------------------------------------------------------------

def _stub_module(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def _ensure_importable(name, **attrs):
    try:
        __import__(name)
    except ImportError:
        _stub_module(name, **attrs)


def _install_stubs():
    def _unavailable(*args, **kwargs):
        raise RuntimeError("not available in tests")

    try:
        import diffusers.utils  # noqa: F401
    except ImportError:
        _stub_module("diffusers")
        sys.modules["diffusers"].utils = _stub_module("diffusers.utils", load_image=_unavailable)

    _ensure_importable("pydub", AudioSegment=SimpleNamespace(from_file=_unavailable))
    _ensure_importable("waitress", serve=_unavailable)
    _ensure_importable("flask_cors", CORS=lambda *a, **k: None, cross_origin=lambda *a, **k: (lambda f: f))
    _ensure_importable("flask", Flask=_unavailable, request=None, jsonify=lambda x: x)

    # The Claude path never counts tokens; the OpenAI path would, via tiktoken.
    _stub_module(
        "get_token_ids",
        get_token_ids_for_task_parsing=lambda model: [],
        get_token_ids_for_choose_model=lambda model: [],
        count_tokens=lambda model, text: len(text.split()),
        get_max_context_length=lambda model: 200_000,
    )


_install_stubs()

import anthropic  # noqa: E402
import claude_llm  # noqa: E402


# ---------------------------------------------------------------------------
# Fake Anthropic client
# ---------------------------------------------------------------------------

def make_response(text="", stop_reason="end_turn", blocks=None, stop_details=None):
    """A minimal stand-in for a BetaMessage."""
    if blocks is None:
        blocks = [SimpleNamespace(type="text", text=text)]
    return SimpleNamespace(
        content=blocks,
        stop_reason=stop_reason,
        stop_details=stop_details,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )


def stage_of(kwargs):
    """Guess the HuggingGPT stage from the request ClaudeController built."""
    fmt = kwargs.get("output_config", {}).get("format")
    if fmt is None:
        return "text"
    props = fmt["schema"]["properties"]
    return "parse_task" if "tasks" in props else "choose_model"


class FakeAnthropic:
    """Records every messages.create call and answers from a handler.

    The handler takes the request kwargs and returns either a response object,
    a str (wrapped in a text reply), a dict/list (JSON-encoded), or raises.
    """

    def __init__(self, handler=None):
        self.calls = []
        self.handler = handler or (lambda kwargs: "ok")
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))
        self.messages = SimpleNamespace(create=self._create_non_beta)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.handler(kwargs)
        if isinstance(reply, (dict, list)):
            reply = json.dumps(reply)
        if isinstance(reply, str):
            reply = make_response(reply)
        return reply

    def _create_non_beta(self, **kwargs):
        raise AssertionError("ClaudeController should call client.beta.messages.create")

    def calls_for(self, stage):
        return [c for c in self.calls if stage_of(c) == stage]


@pytest.fixture
def fake_client():
    return FakeAnthropic()


@pytest.fixture
def patched_anthropic(monkeypatch):
    """Route every anthropic.Anthropic(...) built by claude_llm to one FakeAnthropic."""
    fake = FakeAnthropic()
    constructed = []

    def factory(*args, **kwargs):
        constructed.append(kwargs)
        return fake

    monkeypatch.setattr(claude_llm.anthropic, "Anthropic", factory)
    monkeypatch.setattr(claude_llm, "_controllers", {})
    fake.constructed = constructed
    return fake


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import requests

    def blocked(*args, **kwargs):
        raise AssertionError(f"unexpected network call: {args[:1]}")

    monkeypatch.setattr(requests, "get", blocked)
    monkeypatch.setattr(requests, "post", blocked)


def _http_module():
    # The SDK has used httpx and, more recently, httpx2.
    exc_mod = sys.modules["anthropic._exceptions"]
    return getattr(exc_mod, "httpx2", None) or getattr(exc_mod, "httpx")


@pytest.fixture
def api_error():
    """Build real anthropic exceptions without a network round trip."""
    http = _http_module()
    request = http.Request("POST", "https://api.anthropic.com/v1/messages")

    def build(kind, status=None, message="boom"):
        if kind == "connection":
            return anthropic.APIConnectionError(request=request)
        cls = {
            "auth": (anthropic.AuthenticationError, 401),
            "bad_request": (anthropic.BadRequestError, 400),
            "rate_limit": (anthropic.RateLimitError, 429),
            "status": (anthropic.InternalServerError, 500),
        }[kind]
        exc_cls, default_status = cls
        response = http.Response(status or default_status, request=request)
        return exc_cls(message, response=response, body=None)

    return build


# ---------------------------------------------------------------------------
# awesome_chat, loaded with the Claude config
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def chat_workdir(tmp_path_factory):
    """A scratch working directory laid out like hugginggpt/server.

    awesome_chat reads configs, demos and data with relative paths and writes
    logs/ and public/ next to them, so it is imported from here instead of the
    real server directory.

    When imported (rather than run as __main__), awesome_chat always loads
    configs/config.gradio.yaml. The Claude config is written under that name.
    """
    workdir = tmp_path_factory.mktemp("server")
    shutil.copytree(SERVER_DIR / "demos", workdir / "demos")
    shutil.copytree(SERVER_DIR / "data", workdir / "data")
    (workdir / "configs").mkdir()

    config = yaml.safe_load((SERVER_DIR / "configs" / "config.claude.yaml").read_text())
    config["huggingface"]["token"] = "hf_test_token"
    config["anthropic"]["api_key"] = "sk-ant-test-key"
    config["anthropic"]["max_history_messages"] = 4
    config["log_file"] = None
    config["debug"] = False
    (workdir / "configs" / "config.gradio.yaml").write_text(yaml.safe_dump(config))
    return workdir


@pytest.fixture(scope="session")
def awesome_chat(chat_workdir):
    old_cwd = os.getcwd()
    old_argv = sys.argv
    os.chdir(chat_workdir)
    sys.argv = ["awesome_chat.py"]
    try:
        import awesome_chat as module
    finally:
        sys.argv = old_argv
        os.chdir(old_cwd)
    return module


@pytest.fixture
def chat(awesome_chat, chat_workdir, patched_anthropic, monkeypatch):
    """awesome_chat with a fresh FakeAnthropic behind it, run from the scratch dir."""
    monkeypatch.chdir(chat_workdir)
    return SimpleNamespace(module=awesome_chat, client=patched_anthropic,
                           api_key=awesome_chat.API_KEY, api_type=awesome_chat.API_TYPE,
                           api_endpoint=awesome_chat.API_ENDPOINT)
