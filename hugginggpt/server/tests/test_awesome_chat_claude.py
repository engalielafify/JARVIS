"""The HuggingGPT pipeline in awesome_chat.py, driven by a mocked Claude.

Covers the three LLM stages on the Claude path (task planning, model
selection, response generation) and how chat_huggingface wires them together.
Model availability checks and Hugging Face inference are replaced with stubs.
"""

import copy
import json

import pytest

import claude_llm
from conftest import make_response, stage_of

IMAGE_PLAN = {"tasks": [
    {"task": "image-to-text", "id": 0, "dep": [-1], "args": {"image": "/examples/a.jpg"}},
]}
CAPTIONERS = ["nlpconnect/vit-gpt2-image-captioning", "Salesforce/blip-image-captioning-large"]


def metas(ids):
    return [{"id": i, "inference endpoint": ["x"], "likes": 1, "description": "d", "tags": []}
            for i in ids]


@pytest.fixture
def fake_models(chat, monkeypatch):
    """Pretend two captioning models are up and make inference return a caption."""
    module = chat.module
    available = {"local": [], "huggingface": list(CAPTIONERS)}
    inferred = []

    def get_avaliable_models(candidates, topk=5):
        return available

    def model_inference(model_id, data, hosted_on, task):
        inferred.append((model_id, data, hosted_on, task))
        return {"generated text": "a zebra standing in a field"}

    monkeypatch.setattr(module, "get_avaliable_models", get_avaliable_models)
    monkeypatch.setattr(module, "model_inference", model_inference)
    monkeypatch.setitem(module.MODELS_MAP, "image-to-text",
                        [{"id": i, "likes": 1, "description": "captioner"} for i in CAPTIONERS])
    return inferred


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class TestClaudeConfig:
    def test_anthropic_backend_selected(self, chat):
        m = chat.module
        assert m.API_TYPE == "anthropic"
        assert m.API_ENDPOINT == "https://api.anthropic.com"
        assert m.API_KEY == "sk-ant-test-key"
        assert m.LLM == "claude-opus-5-5"
        assert m.CLAUDE_SETTINGS == {
            "model": "claude-opus-5-5",
            "effort": {"parse_task": "medium", "choose_model": "low",
                       "response_results": "medium", "chitchat": "medium"},
            "fallbacks": True,
        }

    def test_openai_token_tricks_disabled(self, chat):
        assert chat.module.task_parsing_highlight_ids == []
        assert chat.module.choose_model_highlight_ids == []
        assert chat.module.use_completion is False

    def test_missing_credentials_allows_sdk_lookup(self, chat):
        missing = chat.module.missing_credentials
        assert missing(None, "anthropic", None) is False
        assert missing("k", None, "e") is True
        assert missing(None, "openai", "e") is True
        assert missing("k", "openai", "e") is False


# ---------------------------------------------------------------------------
# Stage 1: parse_task
# ---------------------------------------------------------------------------

class TestParseTask:
    def test_goes_to_claude_not_http(self, chat):
        # The autouse no_network fixture makes requests.post fail if it is used.
        chat.client.handler = lambda kw: IMAGE_PLAN
        out = chat.module.parse_task([], "caption /examples/a.jpg",
                                     chat.api_key, chat.api_type, chat.api_endpoint)
        assert json.loads(out) == IMAGE_PLAN["tasks"]
        assert len(chat.client.calls) == 1
        assert stage_of(chat.client.calls[0]) == "parse_task"

    def test_prompt_contents(self, chat):
        chat.client.handler = lambda kw: IMAGE_PLAN
        chat.module.parse_task([], "caption /examples/a.jpg",
                               chat.api_key, chat.api_type, chat.api_endpoint)
        call = chat.client.calls[0]
        assert call["system"].startswith("#1 Task Planning Stage")
        assert call["system"].endswith(claude_llm.PLAN_INSTRUCTIONS)
        # Demo turns come first, then the real request.
        assert call["messages"][0]["role"] == "user"
        assert call["messages"][-1]["role"] == "user"
        assert "caption /examples/a.jpg" in call["messages"][-1]["content"]
        # OpenAI-only fields never reach the SDK.
        for key in ("temperature", "logit_bias", "api_key", "api_type", "stage"):
            assert key not in call

    def test_history_is_capped(self, chat):
        # The test config sets anthropic.max_history_messages to 4.
        chat.client.handler = lambda kw: {"tasks": []}
        context = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"turn-{i}"}
                   for i in range(10)]
        chat.module.parse_task(context, "now", chat.api_key, chat.api_type, chat.api_endpoint)
        prompt = chat.client.calls[0]["messages"][-1]["content"]
        for i in range(6):
            assert f"turn-{i}'" not in prompt
        for i in range(6, 10):
            assert f"turn-{i}" in prompt

    def test_error_is_returned_as_dict(self, chat, api_error):
        def handler(kwargs):
            raise api_error("auth")

        chat.client.handler = handler
        out = chat.module.parse_task([], "x", chat.api_key, chat.api_type, chat.api_endpoint)
        assert "authentication failed" in out["error"]["message"]


# ---------------------------------------------------------------------------
# Stage 2: choose_model
# ---------------------------------------------------------------------------

class TestChooseModel:
    def test_candidates_become_the_schema_enum(self, chat):
        chat.client.handler = lambda kw: {"id": CAPTIONERS[1], "reason": "BLIP is stronger"}
        command = IMAGE_PLAN["tasks"][0]
        out = chat.module.choose_model("caption it", command, metas(CAPTIONERS),
                                       chat.api_key, chat.api_type, chat.api_endpoint)
        assert json.loads(out) == {"id": CAPTIONERS[1], "reason": "BLIP is stronger"}
        call = chat.client.calls[0]
        assert call["output_config"]["effort"] == "low"
        assert call["output_config"]["format"]["schema"]["properties"]["id"]["enum"] == CAPTIONERS
        assert call["system"].startswith("#2 Model Selection Stage")
        assert CAPTIONERS[0] in call["messages"][-1]["content"]


# ---------------------------------------------------------------------------
# Stage 4: response_results
# ---------------------------------------------------------------------------

class TestResponseResults:
    def test_results_reach_claude_and_text_comes_back(self, chat):
        chat.client.handler = lambda kw: "I see a zebra."
        results = {0: {"task": IMAGE_PLAN["tasks"][0],
                       "inference result": {"generated text": "a zebra standing in a field"},
                       "choose model result": {"id": CAPTIONERS[0], "reason": "r"}}}
        out = chat.module.response_results("what is in a.jpg?", results,
                                           chat.api_key, chat.api_type, chat.api_endpoint)
        assert out == "I see a zebra."
        call = chat.client.calls[0]
        assert "format" not in call["output_config"]
        assert call["output_config"]["effort"] == "medium"
        assert call["system"].startswith("#4 Response Generation Stage")
        sent = json.dumps(call["messages"])
        assert "a zebra standing in a field" in sent
        assert "what is in a.jpg?" in sent


# ---------------------------------------------------------------------------
# run_task and chat_huggingface
# ---------------------------------------------------------------------------

class TestRunTask:
    def test_uses_claudes_choice(self, chat, fake_models):
        chat.client.handler = lambda kw: {"id": CAPTIONERS[1], "reason": "BLIP"}
        results = {}
        ok = chat.module.run_task("caption", copy.deepcopy(IMAGE_PLAN["tasks"][0]), results,
                                  chat.api_key, chat.api_type, chat.api_endpoint)
        assert ok is True
        assert fake_models[0][0] == CAPTIONERS[1]
        assert results[0]["choose model result"] == {"id": CAPTIONERS[1], "reason": "BLIP"}

    def test_falls_back_to_first_candidate_when_claude_fails(self, chat, fake_models):
        chat.client.handler = lambda kw: make_response("", stop_reason="refusal")
        results = {}
        ok = chat.module.run_task("caption", copy.deepcopy(IMAGE_PLAN["tasks"][0]), results,
                                  chat.api_key, chat.api_type, chat.api_endpoint)
        assert ok is True
        assert fake_models[0][0] == CAPTIONERS[0]
        assert "Model selection failed" in results[0]["choose model result"]["reason"]

    def test_text_tasks_go_to_chitchat(self, chat):
        chat.client.handler = lambda kw: "Bonjour"
        results = {}
        command = {"task": "translation", "id": 0, "dep": [-1], "args": {"text": "Hello"}}
        ok = chat.module.run_task("translate Hello to French", command, results,
                                  chat.api_key, chat.api_type, chat.api_endpoint)
        assert ok is True
        assert results[0]["inference result"] == {"response": "Bonjour"}
        assert chat.client.calls[0]["output_config"]["effort"] == "medium"


class TestChatHuggingface:
    def run(self, chat, text, **kwargs):
        messages = [{"role": "user", "content": text}]
        return chat.module.chat_huggingface(messages, chat.api_key, chat.api_type,
                                            chat.api_endpoint, **kwargs)

    def test_full_pipeline(self, chat, fake_models):
        def handler(kwargs):
            stage = stage_of(kwargs)
            if stage == "parse_task":
                return IMAGE_PLAN
            if stage == "choose_model":
                return {"id": CAPTIONERS[0], "reason": "fast"}
            return "There is a zebra in the picture."

        chat.client.handler = handler
        answer = self.run(chat, "What is in /examples/a.jpg?")
        assert answer == {"message": "There is a zebra in the picture."}
        stages = [stage_of(c) for c in chat.client.calls]
        assert stages == ["parse_task", "choose_model", "text"]
        # run_task maps local paths into public/ before inference.
        assert fake_models == [(CAPTIONERS[0], {"image": "public//examples/a.jpg"}, "huggingface",
                                "image-to-text")]

    def test_return_planning(self, chat):
        plan = {"tasks": [
            {"task": "image-to-text", "id": 0, "dep": [-1], "args": {"image": "/examples/a.jpg"}},
            {"task": "text-to-speech", "id": 1, "dep": [-1], "args": {"text": "<GENERATED>-0"}},
        ]}
        chat.client.handler = lambda kw: plan
        tasks = self.run(chat, "caption a.jpg and read it aloud", return_planning=True)
        # fix_dep rebuilds dep from <GENERATED> references.
        assert tasks[1]["dep"] == [0]
        assert tasks[0]["dep"] == [-1]

    def test_return_results(self, chat, fake_models):
        def handler(kwargs):
            if stage_of(kwargs) == "parse_task":
                return IMAGE_PLAN
            return {"id": CAPTIONERS[1], "reason": "r"}

        chat.client.handler = handler
        results = self.run(chat, "caption a.jpg", return_results=True)
        assert results[0]["inference result"] == {"generated text": "a zebra standing in a field"}

    def test_planning_error_is_reported(self, chat, api_error):
        def handler(kwargs):
            raise api_error("connection")

        chat.client.handler = handler
        answer = self.run(chat, "hi")
        assert "Could not reach the Anthropic API" in answer["message"]

    def test_empty_plan_falls_back_to_chitchat(self, chat):
        def handler(kwargs):
            if stage_of(kwargs) == "parse_task":
                return {"tasks": []}
            return "Hello! How can I help?"

        chat.client.handler = handler
        assert self.run(chat, "hello") == {"message": "Hello! How can I help?"}
        assert [stage_of(c) for c in chat.client.calls] == ["parse_task", "text"]

    def test_single_text_task_goes_to_chitchat(self, chat):
        def handler(kwargs):
            if stage_of(kwargs) == "parse_task":
                return {"tasks": [{"task": "summarization", "id": 0, "dep": [-1],
                                   "args": {"text": "long text"}}]}
            return "Short summary."

        chat.client.handler = handler
        assert self.run(chat, "summarize: long text") == {"message": "Short summary."}

    @pytest.mark.xfail(strict=True, raises=AttributeError, reason=(
        "chat_huggingface calls .strip() on response_results' return value, which is an "
        "error dict when the Claude call fails, so a failed final stage crashes."))
    def test_response_stage_error_is_reported(self, chat, fake_models, api_error):
        def handler(kwargs):
            stage = stage_of(kwargs)
            if stage == "parse_task":
                return IMAGE_PLAN
            if stage == "choose_model":
                return {"id": CAPTIONERS[0], "reason": "r"}
            raise api_error("rate_limit")

        chat.client.handler = handler
        answer = self.run(chat, "What is in /examples/a.jpg?")
        assert "rate limit" in answer["message"]
