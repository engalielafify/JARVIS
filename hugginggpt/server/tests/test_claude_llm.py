"""Unit tests for claude_llm: ClaudeController and claude_request."""

import json
import re
from types import SimpleNamespace

import pytest
import yaml

import claude_llm
from claude_llm import ClaudeController, ClaudeError, claude_request
from conftest import SERVER_DIR, FakeAnthropic, make_response

PLAN = {"tasks": [
    {"task": "image-to-text", "id": 0, "dep": [-1], "args": {"image": "/examples/a.jpg"}},
    {"task": "text-to-speech", "id": 1, "dep": [0], "args": {"text": "<GENERATED>-0"}},
]}


def controller(handler, **kwargs):
    fake = FakeAnthropic(handler)
    return ClaudeController(client=fake, **kwargs), fake


# ---------------------------------------------------------------------------
# Request building (_call)
# ---------------------------------------------------------------------------

class TestRequestShape:
    def test_system_message_is_sent_as_system_param(self):
        ctl, fake = controller(lambda kw: "hi")
        ctl.complete("chitchat", [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hello"},
        ])
        call = fake.calls[0]
        assert call["system"] == "be brief"
        assert call["messages"] == [{"role": "user", "content": "hello"}]

    def test_leading_assistant_messages_are_dropped(self):
        ctl, fake = controller(lambda kw: "hi")
        ctl.complete("chitchat", [
            {"role": "assistant", "content": "earlier reply"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "mid"},
            {"role": "user", "content": "again"},
        ])
        assert [m["role"] for m in fake.calls[0]["messages"]] == ["user", "assistant", "user"]
        assert "system" not in fake.calls[0]

    def test_no_user_message_raises_without_calling_api(self):
        ctl, fake = controller(lambda kw: "hi")
        with pytest.raises(ClaudeError, match="no user message"):
            ctl.complete("chitchat", [{"role": "system", "content": "s"},
                                      {"role": "assistant", "content": "a"}])
        assert fake.calls == []

    def test_model_and_max_tokens_are_forwarded(self):
        ctl, fake = controller(lambda kw: "hi", model="claude-test", max_tokens=123)
        ctl.complete("chitchat", [{"role": "user", "content": "x"}])
        assert fake.calls[0]["model"] == "claude-test"
        assert fake.calls[0]["max_tokens"] == 123

    @pytest.mark.parametrize("stage,expected", [
        ("parse_task", "medium"),
        ("choose_model", "low"),
        ("response_results", "medium"),
        ("chitchat", "medium"),
        ("something_else", "medium"),
    ])
    def test_default_effort_per_stage(self, stage, expected):
        ctl, fake = controller(lambda kw: "hi")
        ctl.complete(stage, [{"role": "user", "content": "x"}])
        assert fake.calls[0]["output_config"] == {"effort": expected}

    def test_effort_overrides_merge_with_defaults(self):
        ctl, fake = controller(lambda kw: "hi", effort={"response_results": "high"})
        ctl.complete("response_results", [{"role": "user", "content": "x"}])
        ctl.complete("choose_model", [{"role": "user", "content": "x"}])
        assert fake.calls[0]["output_config"]["effort"] == "high"
        assert fake.calls[1]["output_config"]["effort"] == "low"

    def test_fallbacks_enabled_adds_beta_and_param(self):
        ctl, fake = controller(lambda kw: "hi")
        ctl.complete("chitchat", [{"role": "user", "content": "x"}])
        assert fake.calls[0]["betas"] == [claude_llm.FALLBACK_BETA]
        assert fake.calls[0]["fallbacks"] == "default"

    def test_fallbacks_disabled_omits_beta_and_param(self):
        ctl, fake = controller(lambda kw: "hi", fallbacks=False)
        ctl.complete("chitchat", [{"role": "user", "content": "x"}])
        assert "betas" not in fake.calls[0]
        assert "fallbacks" not in fake.calls[0]

    def test_caller_messages_are_not_mutated(self):
        ctl, _ = controller(lambda kw: PLAN)
        messages = [{"role": "system", "content": "plan"}, {"role": "user", "content": "x"}]
        snapshot = json.loads(json.dumps(messages))
        ctl.plan(messages)
        assert messages == snapshot


# ---------------------------------------------------------------------------
# Response handling (_call)
# ---------------------------------------------------------------------------

class TestResponseHandling:
    def test_text_blocks_are_joined_and_stripped(self):
        blocks = [
            SimpleNamespace(type="thinking", thinking="hmm"),
            SimpleNamespace(type="text", text="  Hello, "),
            SimpleNamespace(type="text", text="world.  "),
        ]
        ctl, _ = controller(lambda kw: make_response(blocks=blocks))
        assert ctl.complete("chitchat", [{"role": "user", "content": "x"}]) == "Hello, world."

    def test_refusal_raises(self):
        details = SimpleNamespace(category="cyber")
        ctl, _ = controller(lambda kw: make_response("", stop_reason="refusal", stop_details=details))
        with pytest.raises(ClaudeError, match=r"declined.*cyber"):
            ctl.complete("chitchat", [{"role": "user", "content": "x"}])

    def test_refusal_without_details_still_raises(self):
        ctl, _ = controller(lambda kw: make_response("", stop_reason="refusal", stop_details=None))
        with pytest.raises(ClaudeError, match="declined"):
            ctl.complete("chitchat", [{"role": "user", "content": "x"}])

    def test_max_tokens_raises(self):
        ctl, _ = controller(lambda kw: make_response('{"tasks": [', stop_reason="max_tokens"))
        with pytest.raises(ClaudeError, match="max_tokens"):
            ctl.plan([{"role": "user", "content": "x"}])

    @pytest.mark.parametrize("kind,pattern", [
        ("auth", "authentication failed"),
        ("bad_request", "rejected the request"),
        ("rate_limit", "rate limit"),
        ("status", "API error 500"),
        ("connection", "Could not reach"),
    ])
    def test_sdk_errors_become_claude_errors(self, api_error, kind, pattern):
        exc = api_error(kind)

        def handler(kwargs):
            raise exc

        ctl, _ = controller(handler)
        with pytest.raises(ClaudeError, match=pattern) as info:
            ctl.complete("chitchat", [{"role": "user", "content": "x"}])
        assert info.value.__cause__ is exc


# ---------------------------------------------------------------------------
# Stage 1: task planning
# ---------------------------------------------------------------------------

class TestPlan:
    def test_returns_scheduler_format(self):
        ctl, _ = controller(lambda kw: PLAN)
        tasks = ctl.plan([{"role": "user", "content": "describe and read aloud a.jpg"}])
        assert tasks == PLAN["tasks"]

    def test_sends_plan_schema_and_effort(self):
        ctl, fake = controller(lambda kw: PLAN)
        ctl.plan([{"role": "user", "content": "x"}])
        out = fake.calls[0]["output_config"]
        assert out["effort"] == "medium"
        assert out["format"] == {"type": "json_schema", "schema": claude_llm.PLAN_SCHEMA}

    def test_plan_instructions_appended_to_system_prompt(self):
        ctl, fake = controller(lambda kw: PLAN)
        ctl.plan([{"role": "system", "content": "#1 Task Planning Stage"},
                  {"role": "user", "content": "x"}])
        assert fake.calls[0]["system"] == "#1 Task Planning Stage" + claude_llm.PLAN_INSTRUCTIONS

    def test_unset_args_are_left_out(self):
        # The scheduler tests `"image" in args`, so None values must not appear.
        reply = {"tasks": [{"task": "text-to-image", "id": 0, "dep": [-1],
                            "args": {"text": "a bird", "image": None}}]}
        ctl, _ = controller(lambda kw: reply)
        assert ctl.plan([{"role": "user", "content": "x"}])[0]["args"] == {"text": "a bird"}

    def test_empty_plan(self):
        ctl, _ = controller(lambda kw: {"tasks": []})
        assert ctl.plan([{"role": "user", "content": "hi"}]) == []

    @pytest.mark.parametrize("reply", [
        "not json at all",
        {"steps": []},
        {"tasks": [{"task": "summarization", "id": 0, "dep": [], "args": {}}]},  # empty dep
        {"tasks": [{"task": "summarization", "id": "zero", "dep": [-1], "args": {}}]},
        {"tasks": [{"task": "summarization", "id": 0, "dep": [-1]}]},  # no args
    ])
    def test_invalid_plan_raises(self, reply):
        ctl, _ = controller(lambda kw: reply)
        with pytest.raises(ClaudeError, match="task plan did not match"):
            ctl.plan([{"role": "user", "content": "x"}])

    def test_schema_task_enum_matches_prompt(self):
        """PLAN_SCHEMA must allow exactly the task types the planning prompt lists."""
        config = yaml.safe_load((SERVER_DIR / "configs" / "config.claude.yaml").read_text())
        prompt = config["tprompt"]["parse_task"]
        options = prompt.split("following options:")[1].split(". There may be")[0]
        listed = re.findall(r'"([a-z0-9-]+)"', options)
        assert listed == claude_llm.TASK_TYPES
        enum = claude_llm.PLAN_SCHEMA["properties"]["tasks"]["items"]["properties"]["task"]["enum"]
        assert enum == claude_llm.TASK_TYPES


# ---------------------------------------------------------------------------
# Stage 2: model selection
# ---------------------------------------------------------------------------

class TestChoose:
    CANDIDATES = ["nlpconnect/vit-gpt2-image-captioning", "Salesforce/blip-image-captioning-large"]

    def test_returns_id_and_reason(self):
        reply = {"id": self.CANDIDATES[1], "reason": "better captions"}
        ctl, _ = controller(lambda kw: reply)
        assert ctl.choose([{"role": "user", "content": "x"}], self.CANDIDATES) == reply

    def test_schema_restricts_id_to_candidates(self):
        ctl, fake = controller(lambda kw: {"id": self.CANDIDATES[0], "reason": "r"})
        ctl.choose([{"role": "user", "content": "x"}], self.CANDIDATES)
        out = fake.calls[0]["output_config"]
        assert out["effort"] == "low"
        schema = out["format"]["schema"]
        assert schema["properties"]["id"]["enum"] == self.CANDIDATES
        assert schema["required"] == ["id", "reason"]
        assert schema["additionalProperties"] is False

    def test_no_candidates_raises_without_calling_api(self):
        ctl, fake = controller(lambda kw: {"id": "x", "reason": "r"})
        with pytest.raises(ClaudeError, match="no candidate models"):
            ctl.choose([{"role": "user", "content": "x"}], [])
        assert fake.calls == []

    @pytest.mark.parametrize("reply", ["{", {"id": "x"}, {"reason": "r"}])
    def test_invalid_choice_raises(self, reply):
        ctl, _ = controller(lambda kw: reply)
        with pytest.raises(ClaudeError, match="model choice did not match"):
            ctl.choose([{"role": "user", "content": "x"}], self.CANDIDATES)


# ---------------------------------------------------------------------------
# claude_request: the send_request() stand-in
# ---------------------------------------------------------------------------

class TestClaudeRequest:
    SETTINGS = {"model": "claude-test", "effort": {}, "fallbacks": True}

    def test_parse_task_returns_json_string(self, patched_anthropic):
        patched_anthropic.handler = lambda kw: PLAN
        out = claude_request({"stage": "parse_task", "api_key": "k",
                              "messages": [{"role": "user", "content": "x"}]}, self.SETTINGS)
        assert isinstance(out, str)
        assert json.loads(out) == PLAN["tasks"]

    def test_choose_model_returns_json_string(self, patched_anthropic):
        patched_anthropic.handler = lambda kw: {"id": "m1", "reason": "r"}
        out = claude_request({"stage": "choose_model", "api_key": "k", "candidate_ids": ["m1", "m2"],
                              "messages": [{"role": "user", "content": "x"}]}, self.SETTINGS)
        assert json.loads(out) == {"id": "m1", "reason": "r"}

    @pytest.mark.parametrize("stage", ["response_results", "chitchat"])
    def test_text_stages_return_text(self, patched_anthropic, stage):
        patched_anthropic.handler = lambda kw: "Here is what I found."
        out = claude_request({"stage": stage, "api_key": "k",
                              "messages": [{"role": "user", "content": "x"}]}, self.SETTINGS)
        assert out == "Here is what I found."
        assert "format" not in patched_anthropic.calls[0]["output_config"]

    def test_missing_stage_defaults_to_chitchat(self, patched_anthropic):
        patched_anthropic.handler = lambda kw: "hey"
        out = claude_request({"api_key": "k", "messages": [{"role": "user", "content": "x"}]},
                             self.SETTINGS)
        assert out == "hey"

    def test_errors_use_the_send_request_error_shape(self, patched_anthropic, api_error):
        def handler(kwargs):
            raise api_error("rate_limit")

        patched_anthropic.handler = handler
        out = claude_request({"stage": "parse_task", "api_key": "k",
                              "messages": [{"role": "user", "content": "x"}]}, self.SETTINGS)
        assert isinstance(out, dict)
        assert "rate limit" in out["error"]["message"]

    def test_choose_model_without_candidates_is_an_error(self, patched_anthropic):
        out = claude_request({"stage": "choose_model", "api_key": "k",
                              "messages": [{"role": "user", "content": "x"}]}, self.SETTINGS)
        assert out == {"error": {"message": "no candidate models to choose from"}}
        assert patched_anthropic.calls == []

    def test_controller_is_reused_per_key_and_model(self, patched_anthropic):
        data = {"stage": "chitchat", "api_key": "k", "messages": [{"role": "user", "content": "x"}]}
        claude_request(dict(data), self.SETTINGS)
        claude_request(dict(data), self.SETTINGS)
        assert len(patched_anthropic.constructed) == 1
        claude_request(dict(data, api_key="other"), self.SETTINGS)
        claude_request(dict(data), dict(self.SETTINGS, model="claude-other"))
        assert len(patched_anthropic.constructed) == 3

    def test_api_key_is_passed_to_the_sdk(self, patched_anthropic):
        claude_request({"stage": "chitchat", "api_key": "sk-ant-abc",
                        "messages": [{"role": "user", "content": "x"}]}, self.SETTINGS)
        assert patched_anthropic.constructed == [{"api_key": "sk-ant-abc"}]

    def test_no_api_key_lets_the_sdk_find_credentials(self, patched_anthropic):
        claude_request({"stage": "chitchat", "api_key": None,
                        "messages": [{"role": "user", "content": "x"}]}, self.SETTINGS)
        assert patched_anthropic.constructed == [{}]
