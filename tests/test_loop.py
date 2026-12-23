import copy
import json
import os
import time
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from agent import config, loop, run_task
from agent.llm import SpendLog


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda seconds: None)


class Usage:
    def __init__(self, **fields):
        self.fields = {"cost": 0.001, "input_tokens": 100, "output_tokens": 10}
        self.fields.update(fields)

    def to_dict(self):
        return dict(self.fields)

    def __getattr__(self, name):
        return self.__dict__["fields"].get(name)


def text_block(text):
    return SimpleNamespace(type="text", text=text)


def tool_block(name, arguments, block_id="t1"):
    return SimpleNamespace(type="tool_use", id=block_id, name=name, input=arguments)


def reply(*blocks, stop_reason="tool_use", **usage):
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason, usage=Usage(**usage))


def search(**usage):
    return reply(tool_block("search", {"site": "wiki", "query": "x"}), **usage)


def finish(answer="42"):
    return reply(tool_block("finish", {"answer": answer}, "f1"))


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = self

    def create(self, **request):
        self.requests.append(copy.deepcopy(request))
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class RepeatingClient(FakeClient):
    """Searches forever, and finishes only when forced to."""

    def __init__(self, **usage):
        super().__init__([])
        self.usage = usage

    def create(self, **request):
        forced = request["tool_choice"]["type"] == "tool"
        self.responses.append(finish() if forced else search(**self.usage))
        return super().create(**request)


class FakeTools:
    def __init__(self, result="some result", on_run=None):
        self.result = result
        self.on_run = on_run
        self.calls = []

    def run(self, name, arguments):
        self.calls.append((name, arguments))
        if self.on_run:
            self.on_run()
        return self.result


def run(tmp_path, client, tools=None):
    log = SpendLog(tmp_path / "spend.jsonl")
    return loop.run_agent(
        client, tools or FakeTools(), "What is it?", ["http://localhost:8101"], log, "r", 1
    )


def last_content(client):
    return client.requests[-1]["messages"][-1]["content"]


def assert_forced_finish(client):
    assert client.requests[-1]["tool_choice"] == {"type": "tool", "name": "finish"}
    assert last_content(client)[-1] == {"type": "text", "text": loop.LIMIT_TEXT}


def test_tool_then_finish(tmp_path):
    client = FakeClient([search(), finish()])
    result = run(tmp_path, client)
    assert result["answer"] == "42"
    assert result["tool_calls"] == 1
    assert result["model_calls"] == 2
    assert result["limit_reached"] is None
    assert result["error"] is None
    assert result["cost"] == pytest.approx(0.002)
    assert [step["type"] for step in result["steps"]] == ["tool"]
    assert client.requests[0]["tool_choice"] == {
        "type": "auto",
        "disable_parallel_tool_use": True,
    }
    first = client.requests[0]["messages"][0]["content"][0]["text"]
    assert "What is it?" in first and "http://localhost:8101" in first


def test_token_counts_include_the_cache(tmp_path):
    client = FakeClient(
        [search(cache_read_input_tokens=50, cache_creation_input_tokens=None), finish()]
    )
    result = run(tmp_path, client)
    assert result["input_tokens"] == 250
    assert result["output_tokens"] == 20
    assert result["cached_tokens"] == 50


def test_missing_usage_fields(tmp_path):
    client = FakeClient([search(input_tokens=None, output_tokens=None), finish()])
    result = run(tmp_path, client)
    assert result["answer"] == "42"
    assert result["error"] is None


def test_messages_only_grow(tmp_path):
    client = FakeClient([search(), search(), finish()])
    run(tmp_path, client)
    for earlier, later in zip(client.requests, client.requests[1:]):
        assert later["messages"][: len(earlier["messages"])] == earlier["messages"]


def test_call_limit_forces_final_answer(tmp_path):
    client = RepeatingClient(cost=0.0001)
    result = run(tmp_path, client)
    assert len(client.requests) == config.TASK_MAX_CALLS == 25
    assert_forced_finish(client)
    assert result["limit_reached"] == "calls"
    assert result["answer"] == "42"


def test_cost_limit_forces_final_answer(tmp_path):
    client = RepeatingClient(cost=0.002)
    result = run(tmp_path, client)
    assert_forced_finish(client)
    assert result["limit_reached"] == "cost"
    assert result["cost"] <= config.TASK_MAX_COST
    assert result["answer"] == "42"


def test_cost_ignores_earlier_attempts(tmp_path):
    SpendLog(tmp_path / "spend.jsonl").add("r", 1, 0.049, "earlier attempt")
    result = run(tmp_path, FakeClient([finish()]))
    assert result["limit_reached"] is None
    assert result["cost"] == pytest.approx(0.001)


def test_token_limit_forces_final_answer(tmp_path):
    client = FakeClient([search(input_tokens=53_000), finish()])
    result = run(tmp_path, client)
    assert_forced_finish(client)
    assert result["limit_reached"] == "tokens"


def test_time_limit_forces_final_answer(tmp_path, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(time, "time", lambda: clock[0])

    def jump():
        clock[0] = 1241.0

    client = FakeClient([search(), finish()])
    result = run(tmp_path, client, FakeTools(on_run=jump))
    assert_forced_finish(client)
    assert result["limit_reached"] == "time"
    assert result["seconds"] == pytest.approx(241)


def test_final_text_shares_the_message_of_the_tool_result(tmp_path):
    client = FakeClient([search(input_tokens=53_000), finish()])
    run(tmp_path, client)
    messages = client.requests[-1]["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant", "user"]
    assert [block["type"] for block in messages[-1]["content"]] == ["tool_result", "text"]


def test_plain_text_is_the_answer(tmp_path):
    client = FakeClient([reply(text_block("It is 7."), stop_reason="end_turn")])
    result = run(tmp_path, client)
    assert result["answer"] == "It is 7."
    assert result["error"] is None


def test_empty_text_is_an_error(tmp_path):
    client = FakeClient([reply(text_block("  "), stop_reason="end_turn")])
    result = run(tmp_path, client)
    assert result["answer"] == ""
    assert result["error"]


def test_refusal_is_an_error(tmp_path):
    client = FakeClient([reply(text_block("No."), stop_reason="refusal")])
    result = run(tmp_path, client)
    assert result["answer"] == ""
    assert "refus" in result["error"]


def test_truncated_tool_call_is_not_executed(tmp_path):
    cut = reply(tool_block("search", {}), stop_reason="max_tokens")
    client = FakeClient([cut, finish()])
    tools = FakeTools()
    result = run(tmp_path, client, tools)
    assert tools.calls == []
    assert last_content(client)[0]["is_error"] is True
    assert result["tool_calls"] == 0
    assert result["answer"] == "42"


@pytest.mark.parametrize("arguments", [{}, {"answer": "  "}])
def test_finish_without_answer_is_asked_again(tmp_path, arguments):
    client = FakeClient([reply(tool_block("finish", arguments)), finish()])
    result = run(tmp_path, client)
    assert last_content(client)[0]["is_error"] is True
    assert "answer" in last_content(client)[0]["content"]
    assert result["answer"] == "42"


def test_tool_error_reaches_the_model(tmp_path):
    client = FakeClient([search(), finish()])
    run(tmp_path, client, FakeTools("ERROR: broken"))
    assert last_content(client)[0]["content"] == "ERROR: broken"


def test_final_call_failing_still_returns_a_result(tmp_path):
    client = FakeClient([search(input_tokens=53_000), ValueError("boom")])
    result = run(tmp_path, client)
    assert result["answer"] == ""
    assert result["limit_reached"] == "tokens"
    assert "boom" in result["error"]
    assert result["tool_calls"] == 1


def test_api_error_keeps_the_partial_data(tmp_path):
    client = FakeClient([search(), RuntimeError("down")])
    result = run(tmp_path, client)
    assert "down" in result["error"]
    assert result["model_calls"] == 1
    assert result["tool_calls"] == 1
    assert [step["type"] for step in result["steps"]] == ["tool", "error"]
    assert result["cost"] > 0.001


def cut_off(*blocks):
    return reply(*blocks, stop_reason="max_tokens")


@pytest.mark.parametrize(
    "block", [text_block("The answ"), SimpleNamespace(type="thinking", thinking="hm")]
)
def test_cut_off_reply_is_replaced_by_the_final_answer(tmp_path, block):
    client = FakeClient([cut_off(block), finish()])
    result = run(tmp_path, client)
    assert result["answer"] == "42"
    assert result["error"] is None
    assert result["limit_reached"] == "tokens"
    assert client.requests[1]["messages"] == client.requests[0]["messages"]
    assert client.requests[1]["tool_choice"] == {"type": "tool", "name": "finish"}


def test_cut_off_final_reply_is_an_error(tmp_path):
    client = FakeClient([search(input_tokens=53_000), cut_off(text_block("The answ"))])
    result = run(tmp_path, client)
    assert result["answer"] == ""
    assert "cut off" in result["error"]


REQUEST = httpx2.Request("POST", "http://localhost")


def timeout():
    return anthropic.APITimeoutError(request=REQUEST)


def rejected(status):
    response = httpx2.Response(status, request=REQUEST)
    return anthropic.APIStatusError("rejected", response=response, body=None)


@pytest.mark.parametrize("spent, requests", [(0.040, 4), (0.0438, 3)])
def test_failed_normal_calls_leave_money_for_the_answer(tmp_path, spent, requests):
    failures = [timeout()] * (requests - 2)
    client = FakeClient([search(cost=spent), *failures, finish()])
    result = run(tmp_path, client)
    assert result["answer"] == "42"
    assert result["error"] is None
    assert len(client.requests) == requests
    assert result["cost"] <= config.TASK_MAX_COST
    assert_forced_finish(client)


def test_slow_call_and_slow_tool_leave_time_for_the_answer(tmp_path, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(time, "time", lambda: clock[0])

    class SlowClient(FakeClient):
        def create(self, **request):
            if not self.requests:
                clock[0] = 1235.0
            return super().create(**request)

    def slow_tool():
        clock[0] = 1239.0

    client = SlowClient([search(), finish()])
    result = run(tmp_path, client, FakeTools(on_run=slow_tool))
    assert result["answer"] == "42"
    assert result["limit_reached"] == "time"
    assert result["error"] is None
    assert_forced_finish(client)


@pytest.mark.parametrize("status", [400, 401, 403])
def test_rejected_request_is_not_sent_again(tmp_path, status):
    client = FakeClient([rejected(status), finish()])
    result = run(tmp_path, client)
    assert len(client.requests) == 1
    assert "rejected" in result["error"]


@pytest.mark.parametrize("failure", [RuntimeError("first"), rejected(500)])
def test_final_call_after_an_api_failure(tmp_path, failure):
    failures = [failure] if isinstance(failure, RuntimeError) else [failure, failure]
    client = FakeClient([*failures, finish()])
    result = run(tmp_path, client)
    assert result["answer"] == "42"
    assert result["limit_reached"] is None
    assert result["error"] is None
    assert result["steps"][0]["type"] == "error"
    assert type(failure).__name__ in result["steps"][0]["text"]


@pytest.mark.parametrize("second", [RuntimeError("second"), reply(tool_block("finish", {}))])
def test_both_calls_failing_keeps_the_first_error(tmp_path, second):
    client = FakeClient([RuntimeError("first"), second])
    result = run(tmp_path, client)
    assert result["answer"] == ""
    assert "first" in result["error"]
    assert len(client.requests) == 2


class FakeTask:
    intent = "What is it?"
    start_urls = ("http://localhost:8101",)

    def __init__(self, split="dev", passed=True):
        self.id = 7
        self.split = split
        self.passed = passed
        self.scored = []

    def score(self, answer):
        self.scored.append(answer)
        if isinstance(self.passed, Exception):
            raise self.passed
        return SimpleNamespace(passed=self.passed, checks=({"verifier": "v", "score": 1.0},))


class FakeBrowser:
    closed = False

    def new_page(self):
        return object()

    def close(self):
        self.closed = True


class FakePlaywright:
    def __init__(self, browser):
        self.browser = browser
        self.chromium = self

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False

    def launch(self):
        if self.browser is None:
            raise RuntimeError("no chromium")
        return self.browser


@pytest.fixture
def fake_world(tmp_path, monkeypatch):
    world = SimpleNamespace(
        task=FakeTask(),
        browser=FakeBrowser(),
        client=FakeClient([finish()]),
        clients_made=0,
        version=1,
    )

    def make_client():
        world.clients_made += 1
        return world.client

    monkeypatch.setattr(run_task, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(run_task, "find_task", lambda task_id: world.task)
    monkeypatch.setattr(run_task, "make_client", make_client)
    monkeypatch.setattr(run_task, "sync_playwright", lambda: FakePlaywright(world.browser))
    monkeypatch.setattr(run_task, "BrowserTools", lambda page, shop_session: FakeTools())
    monkeypatch.setattr(run_task.Sites, "running_version", lambda: world.version)
    return world


def saved_result(tmp_path):
    return json.loads((tmp_path / "r" / "7.json").read_text())


ARGUMENTS = ["--task", "7", "--run", "r"]


def test_result_file_has_every_field(tmp_path, fake_world, capsys):
    run_task.main(ARGUMENTS)
    result = saved_result(tmp_path)
    assert set(result) == {
        "answer", "limit_reached", "error", "tool_calls", "model_calls", "seconds",
        "input_tokens", "output_tokens", "cached_tokens", "cost", "steps",
        "task_id", "split", "ui_version", "status", "passed", "checks",
    }
    assert result["status"] == "completed"
    assert result["passed"] is True
    assert result["ui_version"] == 1
    assert fake_world.task.scored == ["42"]
    assert fake_world.browser.closed
    assert len(capsys.readouterr().out.strip().splitlines()) == 1
    assert [path.name for path in (tmp_path / "r").iterdir()] == ["7.json"]


@pytest.mark.parametrize("passed", [None, ValueError("judge failed")])
def test_ungradable_task_is_null_with_reason(tmp_path, fake_world, passed):
    fake_world.task = FakeTask(passed=passed)
    run_task.main(ARGUMENTS)
    result = saved_result(tmp_path)
    assert result["passed"] is None
    assert "reason" in result["checks"][-1]


def test_empty_answer_fails_without_score(tmp_path, fake_world):
    fake_world.client = FakeClient([RuntimeError("down")])
    run_task.main(ARGUMENTS)
    result = saved_result(tmp_path)
    assert result["status"] == "error"
    assert result["passed"] is False
    assert fake_world.task.scored == []


def test_chromium_failure_writes_an_error_result(tmp_path, fake_world):
    fake_world.browser = None
    run_task.main(ARGUMENTS)
    result = saved_result(tmp_path)
    assert result["status"] == "error"
    assert "no chromium" in result["error"]
    assert result["cost"] == 0


def test_heldout_is_never_scored(tmp_path, fake_world):
    fake_world.task = FakeTask(split="heldout")
    run_task.main(ARGUMENTS + ["--confirm-heldout"])
    assert saved_result(tmp_path)["passed"] is None
    assert fake_world.task.scored == []


def assert_refused(tmp_path, fake_world):
    with pytest.raises(SystemExit) as stopped:
        run_task.main(ARGUMENTS)
    assert stopped.value.code
    assert "\n" not in str(stopped.value.code)
    assert fake_world.clients_made == 0
    assert not (tmp_path / "r").exists()


def test_heldout_needs_confirmation(tmp_path, fake_world):
    fake_world.task = FakeTask(split="heldout")
    assert_refused(tmp_path, fake_world)


def test_budget_refusal(tmp_path, fake_world):
    SpendLog(tmp_path / "spend.jsonl").add("old", 1, config.DEV_BUDGET - 0.01, "x")
    assert_refused(tmp_path, fake_world)


def test_sites_not_running_at_version_1(tmp_path, fake_world):
    fake_world.version = None
    assert_refused(tmp_path, fake_world)


def test_result_is_saved_before_grading(tmp_path, fake_world):
    seen = []

    def score(answer):
        seen.append(saved_result(tmp_path))
        return SimpleNamespace(passed=True, checks=())

    fake_world.task.score = score
    run_task.main(ARGUMENTS)
    assert seen[0]["answer"] == "42"
    assert seen[0]["passed"] is None
    assert seen[0]["checks"] == [{"reason": "not graded yet"}]
    assert saved_result(tmp_path)["passed"] is True


def test_no_judge_model_can_be_called(tmp_path, fake_world, monkeypatch):
    names = ["OPENAI_API_KEY", "TW_JUDGE", "TW_JUDGE_MODEL", "TW_JUDGE_BASE_URL"]
    for name in names:
        monkeypatch.setenv(name, "x")
    run_task.main(ARGUMENTS)
    assert [name for name in names if name in os.environ] == []
