import json
import time

import anthropic
import httpx2
import pytest

from agent import config, llm
from agent.llm import (
    BudgetError,
    SpendLog,
    call_model,
    make_client,
    usage_cost,
    worst_case_cost,
)

WORST = 0.0095
INPUT_TOKENS = 60_000


class FakeUsage:
    def __init__(self, fields):
        self.fields = fields

    def to_dict(self):
        return self.fields


class FakeResponse:
    def __init__(self, cost, content=()):
        self.usage = usage(cost=cost)
        self.content = None if content is None else list(content)


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = self

    @property
    def calls(self):
        return len(self.requests)

    def create(self, **request):
        self.requests.append(request)
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


def usage(**fields):
    return FakeUsage(fields)


def fake_request():
    return httpx2.Request("POST", "https://example.test/v1/messages")


def timeout_error():
    return anthropic.APITimeoutError(request=fake_request())


def connection_error():
    return anthropic.APIConnectionError(request=fake_request())


def status_error(error_class, status):
    response = httpx2.Response(status, request=fake_request())
    return error_class("fake error", response=response, body=None)


@pytest.fixture
def log(tmp_path):
    return SpendLog(tmp_path / "runs" / "spend.jsonl")


@pytest.fixture(autouse=True)
def sleeps(monkeypatch):
    waited = []
    monkeypatch.setattr(llm.time, "sleep", waited.append)
    return waited


def call(client, log, input_tokens=INPUT_TOKENS, money_left=1.0, seconds_left=1000):
    return call_model(
        client,
        log,
        "test-run",
        7,
        "system text",
        [{"name": "tool"}],
        [{"role": "user", "content": "hi"}],
        {"type": "any"},
        input_tokens=input_tokens,
        money_left=money_left,
        deadline=time.time() + seconds_left,
    )


def test_worst_case_cost():
    assert worst_case_cost(60_000) == pytest.approx(0.0095)


def test_reported_cost_wins():
    assert usage_cost(usage(cost=0.002, input_tokens=1)) == 0.002


def test_cost_from_tokens():
    assert usage_cost(usage(input_tokens=10_000, output_tokens=1_000)) == pytest.approx(0.0015)


def test_zero_reported_cost_is_not_trusted():
    fields = usage(cost=0, input_tokens=10_000, output_tokens=1_000)
    assert usage_cost(fields) == pytest.approx(0.0015)


def test_cost_from_cached_tokens():
    fields = usage(
        cost=None,
        input_tokens=1_000,
        output_tokens=0,
        cache_read_input_tokens=10_000,
        cache_creation_input_tokens=8_000,
    )
    assert usage_cost(fields) == pytest.approx(0.0012)


def test_cache_fields_can_be_none():
    fields = usage(input_tokens=10_000, output_tokens=0, cache_read_input_tokens=None)
    assert usage_cost(fields) == pytest.approx(0.001)


def test_empty_usage_is_not_free():
    assert usage_cost(None) == pytest.approx(0.0095)


@pytest.mark.parametrize("fields", [{}, {"input_tokens": 5}, {"output_tokens": 5}])
def test_missing_tokens_are_not_free(fields):
    assert usage_cost(FakeUsage(fields)) == pytest.approx(WORST)


@pytest.mark.parametrize("cost", [float("nan"), float("inf"), -1.0, "0.1"])
def test_impossible_reported_cost_is_ignored(cost):
    assert usage_cost(usage(cost=cost)) == pytest.approx(WORST)


def test_successful_call_is_logged_with_the_request(log):
    client = FakeClient([FakeResponse(0.002)])

    response, cost = call(client, log)

    assert cost == 0.002
    assert response.usage.to_dict()["cost"] == 0.002
    assert log.total("test-run", 7) == pytest.approx(0.002)
    assert client.requests == [
        {
            "model": config.MODEL,
            "max_tokens": config.MAX_OUTPUT_TOKENS,
            "system": "system text",
            "tools": [{"name": "tool"}],
            "messages": [{"role": "user", "content": "hi"}],
            "tool_choice": {"type": "any"},
            "cache_control": {"type": "ephemeral"},
        }
    ]


def test_no_call_without_money(log):
    client = FakeClient([FakeResponse(0.002)])
    with pytest.raises(BudgetError, match="money"):
        call(client, log, money_left=0.009)
    assert client.calls == 0


def test_no_call_over_token_limit(log):
    client = FakeClient([FakeResponse(0.002)])
    with pytest.raises(BudgetError, match="token"):
        call(client, log, input_tokens=60_001)
    assert client.calls == 0


def test_no_call_past_deadline(log):
    client = FakeClient([FakeResponse(0.002)])
    with pytest.raises(BudgetError, match="time"):
        call(client, log, seconds_left=config.CALL_TIMEOUT_SECONDS - 1)
    assert client.calls == 0


def test_timeout_is_charged_then_retried(log):
    client = FakeClient([timeout_error(), FakeResponse(0.002)])

    response, cost = call(client, log)

    assert client.calls == 2
    assert cost == pytest.approx(WORST + 0.002)
    assert log.total("test-run", 7) == pytest.approx(WORST + 0.002)


def test_only_one_retry(log):
    client = FakeClient([timeout_error(), timeout_error()])
    with pytest.raises(anthropic.APITimeoutError):
        call(client, log)
    assert client.calls == 2
    assert log.total() == pytest.approx(2 * WORST)


@pytest.mark.parametrize(
    "error",
    [
        status_error(anthropic.APIStatusError, 408),
        status_error(anthropic.InternalServerError, 500),
        status_error(anthropic.APIStatusError, 529),
    ],
)
def test_server_failure_is_charged_then_retried(log, error, sleeps):
    client = FakeClient([error, FakeResponse(0.002)])

    response, cost = call(client, log)

    assert client.calls == 2
    assert cost == pytest.approx(WORST + 0.002)
    assert log.total() == pytest.approx(WORST + 0.002)
    assert sleeps == [llm.RETRY_WAIT_SECONDS]


def test_rate_limit_waits_and_is_not_charged(log, sleeps):
    error = status_error(anthropic.RateLimitError, 429)
    client = FakeClient([error, FakeResponse(0.002)])

    response, cost = call(client, log)

    assert client.calls == 2
    assert cost == pytest.approx(0.002)
    assert log.total() == pytest.approx(0.002)
    assert sleeps == [llm.RETRY_WAIT_SECONDS]
    assert llm.RETRY_WAIT_SECONDS == 5


def test_deadline_includes_the_retry_wait(log, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(llm.time, "time", lambda: now[0])
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: now.append(now.pop() + seconds))
    error = status_error(anthropic.RateLimitError, 429)
    client = FakeClient([error, FakeResponse(0.002)])

    with pytest.raises(anthropic.RateLimitError):
        call_model(client, log, "r", 1, "s", [], [], {}, 100, 1.0, deadline=1047.0)

    assert client.calls == 1


@pytest.mark.parametrize(
    "error",
    [
        status_error(anthropic.BadRequestError, 400),
        status_error(anthropic.AuthenticationError, 401),
        status_error(anthropic.PermissionDeniedError, 403),
        status_error(anthropic.ConflictError, 409),
    ],
)
def test_refused_call_is_free_and_not_retried(log, error):
    client = FakeClient([error, FakeResponse(0.002)])
    with pytest.raises(type(error)):
        call(client, log)
    assert client.calls == 1
    assert log.total() == 0


def test_reply_without_content_is_charged_and_not_retried(log):
    client = FakeClient([FakeResponse(0.002, content=None), FakeResponse(0.002)])

    with pytest.raises(RuntimeError, match="the model reply has no content"):
        call(client, log)

    assert client.calls == 1
    assert log.total("test-run", 7) == pytest.approx(WORST)
    assert '"ok"' not in log.path.read_text()


def test_no_retry_without_money_after_timeout(log):
    client = FakeClient([connection_error(), FakeResponse(0.002)])
    with pytest.raises(anthropic.APIConnectionError):
        call(client, log, money_left=0.015)
    assert client.calls == 1
    assert log.total() == pytest.approx(WORST)


def test_no_retry_past_deadline(log, monkeypatch):
    client = FakeClient([timeout_error(), FakeResponse(0.002)])
    clock = iter([1000.0, 1100.0])
    monkeypatch.setattr(llm.time, "time", lambda: next(clock, 1100.0))
    with pytest.raises(anthropic.APITimeoutError):
        call_model(client, log, "r", 1, "s", [], [], {}, 100, 1.0, deadline=1100.0)
    assert client.calls == 1


@pytest.mark.parametrize("error", [ValueError("bad body"), KeyboardInterrupt()])
def test_unknown_failure_is_charged_and_not_retried(log, error):
    client = FakeClient([error, FakeResponse(0.002)])
    with pytest.raises(type(error)):
        call(client, log)
    assert client.calls == 1
    assert log.total("test-run", 7) == pytest.approx(WORST)


def test_total_of_missing_file_is_zero(log):
    assert log.total() == 0


def test_total_filters_by_run_and_task(log):
    log.add("a", 1, 0.01, "ok")
    log.add("a", 2, 0.02, "ok")
    log.add("b", 1, 0.04, "ok")

    assert log.total() == pytest.approx(0.07)
    assert log.total("a") == pytest.approx(0.03)
    assert log.total("a", 2) == pytest.approx(0.02)
    assert log.total(task_id=1) == pytest.approx(0.05)


def test_line_shape(log):
    log.add("step0", 0, 6.22e-05, "api check")

    record = json.loads(log.path.read_text())

    assert list(record) == ["time", "run", "task_id", "cost", "note"]
    assert record["cost"] == 6.22e-05


def test_total_survives_broken_last_line(tmp_path):
    log = SpendLog(tmp_path / "spend.jsonl")
    log.add("a", 1, 0.01, "ok")
    with open(log.path, "a") as file:
        file.write('{"time": 1, "run": "a", "ta')

    assert log.total() == pytest.approx(0.0195)
    assert log.total("other-run", 99) == pytest.approx(WORST)


def test_add_after_broken_line_starts_a_new_line(log):
    log.add("a", 1, 0.01, "ok")
    with open(log.path, "a") as file:
        file.write('{"time": 1, "run": "a", "ta')

    log.add("a", 1, 0.02, "ok")

    assert log.total("a", 1) == pytest.approx(0.03 + WORST)


@pytest.mark.parametrize("line", ["[1]", "{}", '{"run": "a", "task_id": 1, "cost": NaN}'])
def test_line_without_a_usable_cost_counts_as_worst_case(log, line):
    log.path.parent.mkdir(parents=True)
    log.path.write_text(line + "\n")

    assert log.total("a", 1) == pytest.approx(WORST)


def test_make_client_reads_key_from_env_file(tmp_path, monkeypatch):
    env_file = tmp_path / "fake.env"
    env_file.write_text("OPENROUTER_API_KEY=fake-key\n")
    monkeypatch.setattr(llm, "ENV_PATH", env_file)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    client = make_client()

    assert client.auth_token == "fake-key"
    assert client.api_key is None
    assert client.max_retries == 0
    assert client.timeout == config.CALL_TIMEOUT_SECONDS
    assert str(client.base_url).startswith(config.BASE_URL)


def test_make_client_strips_the_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", " fake-key\n")

    client = make_client()

    assert client.auth_token == "fake-key"


def test_make_client_without_key(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "ENV_PATH", tmp_path / "missing.env")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY is missing"):
        make_client()
