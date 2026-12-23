import json
import math
import os
import time
from pathlib import Path

import anthropic
from dotenv import dotenv_values

from agent import config

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
RETRY_WAIT_SECONDS = 5


class BudgetError(Exception):
    pass


def make_client():
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        key = dotenv_values(ENV_PATH).get("OPENROUTER_API_KEY")
    # A trailing newline would make the HTTP library print the key in its error.
    key = (key or "").strip()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is missing: add it to the .env file")
    # max_retries=0: hidden SDK retries would spend money that is never logged.
    return anthropic.Anthropic(
        base_url=config.BASE_URL,
        auth_token=key,
        max_retries=0,
        timeout=config.CALL_TIMEOUT_SECONDS,
    )


def is_valid_cost(cost):
    # NaN would make every later budget comparison False, so nothing would stop.
    return isinstance(cost, (int, float)) and math.isfinite(cost) and cost >= 0


def usage_cost(usage):
    if usage is None:
        return worst_case_cost(config.MAX_INPUT_TOKENS)
    fields = usage.to_dict()
    cost = fields.get("cost")
    if is_valid_cost(cost) and cost > 0:
        return cost
    input_tokens = fields.get("input_tokens")
    output_tokens = fields.get("output_tokens")
    if input_tokens is None or output_tokens is None:
        return worst_case_cost(config.MAX_INPUT_TOKENS)
    cache_read = fields.get("cache_read_input_tokens") or 0
    cache_write = fields.get("cache_creation_input_tokens") or 0
    total = (
        input_tokens * config.PRICE_INPUT
        + cache_read * config.PRICE_CACHE_READ
        + cache_write * config.PRICE_CACHE_WRITE
        + output_tokens * config.PRICE_OUTPUT
    )
    return total / 1_000_000


def worst_case_cost(input_tokens):
    total = (
        input_tokens * config.PRICE_CACHE_WRITE
        + config.MAX_OUTPUT_TOKENS * config.PRICE_OUTPUT
    )
    return total / 1_000_000


def read_record(line):
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(record, dict) or not is_valid_cost(record.get("cost")):
        return None
    return record


class SpendLog:
    def __init__(self, path):
        self.path = Path(path)

    def add(self, run, task_id, cost, note):
        record = {
            "time": time.time(),
            "run": run,
            "task_id": task_id,
            "cost": cost,
            "note": note,
        }
        # The leading newline keeps a half line left by a crash on its own.
        line = "\n" + json.dumps(record) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as file:
            file.write(line)
            file.flush()
            os.fsync(file.fileno())

    def total(self, run=None, task_id=None):
        if not self.path.exists():
            return 0.0
        total = 0.0
        for line in self.path.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            record = read_record(line)
            if record is None:
                # Its run and task are unknown, so it counts in every total.
                total += worst_case_cost(config.MAX_INPUT_TOKENS)
                continue
            if run is not None and record.get("run") != run:
                continue
            if task_id is not None and record.get("task_id") != task_id:
                continue
            total += record["cost"]
        return total


def find_blocking_limit(input_tokens, money_left, deadline):
    if input_tokens > config.MAX_INPUT_TOKENS:
        return "token limit: the input is too long"
    if worst_case_cost(input_tokens) > money_left:
        return "money limit: not enough money left for this call"
    if time.time() + config.CALL_TIMEOUT_SECONDS > deadline:
        return "time limit: not enough time left for this call"
    return None


def may_be_billed(error):
    if isinstance(error, anthropic.APIStatusError):
        # On 408 and 5xx the gateway may give up while the model keeps working.
        return error.status_code == 408 or error.status_code >= 500
    # No status code (timeout, bad reply, Ctrl+C): the cost is unknown.
    return True


def send_once(client, log, run, task_id, request, input_tokens):
    try:
        response = client.messages.create(**request)
        # OpenRouter can answer 200 with an error body instead of a reply.
        if response.content is None:
            raise RuntimeError("the model reply has no content")
        cost = usage_cost(response.usage)
    except BaseException as error:
        if may_be_billed(error):
            note = "worst case: " + type(error).__name__
            log.add(run, task_id, worst_case_cost(input_tokens), note)
        raise
    log.add(run, task_id, cost, "ok")
    return response, cost


def is_retryable(error):
    if isinstance(error, (anthropic.RateLimitError, anthropic.APIConnectionError)):
        return True
    if isinstance(error, anthropic.APIStatusError):
        return error.status_code == 408 or error.status_code >= 500
    return False


def call_model(client, log, run, task_id, system, tools, messages, tool_choice,
               input_tokens, money_left, deadline):
    reason = find_blocking_limit(input_tokens, money_left, deadline)
    if reason:
        raise BudgetError(reason)
    request = {
        "model": config.MODEL,
        "max_tokens": config.MAX_OUTPUT_TOKENS,
        "system": system,
        "tools": tools,
        "messages": messages,
        "tool_choice": tool_choice,
        "cache_control": {"type": "ephemeral"},
    }
    try:
        return send_once(client, log, run, task_id, request, input_tokens)
    except anthropic.APIError as error:
        if not is_retryable(error):
            raise
        first_cost = 0.0
        if may_be_billed(error):
            first_cost = worst_case_cost(input_tokens)
        # At once, the second attempt would often meet the same problem.
        time.sleep(RETRY_WAIT_SECONDS)
        if find_blocking_limit(input_tokens, money_left - first_cost, deadline):
            raise
    response, cost = send_once(client, log, run, task_id, request, input_tokens)
    return response, first_cost + cost
