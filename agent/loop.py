"""The agent loop: the model asks for tools, we run them and send back the results."""

import json
import time

import anthropic

from agent import config
from agent.llm import BudgetError, call_model, is_retryable, worst_case_cost
from agent.tools import TOOL_SCHEMAS

# Seconds from the start. A normal call ends earlier, so the final call still has time.
NORMAL_DEADLINE_SECONDS = config.TASK_SOFT_SECONDS + config.CALL_TIMEOUT_SECONDS
# Before the forced kill at TASK_HARD_SECONDS.
FINAL_DEADLINE_SECONDS = config.TASK_HARD_SECONDS - 30
# Room kept for the next answer and for one tool result, so the final call still fits.
RESULT_TOKENS = 4_000
CHARS_PER_TOKEN = 3

LIMIT_TEXT = "limit reached, give your best answer now"
TRUNCATED_TEXT = "ERROR: your tool call was cut off and was not executed, send a shorter one"
NO_ANSWER_TEXT = "ERROR: the answer is missing, call finish again with your answer"

SYSTEM_PROMPT = """You answer questions by browsing three local websites with the tools.
- Wiki: an encyclopedia of articles.
- News: news articles with their dates.
- Shop: an online store with products, prices and options.

How to work:
- Call one tool at a time.
- Use search before opening long pages.
- Use find_in_page to locate a fact in a long page.
- When you know the answer, call finish.

Rules:
- answer only from what you read on the sites.
- respect positions exactly as listed (first, third, last and so on).
- check every condition in the question before acting.
- order only if the question asks for it.
- start the answer with the final result: the first sentence must give everything the question asks for.
- if the question asks yes or no, or whether something exists, the first word is Yes or No.
- put the checks and the steps you followed after the first sentence, never before it.
- If the information, page or product does not exist on the sites, say so clearly.
- For an order, include the confirmation code and state which options were left unset."""

FINISH_TOOL = {
    "name": "finish",
    "description": "Give the final answer to the question. This ends the task.",
    "input_schema": {
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
                "description": "The final result in the first sentence, then the explanation",
            }
        },
        "required": ["answer"],
    },
}

TOOLS = TOOL_SCHEMAS + [FINISH_TOOL]


def new_result():
    return {
        "answer": "",
        "limit_reached": None,
        "error": None,
        "tool_calls": 0,
        "model_calls": 0,
        "seconds": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_tokens": 0,
        "cost": 0.0,
        "steps": [],
    }


class AgentState:
    def __init__(self, client, tools, question, start_urls, log, run, task_id):
        self.client = client
        self.tools = tools
        self.log = log
        self.run = run
        self.task_id = task_id
        self.start = time.time()
        # The log may hold earlier attempts of this task under the same run name.
        self.spent_before = log.total(run, task_id)
        self.result = new_result()
        self.done = False

        text = f"Question: {question}\nStart URLs: {', '.join(start_urls)}"
        self.messages = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        first_chars = len(SYSTEM_PROMPT) + len(json.dumps(TOOLS)) + len(text)
        self.next_input_tokens = first_chars // CHARS_PER_TOKEN + 1

    def spent(self):
        return self.log.total(self.run, self.task_id) - self.spent_before


def run_agent(client, tools, question, start_urls, log, run, task_id):
    state = AgentState(client, tools, question, start_urls, log, run, task_id)
    try:
        run_loop(state)
    except Exception as error:
        state.result["error"] = f"{type(error).__name__}: {error}"
    state.result["cost"] = state.spent()
    state.result["seconds"] = time.time() - state.start
    return state.result


def run_loop(state):
    while not state.done:
        limit = find_limit(state)
        if limit:
            ask_final_answer(state, limit)
            return
        try:
            response = send_normal_call(state)
        except BudgetError as error:
            # Money and tokens are what find_limit checks, anything else is the deadline.
            answer_after_failure(state, find_limit(state) or "time", error)
            return
        except (anthropic.APIError, RuntimeError) as error:
            if is_rejected_request(error):
                raise
            answer_after_failure(state, None, error)
            return
        if is_cut_off(response):
            replace_cut_off_reply(state)
            return
        handle_response(state, response)


def final_call_tokens(state):
    return state.next_input_tokens + config.MAX_OUTPUT_TOKENS + RESULT_TOKENS


def find_limit(state):
    # One call is kept for the final answer.
    if state.result["model_calls"] >= config.TASK_MAX_CALLS - 1:
        return "calls"
    final_tokens = final_call_tokens(state)
    money_needed = worst_case_cost(state.next_input_tokens) + worst_case_cost(final_tokens)
    if money_needed > config.TASK_MAX_COST - state.spent():
        return "cost"
    if final_tokens > config.MAX_INPUT_TOKENS:
        return "tokens"
    if time.time() - state.start >= config.TASK_SOFT_SECONDS:
        return "time"
    return None


def send_normal_call(state):
    reserved = worst_case_cost(final_call_tokens(state))
    return send(
        state,
        {"type": "auto", "disable_parallel_tool_use": True},
        money_left=config.TASK_MAX_COST - state.spent() - reserved,
        deadline=state.start + NORMAL_DEADLINE_SECONDS,
    )


def send(state, tool_choice, money_left, deadline):
    response, _ = call_model(
        state.client,
        state.log,
        state.run,
        state.task_id,
        SYSTEM_PROMPT,
        TOOLS,
        state.messages,
        tool_choice,
        input_tokens=state.next_input_tokens,
        money_left=money_left,
        deadline=deadline,
    )
    state.result["model_calls"] += 1
    count_tokens(state, response.usage)
    # Unchanged, thinking blocks included: an edited history is rejected or loses the cache.
    state.messages.append({"role": "assistant", "content": response.content})
    return response


def is_rejected_request(error):
    # A request refused as wrong (400, 401, 403) would be refused again.
    return isinstance(error, anthropic.APIStatusError) and not is_retryable(error)


def is_cut_off(response):
    has_tool_call = any(block.type == "tool_use" for block in response.content)
    return response.stop_reason == "max_tokens" and not has_tool_call


def replace_cut_off_reply(state):
    # Half an answer is not an answer. The reply was never sent back, so it can be removed.
    state.messages.pop()
    state.result["limit_reached"] = "tokens"
    send_final_call(state)


def answer_after_failure(state, limit, first_error):
    # Kept in the steps, so an answer given early because of a failure can be explained.
    text = f"{type(first_error).__name__}: {first_error}"
    state.result["steps"].append({"type": "error", "text": text})
    try:
        ask_final_answer(state, limit)
    except Exception:
        raise first_error
    if not state.result["answer"]:
        raise first_error


def count_tokens(state, usage):
    cache_read = getattr(usage, "cache_read_input_tokens", None) or 0
    cache_write = getattr(usage, "cache_creation_input_tokens", None) or 0
    input_tokens = (getattr(usage, "input_tokens", None) or 0) + cache_read + cache_write
    output_tokens = getattr(usage, "output_tokens", None)

    state.result["input_tokens"] += input_tokens
    state.result["output_tokens"] += output_tokens or 0
    state.result["cached_tokens"] += cache_read

    # The next request holds this input and this output. Missing values are overestimated.
    if output_tokens is None:
        output_tokens = config.MAX_OUTPUT_TOKENS
    state.next_input_tokens = (input_tokens or state.next_input_tokens) + output_tokens


def handle_response(state, response):
    if response.stop_reason == "refusal":
        state.result["error"] = "the model refused to answer"
        state.done = True
        return

    text = read_text(response)
    tool_calls = [block for block in response.content if block.type == "tool_use"]
    if not tool_calls:
        accept_text(state, text)
        return

    if text:
        state.result["steps"].append({"type": "text", "text": text})
    truncated = response.stop_reason == "max_tokens"
    results = []
    for call in tool_calls:
        results.append(handle_tool_call(state, call, truncated))
    if not state.done:
        add_tool_results(state, results)


def read_text(response):
    texts = [block.text for block in response.content if block.type == "text"]
    return "\n".join(texts).strip()


def accept_text(state, text):
    if text:
        state.result["answer"] = text
        state.result["steps"].append({"type": "text", "text": text})
    else:
        state.result["error"] = "the model sent neither an answer nor a tool call"
    state.done = True


def handle_tool_call(state, call, truncated):
    if truncated:
        return tool_result(call, TRUNCATED_TEXT, is_error=True)
    if call.name == "finish":
        return handle_finish(state, call)

    output = state.tools.run(call.name, call.input)
    state.result["tool_calls"] += 1
    state.result["steps"].append(
        {"type": "tool", "name": call.name, "arguments": call.input, "result": output}
    )
    return tool_result(call, output)


def handle_finish(state, call):
    answer = call.input.get("answer")
    if answer is None or not str(answer).strip():
        return tool_result(call, NO_ANSWER_TEXT, is_error=True)
    state.result["answer"] = str(answer)
    state.done = True
    return tool_result(call, "done")


def tool_result(call, content, is_error=False):
    result = {"type": "tool_result", "tool_use_id": call.id, "content": content}
    if is_error:
        result["is_error"] = True
    return result


def add_tool_results(state, results):
    state.messages.append({"role": "user", "content": results})
    new_chars = sum(len(result["content"]) for result in results)
    state.next_input_tokens += new_chars // CHARS_PER_TOKEN + 1


def ask_final_answer(state, limit):
    state.result["limit_reached"] = limit
    # The last message is from the user and not sent yet, so it can still be extended.
    state.messages[-1]["content"].append({"type": "text", "text": LIMIT_TEXT})
    state.next_input_tokens += len(LIMIT_TEXT) // CHARS_PER_TOKEN + 1

    send_final_call(state)


def send_final_call(state):
    response = send(
        state,
        {"type": "tool", "name": "finish"},
        money_left=config.TASK_MAX_COST - state.spent(),
        deadline=state.start + FINAL_DEADLINE_SECONDS,
    )
    if is_cut_off(response):
        state.result["error"] = "the final answer was cut off"
        return
    handle_response(state, response)
    if not state.result["answer"] and not state.result["error"]:
        state.result["error"] = "the final call gave no answer"
