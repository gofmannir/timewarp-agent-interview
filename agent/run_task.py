"""Run one TimeWarp task: python -m agent.run_task --task 163 --run NAME"""

import argparse
import json
import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

from agent import config
from agent.llm import SpendLog, make_client
from agent.loop import new_result, run_agent
from agent.tools import BrowserTools
from twkit import Sites, load

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"
ANSWER_PREVIEW = 80
# With any of these set, the benchmark could call a paid judge model.
JUDGE_VARIABLES = ("OPENAI_API_KEY", "TW_JUDGE", "TW_JUDGE_MODEL", "TW_JUDGE_BASE_URL")


def main(argv=None):
    args = read_arguments(argv)
    task = find_task(args.task)
    log = SpendLog(RUNS_DIR / "spend.jsonl")
    check_can_run(task, args.confirm_heldout, log)
    # Created only now, so that a refused run never touches the API key.
    client = create_client()

    result = run_in_browser(client, task, args.run, log)
    add_task_fields(result, task)
    path = RUNS_DIR / args.run / f"{task.id}.json"
    # Saved before grading too: a kill during scoring must not lose a paid result.
    write_result(result, path)
    result["passed"], result["checks"] = grade(task, result["answer"])
    write_result(result, path)
    print_summary(result)


def read_arguments(argv):
    parser = argparse.ArgumentParser(description="Run one TimeWarp task.")
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--confirm-heldout", action="store_true")
    return parser.parse_args(argv)


def find_task(task_id):
    try:
        return load()[task_id]
    except KeyError:
        refuse(f"there is no task {task_id}")


def refuse(reason):
    # sys.exit with a text prints it as one line and exits with code 1.
    sys.exit(f"Not started: {reason}")


def check_can_run(task, confirm_heldout, log):
    if task.split != "dev" and not confirm_heldout:
        refuse(f"task {task.id} is held out, add --confirm-heldout to run it")
    if log.total() + config.TASK_MAX_COST > config.DEV_BUDGET:
        refuse(f"budget: {log.total():.4f} of {config.DEV_BUDGET:.2f} USD already spent")
    if Sites.running_version() != config.UI_VERSION:
        refuse(f"the sites are not running at version {config.UI_VERSION}")


def create_client():
    try:
        return make_client()
    except RuntimeError as error:
        refuse(str(error))


def run_in_browser(client, task, run, log):
    result = None
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                shop_session = f"agent{task.id}x{os.getpid()}"
                tools = BrowserTools(browser.new_page(), shop_session)
                result = run_agent(
                    client, tools, task.intent, task.start_urls, log, run, task.id
                )
            finally:
                browser.close()
    except Exception as error:
        # A failure while closing must not throw away a result that was already paid for.
        if result is None:
            result = new_result()
            result["error"] = f"browser: {type(error).__name__}: {error}"
    return result


def add_task_fields(result, task):
    result["task_id"] = task.id
    result["split"] = task.split
    result["ui_version"] = config.UI_VERSION
    result["status"] = "error" if result["error"] else "completed"
    result["passed"] = None
    result["checks"] = [{"reason": "not graded yet"}]


def grade(task, answer):
    if task.split != "dev":
        return None, []
    if not answer:
        return False, [{"reason": "empty answer"}]
    # Without a judge the judge-graded tasks stay ungraded and cost nothing.
    for name in JUDGE_VARIABLES:
        os.environ.pop(name, None)
    try:
        score = task.score(answer)
    except Exception as error:
        return None, [{"reason": f"score failed: {type(error).__name__}: {error}"}]
    checks = list(score.checks)
    if score.passed is None:
        checks.append({"reason": "a verifier could not grade the answer"})
    return score.passed, checks


def write_result(result, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Renaming is atomic: a killed process never leaves half a result file.
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, default=str))
    temporary.replace(path)


def print_summary(result):
    answer = " ".join(result["answer"].split())[:ANSWER_PREVIEW]
    print(
        f"task {result['task_id']}: passed={result['passed']} cost=${result['cost']:.4f} "
        f"seconds={result['seconds']:.1f} answer={answer}"
    )


if __name__ == "__main__":
    main()
