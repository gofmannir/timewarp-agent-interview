"""Replay saved runs inside the official BrowserGym environment, without calling the model.

python -m agent.check_browsergym --run dev2
"""

import argparse
import json
import os
import re
import sys

from agent import config
from agent.run_task import JUDGE_VARIABLES, RUNS_DIR
from agent.tools import BrowserTools
from twkit import Sites, load

TASK_IDS = (163, 206, 229)
ORDER_CODE_PATTERN = r"Confirmation code: ([A-Z0-9]{10})"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m agent.check_browsergym")
    parser.add_argument("--run", default="dev2")
    run = parser.parse_args(argv).run
    if Sites.running_version() != config.UI_VERSION:
        sys.exit(f"Not started: the sites are not running at version {config.UI_VERSION}")
    # This check is free: without these the environment cannot call a judge model.
    for name in JUDGE_VARIABLES:
        os.environ.pop(name, None)

    different = 0
    for task_id in TASK_IDS:
        if not check_task(load()[task_id], run):
            different += 1
    print(f"{len(TASK_IDS) - different}/{len(TASK_IDS)} tasks give the same result")
    if different:
        sys.exit(1)


def check_task(task, run):
    saved = json.loads((RUNS_DIR / run / f"{task.id}.json").read_text())
    reward, problems = replay(task, saved)
    if (reward == 1.0) != saved["passed"]:
        problems.append("the reward does not match the saved result")
    verdict = "DIFFERENT: " + "; ".join(problems) if problems else "same"
    print(f"task {task.id}: saved passed={saved['passed']}, reward={reward}, {verdict}")
    return not problems


def replay(task, saved):
    env = task.env(headless=True, slow_mo=0)
    try:
        env.reset()
        session = f"check{task.id}x{os.getpid()}"
        tools = BrowserTools(env.unwrapped.page, session)
        problems = replay_steps(tools, task.id, saved["steps"])
        # repr() makes a valid Python string even when the answer has quotes or new lines.
        action = f"send_msg_to_user({saved['answer']!r})"
        observation, reward, _, _, _ = env.step(action)
        if observation["last_action_error"]:
            problems.append(observation["last_action_error"])
        return reward, problems
    finally:
        env.close()


def replay_steps(tools, task_id, steps):
    problems = []
    for step in steps:
        if step["type"] != "tool":
            continue
        arguments = use_new_session(step["arguments"], task_id, tools.shop_session)
        output = tools.run(step["name"], arguments)
        if output.startswith("ERROR") and not step["result"].startswith("ERROR"):
            problems.append(f"{step['name']} failed: {output}")
        # The answer we send is the saved one, so its order code must still be right.
        old_codes = re.findall(ORDER_CODE_PATTERN, step["result"])
        new_codes = re.findall(ORDER_CODE_PATTERN, output)
        if old_codes != new_codes:
            problems.append(f"order code was {old_codes}, now {new_codes}")
    return problems


def use_new_session(arguments, task_id, session):
    # Saved shop URLs hold the session of the old process.
    updated = {}
    for name, value in arguments.items():
        if isinstance(value, str):
            value = re.sub(rf"agent{task_id}x\d+", session, value)
        updated[name] = value
    return updated


if __name__ == "__main__":
    main()
