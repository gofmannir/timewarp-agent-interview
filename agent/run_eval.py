import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import twkit
from agent import config
from agent.llm import SpendLog

REPO = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO / "runs"
POLL_SECONDS = 0.5
RESULT_FIELDS = {
    "task_id", "status", "passed", "answer", "limit_reached", "error", "tool_calls",
    "seconds", "input_tokens", "output_tokens", "cached_tokens", "cost",
}
clock = time.monotonic
stop_requested = False


class RunningTask:
    def __init__(self, task_id, process, spent_before):
        self.task_id = task_id
        self.process = process
        self.spent_before = spent_before
        self.started_at = clock()


def request_stop(signal_number, frame):
    global stop_requested
    stop_requested = True


def default_command(task_id, run):
    return [sys.executable, "-m", "agent.run_task", "--task", str(task_id), "--run", run]


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def write_json(path, data):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2))
    os.replace(temporary, path)


def read_result(path):
    result = read_json(path)
    if isinstance(result, dict) and RESULT_FIELDS <= result.keys():
        return result
    return None


def read_requested(run_dir):
    requested = read_json(run_dir / "tasks.json")
    if isinstance(requested, list):
        return requested
    return []


def save_requested(run_dir, task_ids):
    merged = sorted(set(read_requested(run_dir)) | set(task_ids))
    write_json(run_dir / "tasks.json", merged)


def tasks_to_run(task_ids, run_dir, split, rerun):
    selected = []
    for task_id in task_ids:
        if split == "heldout":
            # A held-out task gets one attempt only, even if that attempt died.
            skip = (run_dir / f"{task_id}.started").exists()
        else:
            result = read_result(run_dir / f"{task_id}.json")
            skip = not rerun and result is not None and result["status"] == "completed"
        if not skip:
            selected.append(task_id)
    return selected


def keep_old_result(run_dir, task_id):
    path = run_dir / f"{task_id}.json"
    if not path.exists():
        return
    number = 1
    while (run_dir / f"{task_id}.{number}.json").exists():
        number += 1
    path.rename(run_dir / f"{task_id}.{number}.json")


def take_lock(run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = open(run_dir / "lock", "a+")
    try:
        # The system frees this lock when the process dies, so it can never be left over.
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None
    lock.truncate(0)
    lock.write(str(os.getpid()))
    lock.flush()
    return lock


def has_money(log, run, running, launch_start, max_cost):
    reserved = 0.0
    for task in running:
        used = log.total(run, task.task_id) - task.spent_before
        reserved += max(0.0, config.TASK_MAX_COST - used)
    total = log.total()
    needed = reserved + config.TASK_MAX_COST
    # The small margin absorbs float rounding, for example 0.1 + 0.05.
    within_launch = total - launch_start + needed <= max_cost + 1e-9
    within_budget = total + needed <= config.DEV_BUDGET + 1e-9
    return within_launch and within_budget


def start_task(task_id, run, log, command, confirm_heldout):
    run_dir = RUNS_DIR / run
    keep_old_result(run_dir, task_id)
    arguments = command(task_id, run)
    if confirm_heldout:
        arguments.append("--confirm-heldout")
        (run_dir / f"{task_id}.started").touch()
    spent_before = log.total(run, task_id)
    with open(run_dir / f"{task_id}.log", "ab") as output:
        # A new session gives the child its own group, so the browser dies with it.
        process = subprocess.Popen(
            arguments, cwd=REPO, stdin=subprocess.DEVNULL, stdout=output,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
    return RunningTask(task_id, process, spent_before)


def kill_group(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    process.wait()


def failed_result(task_id, status, error, seconds, cost):
    split = "dev" if task_id in twkit.load().dev else "heldout"
    return {
        "task_id": task_id, "split": split, "ui_version": 1, "status": status,
        "passed": None, "checks": [], "answer": "", "limit_reached": None,
        "error": error, "tool_calls": 0, "model_calls": 0, "seconds": seconds,
        "input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "cost": cost,
        "steps": [],
    }


def finish_task(task, run, log, kill_reason):
    # Also after a normal exit: a browser may still be alive in the group.
    kill_group(task.process)
    path = RUNS_DIR / run / f"{task.task_id}.json"
    result = read_result(path)
    if kill_reason or result is None:
        used = log.total(run, task.task_id) - task.spent_before
        status = "killed"
        error = kill_reason
        if not kill_reason:
            status = "crashed"
            error = (f"the process ended with code {task.process.returncode} and no result "
                     "file; it may have refused to start, the full task cost was charged anyway")
        log.add(run, task.task_id, max(0.0, config.TASK_MAX_COST - used), status)
        if result is None:
            cost = log.total(run, task.task_id) - task.spent_before
            seconds = clock() - task.started_at
            result = failed_result(task.task_id, status, error, seconds, cost)
            write_json(path, result)
    print(f"task {task.task_id}: {result['status']}, passed={result['passed']}, "
          f"cost ${result['cost']:.4f}", flush=True)


def finish_ended_tasks(running, run, log):
    for task in list(running):
        if task.process.poll() is not None:
            finish_task(task, run, log, None)
        elif clock() - task.started_at > config.TASK_HARD_SECONDS:
            reason = f"killed after {config.TASK_HARD_SECONDS} seconds"
            finish_task(task, run, log, reason)
        else:
            continue
        running.remove(task)


def schedule(task_ids, run, max_cost, parallel, command, confirm_heldout, log):
    launch_start = log.total()
    waiting = list(task_ids)
    running = []
    stop_reason = None
    try:
        while True:
            finish_ended_tasks(running, run, log)
            if stop_requested:
                return "interrupted"
            while waiting and len(running) < parallel and not stop_reason:
                if stop_requested or not has_money(log, run, running, launch_start, max_cost):
                    break
                if twkit.Sites.running_version() != 1:
                    stop_reason = "the sites are not running at UI version 1"
                    break
                task_id = waiting.pop(0)
                running.append(start_task(task_id, run, log, command, confirm_heldout))
            if not running and not stop_requested:
                if waiting and not stop_reason:
                    stop_reason = "not enough money for another task (--max-cost or dev budget)"
                return stop_reason
            time.sleep(POLL_SECONDS)
    finally:
        # Ctrl+C or a bug here must not leave children spending money.
        for task in running:
            kill_reason = None
            if task.process.poll() is None:
                kill_reason = "killed because the run was interrupted"
            finish_task(task, run, log, kill_reason)
        passed = 0
        for task_id in task_ids:
            result = read_result(RUNS_DIR / run / f"{task_id}.json")
            if task_id not in waiting and result and result["passed"] is True:
                passed += 1
        cost = log.total() - launch_start
        print(f"run {run}: {passed}/{len(task_ids)} passed, spent ${cost:.4f}", flush=True)


def resume_message(task_ids, run, max_cost, confirm_heldout):
    ids = " ".join(str(task_id) for task_id in task_ids)
    text = f"python -m agent.run_eval --run {run} --max-cost {max_cost} --tasks {ids}"
    if confirm_heldout:
        text += " --confirm-heldout"
    return "To resume: " + text


def run_all(task_ids, run, max_cost, parallel, command=default_command,
            confirm_heldout=False):
    global stop_requested
    run_dir = RUNS_DIR / run
    lock = take_lock(run_dir)
    if lock is None:
        owner = (run_dir / "lock").read_text()
        return f"run '{run}' is already active in process {owner}"
    stop_requested = False
    old_interrupt = signal.signal(signal.SIGINT, request_stop)
    old_terminate = signal.signal(signal.SIGTERM, request_stop)
    try:
        save_requested(run_dir, task_ids)
        log = SpendLog(RUNS_DIR / "spend.jsonl")
        reason = schedule(task_ids, run, max_cost, parallel, command, confirm_heldout, log)
        if reason == "interrupted":
            print(resume_message(task_ids, run, max_cost, confirm_heldout))
        return reason
    finally:
        signal.signal(signal.SIGINT, old_interrupt)
        signal.signal(signal.SIGTERM, old_terminate)
        lock.close()


def parse_arguments(argv):
    parser = argparse.ArgumentParser(prog="python -m agent.run_eval")
    parser.add_argument("--run", required=True)
    parser.add_argument("--max-cost", type=float, required=True)
    parser.add_argument("--tasks", type=int, nargs="+")
    parser.add_argument("--parallel", type=int, default=config.PARALLEL_TASKS)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--confirm-heldout", action="store_true")
    arguments = parser.parse_args(argv)
    if arguments.parallel < 1:
        parser.error("--parallel must be at least 1")
    if arguments.rerun and not arguments.tasks:
        parser.error("--rerun needs --tasks")
    dataset = twkit.load()
    if not arguments.tasks:
        arguments.tasks = dataset.dev.ids
    arguments.tasks = list(dict.fromkeys(arguments.tasks))
    unknown = [task_id for task_id in arguments.tasks if task_id not in dataset]
    if unknown:
        parser.error(f"unknown task ids: {unknown}")
    dev_count = len([task_id for task_id in arguments.tasks if task_id in dataset.dev])
    if arguments.confirm_heldout and dev_count > 0:
        parser.error("--confirm-heldout accepts held-out tasks only, do not mix in dev tasks")
    if not arguments.confirm_heldout and dev_count < len(arguments.tasks):
        parser.error("held-out tasks need --confirm-heldout")
    return arguments


def main(argv=None):
    arguments = parse_arguments(argv)
    split = "heldout" if arguments.confirm_heldout else "dev"
    task_ids = tasks_to_run(arguments.tasks, RUNS_DIR / arguments.run, split, arguments.rerun)
    if not task_ids:
        print("nothing to run: every task is already done")
        return
    reason = run_all(task_ids, arguments.run, arguments.max_cost, arguments.parallel,
                     confirm_heldout=arguments.confirm_heldout)
    if reason:
        print(f"stopped early: {reason}")
        sys.exit(1)


if __name__ == "__main__":
    main()
