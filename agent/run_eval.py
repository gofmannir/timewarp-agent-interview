"""Run many tasks in parallel: python -m agent.run_eval --run NAME --max-cost USD"""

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
from agent.llm import SpendLog, is_valid_cost, make_client

REPO = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO / "runs"
POLL_SECONDS = 0.5
RESULT_FIELDS = {
    "task_id", "status", "passed", "answer", "limit_reached", "error", "tool_calls",
    "seconds", "input_tokens", "output_tokens", "cached_tokens", "cost",
}
NUMBER_FIELDS = [
    "tool_calls", "seconds", "input_tokens", "output_tokens", "cached_tokens", "cost",
]
clock = time.monotonic
stop_requested = False


class RunningTask:
    def __init__(self, task_id, process, spent_before):
        self.task_id = task_id
        self.process = process
        self.spent_before = spent_before
        self.started_at = clock()
        self.kill_reason = None


def request_stop(signal_number, frame):
    global stop_requested
    stop_requested = True


def install_stop_handlers():
    # SIGHUP arrives when the terminal is closed.
    for signal_number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signal_number, request_stop)


def say(text):
    try:
        print(text, flush=True)
    except OSError:
        # The terminal is gone, but the results must still be recorded.
        pass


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
    if not isinstance(result, dict) or not RESULT_FIELDS <= result.keys():
        return None
    if not all(is_valid_cost(result[field]) for field in NUMBER_FIELDS):
        return None
    return result


def read_requested(run_dir):
    requested = read_json(run_dir / "tasks.json")
    if isinstance(requested, list):
        return requested
    return []


def save_requested(run_dir, task_ids):
    merged = sorted(set(read_requested(run_dir)) | set(task_ids))
    write_json(run_dir / "tasks.json", merged)


def heldout_marker(task_id):
    # Outside the run folder, so another run name does not give a second attempt.
    return RUNS_DIR / "heldout_started" / str(task_id)


def tasks_to_run(task_ids, run_dir, split, rerun):
    selected = []
    for task_id in task_ids:
        if split == "heldout":
            # A held-out task gets one attempt only, even if that attempt died.
            skip = heldout_marker(task_id).exists()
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


def take_lock():
    # One lock for every run name, because all runs share the same budget.
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    lock = open(RUNS_DIR / "lock", "a+")
    try:
        # The system frees this lock when its last holder dies, so it is never left over.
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


def start_task(task_id, run, log, command, confirm_heldout, lock):
    run_dir = RUNS_DIR / run
    arguments = command(task_id, run)
    if confirm_heldout:
        arguments.append("--confirm-heldout")
        heldout_marker(task_id).parent.mkdir(exist_ok=True)
        heldout_marker(task_id).touch()
    spent_before = log.total(run, task_id)
    with open(run_dir / f"{task_id}.log", "ab") as output:
        # A new session gives the child its own group, so the browser dies with it.
        # The child inherits the lock: if this process is killed, no new launch can start.
        process = subprocess.Popen(
            arguments, cwd=REPO, stdin=subprocess.DEVNULL, stdout=output,
            stderr=subprocess.STDOUT, start_new_session=True, pass_fds=[lock.fileno()],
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
        "task_id": task_id, "split": split, "ui_version": config.UI_VERSION, "status": status,
        "passed": None, "checks": [], "answer": "", "limit_reached": None,
        "error": error, "tool_calls": 0, "model_calls": 0, "seconds": seconds,
        "input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "cost": cost,
        "steps": [],
    }


def finish_task(task, run, log):
    # Also after a normal exit: a browser may still be alive in the group.
    kill_group(task.process)
    path = RUNS_DIR / run / f"{task.task_id}.json"
    result = read_result(path)
    if task.kill_reason or result is None:
        used = log.total(run, task.task_id) - task.spent_before
        status = "killed"
        error = task.kill_reason
        if not error:
            status = "crashed"
            error = (f"the process ended with code {task.process.returncode} and no result "
                     "file; it may have refused to start, the full task cost was charged anyway")
        log.add(run, task.task_id, max(0.0, config.TASK_MAX_COST - used), status)
        if result is None:
            cost = log.total(run, task.task_id) - task.spent_before
            seconds = clock() - task.started_at
            result = failed_result(task.task_id, status, error, seconds, cost)
            write_json(path, result)
    say(f"task {task.task_id}: {result['status']}, passed={result['passed']}, "
        f"cost ${result['cost']:.4f}")


def find_kill_reason(task, run, log):
    used = log.total(run, task.task_id) - task.spent_before
    if used > config.TASK_MAX_COST + 1e-9:
        return f"killed: it logged ${used:.4f}, over the cost limit of one task"
    if clock() - task.started_at > config.TASK_HARD_SECONDS:
        return f"killed after {config.TASK_HARD_SECONDS} seconds"
    return None


def finish_ended_tasks(running, run, log):
    for task in list(running):
        if task.process.poll() is None:
            task.kill_reason = find_kill_reason(task, run, log)
            if not task.kill_reason:
                continue
        finish_task(task, run, log)
        running.remove(task)


def stop_all(running, run, log):
    # Kill everything first: an error while recording one task must not spare the others.
    for task in running:
        if task.process.poll() is None:
            task.kill_reason = "killed because the run was interrupted"
        kill_group(task.process)
    for task in running:
        try:
            finish_task(task, run, log)
        except OSError as error:
            say(f"task {task.task_id}: could not record the result: {error}")


def schedule(task_ids, run, max_cost, parallel, command, confirm_heldout, log, lock,
             launch_start):
    waiting = list(task_ids)
    running = []
    stop_reason = None
    try:
        while running or (waiting and not stop_reason):
            finish_ended_tasks(running, run, log)
            if stop_requested:
                return "interrupted"
            if waiting and not stop_reason and len(running) < parallel:
                if has_money(log, run, running, launch_start, max_cost):
                    if twkit.Sites.running_version() != config.UI_VERSION:
                        stop_reason = f"the sites are not running at UI version {config.UI_VERSION}"
                    else:
                        task = start_task(waiting.pop(0), run, log, command,
                                          confirm_heldout, lock)
                        running.append(task)
                    continue
                if not running:
                    return "not enough money for another task (--max-cost or dev budget)"
            time.sleep(POLL_SECONDS)
        return stop_reason
    finally:
        # Ctrl+C or a bug here must not leave children spending money.
        stop_all(running, run, log)


def print_summary(task_ids, run, confirm_heldout, spent):
    results = [read_result(RUNS_DIR / run / f"{task_id}.json") for task_id in task_ids]
    results = [result for result in results if result]
    if confirm_heldout:
        completed = len([result for result in results if result["status"] == "completed"])
        score = f"Completed: {completed}/{len(task_ids)}, not graded here"
    else:
        passed = len([result for result in results if result["passed"] is True])
        score = f"{passed}/{len(task_ids)} passed"
    say(f"this launch: {score}, spent ${spent:.4f}")


def resume_message(task_ids, run, max_cost, confirm_heldout):
    ids = " ".join(str(task_id) for task_id in task_ids)
    text = f"python -m agent.run_eval --run {run} --max-cost {max_cost} --tasks {ids}"
    if confirm_heldout:
        text += " --confirm-heldout"
    return "To resume: " + text


def run_all(task_ids, run, max_cost, parallel, command=default_command,
            confirm_heldout=False, rerun=False):
    lock = take_lock()
    if lock is None:
        owner = (RUNS_DIR / "lock").read_text()
        return (f"another run is active (launched by process {owner}), or tasks of a stopped "
                "launch are still running: wait for them to end")
    try:
        run_dir = RUNS_DIR / run
        run_dir.mkdir(exist_ok=True)
        save_requested(run_dir, task_ids)
        split = "heldout" if confirm_heldout else "dev"
        selected = tasks_to_run(task_ids, run_dir, split, rerun)
        if not selected:
            say("nothing to run: every task is already done")
            return None
        # All old results go now, so a later resume redoes exactly the missing tasks.
        for task_id in selected:
            keep_old_result(run_dir, task_id)
        log = SpendLog(RUNS_DIR / "spend.jsonl")
        launch_start = log.total()
        reason = schedule(selected, run, max_cost, parallel, command, confirm_heldout, log,
                          lock, launch_start)
        print_summary(selected, run, confirm_heldout, log.total() - launch_start)
        if reason == "interrupted":
            say(resume_message(task_ids, run, max_cost, confirm_heldout))
        return reason
    finally:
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
    try:
        # Only checks the setup, so that a missing key does not charge every task.
        make_client()
    except RuntimeError as error:
        sys.exit(f"Not started: {error}")
    install_stop_handlers()
    reason = run_all(arguments.tasks, arguments.run, arguments.max_cost, arguments.parallel,
                     command=default_command, confirm_heldout=arguments.confirm_heldout,
                     rerun=arguments.rerun)
    if reason:
        say(f"stopped early: {reason}")
        sys.exit(1)


if __name__ == "__main__":
    main()
