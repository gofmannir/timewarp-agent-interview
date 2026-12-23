import json
import os
import signal
import subprocess
import sys
import time

import pytest

from agent import config, run_eval
from agent.llm import SpendLog
from twkit import Sites

FAKE_CHILD = '''
import json, os, signal, subprocess, sys, time
from pathlib import Path

runs, run, task_id, mode = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
folder = runs / run


def note(name, text):
    (folder / name).write_text(text)


note(f"{task_id}.seen", " ".join(sys.argv[5:]))
note(f"{task_id}.marker", str((runs / "heldout_started" / str(task_id)).exists()))


def spend(cost):
    with open(runs / "spend.jsonl", "a") as file:
        file.write(json.dumps({"run": run, "task_id": task_id, "cost": cost}) + "\\n")


def write_result(status="completed"):
    result = {"task_id": task_id, "split": "dev", "status": status, "passed": True,
              "checks": [], "answer": "42", "limit_reached": None, "error": None,
              "tool_calls": 2, "model_calls": 3, "seconds": 1.5, "input_tokens": 100,
              "output_tokens": 10, "cached_tokens": 50, "cost": 0.01, "steps": []}
    note(f"{task_id}.json", json.dumps(result))


if mode == "ok" or (mode == "crash_78" and task_id != 78):
    spend(0.01)
    write_result()
elif mode == "exit_1_with_result":
    write_result("error")
    sys.exit(1)
elif mode == "crash_78":
    spend(0.02)
    sys.exit(3)
elif mode == "bad_cost":
    write_result()
    text = (folder / f"{task_id}.json").read_text().replace('"cost": 0.01', '"cost": "free"')
    note(f"{task_id}.json", text)
elif mode == "overspend":
    spend(0.07)
    note(f"{task_id}.pid", str(os.getpid()))
    time.sleep(30)
elif mode == "one_crashes_one_hangs":
    if task_id == 78:
        while not (folder / "108.pid").exists():
            time.sleep(0.01)
        sys.exit(1)
    note(f"{task_id}.pid", str(os.getpid()))
    time.sleep(30)
elif mode == "slow":
    time.sleep(0.3)
    write_result()
elif mode in ("hang", "stubborn", "grandchild", "interrupt", "hangup"):
    if mode == "stubborn":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    if mode == "grandchild":
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        note("grandchild.pid", str(other.pid))
    note(f"{task_id}.pid", str(os.getpid()))
    if mode == "interrupt":
        os.kill(os.getppid(), signal.SIGINT)
    if mode == "hangup":
        os.kill(os.getppid(), signal.SIGHUP)
    time.sleep(30)
'''


@pytest.fixture(autouse=True)
def fake_world(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(run_eval, "POLL_SECONDS", 0.02)
    monkeypatch.setattr(Sites, "running_version", staticmethod(lambda: 1))
    monkeypatch.setattr(run_eval, "make_client", lambda: None)
    real_popen = subprocess.Popen

    def guarded_popen(arguments, **options):
        # The real runner spends money: no test may ever start it.
        assert "agent.run_task" not in arguments
        return real_popen(arguments, **options)

    monkeypatch.setattr(subprocess, "Popen", guarded_popen)
    monkeypatch.setattr(run_eval, "stop_requested", False)
    (tmp_path / "child.py").write_text(FAKE_CHILD)
    # Ignored by default, so a missing handler fails a test instead of killing pytest.
    old_handlers = {}
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        old_handlers[number] = signal.signal(number, signal.SIG_IGN)
    yield
    for number, handler in old_handlers.items():
        signal.signal(number, handler)


@pytest.fixture
def fake(tmp_path):
    def make(mode):
        def command(task_id, run):
            return [sys.executable, str(tmp_path / "child.py"), str(tmp_path), run,
                    str(task_id), mode]
        return command
    return make


def result_of(tmp_path, task_id, run="r"):
    return json.loads((tmp_path / run / f"{task_id}.json").read_text())


def started(tmp_path, run="r"):
    return sorted(int(path.stem) for path in (tmp_path / run).glob("*.seen"))


def process_is_gone(pid):
    for attempt in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.02)
    return False


def test_max_cost_is_required():
    with pytest.raises(SystemExit):
        run_eval.main(["--run", "r"])


def test_heldout_ids_need_confirmation():
    with pytest.raises(SystemExit):
        run_eval.main(["--run", "r", "--max-cost", "1", "--tasks", "1"])


def test_mixed_dev_and_heldout_is_refused():
    with pytest.raises(SystemExit):
        run_eval.main(["--run", "r", "--max-cost", "1", "--tasks", "1", "78",
                       "--confirm-heldout"])


def test_rerun_needs_task_list():
    with pytest.raises(SystemExit):
        run_eval.main(["--run", "r", "--max-cost", "1", "--rerun"])


def test_reservation_blocks_extra_tasks(tmp_path, fake):
    reason = run_eval.run_all([78, 108, 163, 166], "r", 0.10, 4, command=fake("no_file"))
    assert started(tmp_path) == [78, 108]
    assert "money" in reason
    assert SpendLog(tmp_path / "spend.jsonl").total() <= 0.10 + 1e-9


def test_money_is_waited_for(tmp_path, fake):
    reason = run_eval.run_all([78, 108, 163], "r", 0.08, 4, command=fake("ok"))
    assert reason is None
    assert started(tmp_path) == [78, 108, 163]


def test_dev_budget_blocks_start(tmp_path, fake):
    SpendLog(tmp_path / "spend.jsonl").add("old", 1, 2.97, "ok")
    reason = run_eval.run_all([78], "r", 1.0, 4, command=fake("ok"))
    assert "money" in reason
    assert started(tmp_path) == []


def test_hanging_task_is_killed(tmp_path, fake, monkeypatch):
    monkeypatch.setattr(config, "TASK_HARD_SECONDS", 0.5)
    run_eval.run_all([78], "r", 1.0, 1, command=fake("hang"))
    result = result_of(tmp_path, 78)
    assert result["status"] == "killed"
    assert result["cost"] == pytest.approx(0.05)
    assert result["passed"] is None
    assert result["answer"] == ""
    assert SpendLog(tmp_path / "spend.jsonl").total("r", 78) == pytest.approx(0.05)
    assert process_is_gone(int((tmp_path / "r" / "78.pid").read_text()))


def test_child_ignoring_termination_is_killed(tmp_path, fake, monkeypatch):
    monkeypatch.setattr(config, "TASK_HARD_SECONDS", 0.5)
    run_eval.run_all([78], "r", 1.0, 1, command=fake("stubborn"))
    assert process_is_gone(int((tmp_path / "r" / "78.pid").read_text()))


def test_grandchild_is_killed_too(tmp_path, fake, monkeypatch):
    monkeypatch.setattr(config, "TASK_HARD_SECONDS", 0.5)
    run_eval.run_all([78], "r", 1.0, 1, command=fake("grandchild"))
    assert process_is_gone(int((tmp_path / "r" / "grandchild.pid").read_text()))


def test_crashed_task_does_not_stop_others(tmp_path, fake):
    reason = run_eval.run_all([78, 108], "r", 1.0, 1, command=fake("crash_78"))
    assert reason is None
    crashed = result_of(tmp_path, 78)
    assert crashed["status"] == "crashed"
    assert crashed["cost"] == pytest.approx(0.05)
    assert "3" in crashed["error"]
    assert result_of(tmp_path, 108)["status"] == "completed"
    assert SpendLog(tmp_path / "spend.jsonl").total("r", 78) == pytest.approx(0.05)


def test_second_attempt_is_charged_from_its_own_start(tmp_path, fake):
    run_eval.run_all([78], "r", 1.0, 1, command=fake("crash_78"))
    run_eval.run_all([78], "r", 1.0, 1, command=fake("crash_78"), rerun=True)
    assert SpendLog(tmp_path / "spend.jsonl").total("r", 78) == pytest.approx(0.10)
    assert result_of(tmp_path, 78)["cost"] == pytest.approx(0.05)


def test_exit_code_with_result_file_uses_the_file(tmp_path, fake):
    run_eval.run_all([78], "r", 1.0, 1, command=fake("exit_1_with_result"))
    assert result_of(tmp_path, 78)["status"] == "error"
    assert SpendLog(tmp_path / "spend.jsonl").total() == 0


def test_stale_result_is_renamed(tmp_path, fake):
    run_eval.run_all([78], "r", 1.0, 1, command=fake("ok"))
    run_eval.run_all([78], "r", 1.0, 1, command=fake("crash_78"), rerun=True)
    assert result_of(tmp_path, 78)["status"] == "crashed"
    old = json.loads((tmp_path / "r" / "78.1.json").read_text())
    assert old["status"] == "completed"


def test_resume_skips_completed_only(tmp_path, fake):
    run_eval.run_all([78], "r", 1.0, 1, command=fake("ok"))
    run_eval.run_all([108], "r", 1.0, 1, command=fake("crash_78"))
    run_dir = tmp_path / "r"
    (run_dir / "163.json").write_text('{"status": "compl')
    (run_dir / "166.json").write_text('{"status": "completed"}')
    result = json.loads((run_dir / "78.json").read_text())
    (run_dir / "205.json").write_text(json.dumps(result | {"status": "error"}))
    ids = [78, 108, 163, 166, 205]
    assert run_eval.tasks_to_run(ids, run_dir, "dev", False) == [163, 166, 205]
    assert run_eval.tasks_to_run(ids, run_dir, "dev", True) == ids
    saved = json.loads((run_dir / "tasks.json").read_text())
    assert saved == [78, 108]


def test_heldout_started_is_never_restarted(tmp_path, fake):
    run_eval.run_all([1], "r", 1.0, 1, command=fake("crash_78"), confirm_heldout=True)
    run_dir = tmp_path / "r"
    assert (run_dir / "1.marker").read_text() == "True"
    assert (run_dir / "1.seen").read_text() == "--confirm-heldout"
    (run_dir / "1.json").unlink()
    assert run_eval.tasks_to_run([1, 2], run_dir, "heldout", False) == [2]
    assert run_eval.tasks_to_run([1, 2], run_dir, "heldout", True) == [2]
    assert run_eval.tasks_to_run([1, 2], tmp_path / "other", "heldout", False) == [2]


def test_sites_down_stops_the_run(tmp_path, fake, monkeypatch):
    monkeypatch.setattr(Sites, "running_version", staticmethod(lambda: None))
    reason = run_eval.run_all([78], "r", 1.0, 1, command=fake("ok"))
    assert "sites" in reason
    assert started(tmp_path) == []


def test_sites_going_down_lets_active_tasks_finish(tmp_path, fake, monkeypatch):
    versions = [1, None]
    monkeypatch.setattr(Sites, "running_version", staticmethod(lambda: versions.pop(0)))
    reason = run_eval.run_all([78, 108], "r", 1.0, 2, command=fake("slow"))
    assert "sites" in reason
    assert started(tmp_path) == [78]
    assert result_of(tmp_path, 78)["status"] == "completed"


def test_ctrl_c_charges_and_resumes(tmp_path, fake, capsys):
    run_eval.install_stop_handlers()
    reason = run_eval.run_all([78, 108], "r", 1.0, 1, command=fake("interrupt"))
    assert "interrupted" in reason
    assert "python -m agent.run_eval --run r" in capsys.readouterr().out
    assert process_is_gone(int((tmp_path / "r" / "78.pid").read_text()))
    assert result_of(tmp_path, 78)["status"] == "killed"
    assert started(tmp_path) == [78]
    assert SpendLog(tmp_path / "spend.jsonl").total() == pytest.approx(0.05)
    run_eval.stop_requested = False
    assert run_eval.run_all([78, 108], "r", 1.0, 2, command=fake("ok")) is None
    assert result_of(tmp_path, 78)["status"] == "completed"


def test_interrupted_rerun_resumes_the_missing_tasks(tmp_path, fake):
    run_eval.run_all([78, 108], "r", 1.0, 1, command=fake("ok"))
    run_eval.install_stop_handlers()
    run_eval.run_all([78, 108], "r", 1.0, 1, command=fake("interrupt"), rerun=True)
    assert not (tmp_path / "r" / "108.json").exists()
    assert (tmp_path / "r" / "108.1.json").exists()
    run_eval.stop_requested = False
    assert run_eval.run_all([78, 108], "r", 1.0, 1, command=fake("ok")) is None
    assert SpendLog(tmp_path / "spend.jsonl").total("r", 108) == pytest.approx(0.02)
    assert result_of(tmp_path, 108)["status"] == "completed"


def test_closing_the_terminal_stops_the_children(tmp_path, fake, monkeypatch):
    monkeypatch.setattr(config, "TASK_HARD_SECONDS", 1)
    monkeypatch.setattr(run_eval, "default_command", fake("hangup"))
    with pytest.raises(SystemExit):
        run_eval.main(["--run", "r", "--max-cost", "1", "--tasks", "78"])
    assert result_of(tmp_path, 78)["error"] == "killed because the run was interrupted"
    assert process_is_gone(int((tmp_path / "r" / "78.pid").read_text()))


def test_closed_terminal_output_does_not_raise(monkeypatch):
    class ClosedTerminal:
        def write(self, text):
            raise OSError("closed")

    monkeypatch.setattr(sys, "stdout", ClosedTerminal())
    run_eval.say("hello")


def test_second_launch_is_refused_whatever_its_name(tmp_path, fake):
    lock = run_eval.take_lock()
    reason = run_eval.run_all([78], "other", 1.0, 1, command=fake("ok"))
    assert "wait" in reason
    assert str(os.getpid()) in reason
    assert not (tmp_path / "other").exists()
    lock.close()


def test_living_child_keeps_the_lock(tmp_path, fake):
    lock = run_eval.take_lock()
    (tmp_path / "r").mkdir()
    log = SpendLog(tmp_path / "spend.jsonl")
    task = run_eval.start_task(78, "r", log, fake("hang"), False, lock)
    # Closing our copy is what happens when the launcher is killed with kill -9.
    lock.close()
    assert run_eval.take_lock() is None
    run_eval.kill_group(task.process)
    run_eval.take_lock().close()


def test_leftover_lock_file_is_ignored(tmp_path, fake):
    (tmp_path / "lock").write_text("999999")
    assert run_eval.run_all([78], "r", 1.0, 1, command=fake("ok")) is None


def test_recording_error_does_not_spare_other_children(tmp_path, fake, monkeypatch):
    real_write = run_eval.write_json

    def failing_write(path, data):
        if path.name == "78.json":
            raise OSError("disk full")
        real_write(path, data)

    monkeypatch.setattr(run_eval, "write_json", failing_write)
    with pytest.raises(OSError):
        run_eval.run_all([78, 108], "r", 1.0, 2, command=fake("one_crashes_one_hangs"))
    assert process_is_gone(int((tmp_path / "r" / "108.pid").read_text()))
    assert result_of(tmp_path, 108)["status"] == "killed"


def test_non_numeric_cost_is_an_unreadable_result(tmp_path, fake):
    assert run_eval.run_all([78], "r", 1.0, 1, command=fake("bad_cost")) is None
    assert result_of(tmp_path, 78)["status"] == "crashed"
    assert SpendLog(tmp_path / "spend.jsonl").total("r", 78) == pytest.approx(0.05)


def test_overspending_child_is_killed(tmp_path, fake, monkeypatch):
    monkeypatch.setattr(config, "TASK_HARD_SECONDS", 1)
    run_eval.run_all([78], "r", 1.0, 1, command=fake("overspend"))
    result = result_of(tmp_path, 78)
    assert result["status"] == "killed"
    assert "cost limit" in result["error"]
    assert result["cost"] == pytest.approx(0.07)
    assert process_is_gone(int((tmp_path / "r" / "78.pid").read_text()))


def test_missing_key_starts_nothing(tmp_path, fake, monkeypatch):
    def no_key():
        raise RuntimeError("OPENROUTER_API_KEY is missing")

    monkeypatch.setattr(run_eval, "make_client", no_key)
    monkeypatch.setattr(run_eval, "default_command", fake("ok"))
    with pytest.raises(SystemExit) as stopped:
        run_eval.main(["--run", "r", "--max-cost", "1", "--tasks", "78"])
    assert "OPENROUTER_API_KEY is missing" in str(stopped.value)
    assert started(tmp_path) == []
    assert not (tmp_path / "spend.jsonl").exists()


def test_final_line(tmp_path, fake, capsys):
    run_eval.run_all([78, 108], "r", 1.0, 2, command=fake("ok"))
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 3
    assert lines[-1] == "this launch: 2/2 passed, spent $0.0200"


def test_heldout_final_line_has_no_score(fake, capsys):
    run_eval.run_all([1, 2], "r", 1.0, 2, command=fake("ok"), confirm_heldout=True)
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last.startswith("this launch: Completed: 2/2, not graded here")
    assert "passed" not in last
