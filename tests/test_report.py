import json

import pytest

from agent import report, run_eval
from agent.llm import SpendLog


def make_result(task_id, **changes):
    result = {"task_id": task_id, "split": "dev", "status": "completed", "passed": True,
              "answer": "42", "question": "How many?", "limit_reached": None, "error": None,
              "tool_calls": 2, "seconds": 10.0, "input_tokens": 100, "output_tokens": 10,
              "cached_tokens": 50, "cost": 0.01}
    return result | changes


def test_summary_counts_ungradable_apart():
    results = [
        make_result(78),
        make_result(108, passed=False, cost=0.03),
        make_result(163, passed=None),
        make_result(166, status="killed", passed=None, cost=0.05),
        report.missing_result(205),
    ]
    summary = report.summarize(results)
    assert summary["requested"] == 5
    assert summary["passed"] == 1
    assert summary["accuracy"] == pytest.approx(0.2)
    assert summary["ungraded"] == 1
    assert summary["statuses"] == {"completed": 3, "error": 0, "killed": 1,
                                   "crashed": 0, "no result": 1}
    text = report.to_markdown(summary, results)
    assert "completed 3, error 0, killed 1, crashed 0, no result 1" in text
    assert summary["totals"]["cost"] == pytest.approx(0.10)
    assert summary["averages"]["cost"] == pytest.approx(0.025)
    assert summary["most_expensive"] == 166


def test_failed_table_is_readable():
    results = [make_result(78), make_result(108, passed=False, question="a|b\nc" + "x" * 500,
                                            answer="y" * 500)]
    text = report.to_markdown(report.summarize(results), results)
    row = [line for line in text.splitlines() if line.startswith("| 108 ")][0]
    assert "a\\|b c" in row
    assert len(row) < 300
    assert "| 78 |" not in text


def test_empty_results_do_not_crash():
    text = report.to_markdown(report.summarize([]), [])
    assert "0/0" in text


def test_heldout_report_has_only_totals():
    results = [make_result(1, split="heldout", passed=False, question="SECRET QUESTION",
                           answer="SECRET ANSWER", error="SECRET ERROR")]
    text = report.to_markdown(report.summarize(results), results)
    assert "SECRET" not in text
    assert "Completed: 1/1, not graded here" in text
    assert "%" not in text
    assert "Passed" not in text


def test_report_command_reads_the_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_eval, "RUNS_DIR", tmp_path)
    run_dir = tmp_path / "r"
    run_dir.mkdir()
    (run_dir / "tasks.json").write_text("[78, 108, 163]")
    (run_dir / "78.json").write_text(json.dumps(make_result(78)))
    (run_dir / "78.1.json").write_text(json.dumps(make_result(78, passed=False)))
    (run_dir / "108.json").write_text('{"status": ')
    log = SpendLog(tmp_path / "spend.jsonl")
    log.add("r", 78, 0.04, "ok")
    log.add("r", 78, 0.03, "ok")
    log.add("other", 78, 0.50, "ok")
    report.main(["--run", "r"])
    text = (run_dir / "report.md").read_text()
    assert text in capsys.readouterr().out
    assert "1/3" in text
    assert "| 108 |" in text
    assert "| 163 |" in text
    assert "Spent in total, all attempts: $0.0700" in text
    assert "latest attempt" in text
