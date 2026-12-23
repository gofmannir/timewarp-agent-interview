import argparse

import twkit
from agent import run_eval

TOTAL_FIELDS = ["tool_calls", "seconds", "input_tokens", "output_tokens", "cached_tokens", "cost"]
TEXT_WIDTH = 80


def missing_result(task_id):
    result = {field: 0 for field in TOTAL_FIELDS}
    result.update(task_id=task_id, split="dev", status="no result", passed=None,
                  answer="", limit_reached=None, error=None)
    return result


def load_results(run):
    run_dir = run_eval.RUNS_DIR / run
    dataset = twkit.load()
    results = []
    for task_id in run_eval.read_requested(run_dir):
        result = run_eval.read_result(run_dir / f"{task_id}.json")
        if result is None:
            result = missing_result(task_id)
        if task_id in dataset.dev:
            result["split"] = "dev"
            result["question"] = dataset[task_id].intent
        else:
            result["split"] = "heldout"
        results.append(result)
    return results


def summarize(results):
    finished = [result for result in results if result["status"] != "no result"]
    passed = len([result for result in results if result["passed"] is True])
    ungraded = [result for result in finished
                if result["status"] == "completed" and result["passed"] is None]
    totals = {}
    averages = {}
    for field in TOTAL_FIELDS:
        totals[field] = sum(result[field] for result in finished)
        averages[field] = totals[field] / max(1, len(finished))
    most_expensive = None
    if finished:
        most_expensive = max(finished, key=lambda result: result["cost"])["task_id"]
    return {
        "requested": len(results),
        "passed": passed,
        "accuracy": passed / max(1, len(results)),
        "ungraded": len(ungraded),
        "no_result": len(results) - len(finished),
        "totals": totals,
        "averages": averages,
        "most_expensive": most_expensive,
        "heldout": any(result["split"] != "dev" for result in results),
    }


def table_cell(value):
    # split() also removes newlines, which would break the table row.
    text = " ".join(str(value or "").split())
    if len(text) > TEXT_WIDTH:
        text = text[:TEXT_WIDTH] + "..."
    return text.replace("|", "\\|")


def failed_rows(results):
    rows = []
    for result in results:
        ungraded = result["status"] == "completed" and result["passed"] is None
        if result["passed"] is True or ungraded:
            continue
        cells = [result["task_id"], result["status"], result.get("question"),
                 result["answer"], result["limit_reached"], result["error"]]
        rows.append("| " + " | ".join(table_cell(cell) for cell in cells) + " |")
    return rows


def to_markdown(summary, results):
    lines = [
        "# Run report",
        "",
        f"- Passed: {summary['passed']}/{summary['requested']} ({summary['accuracy']:.0%})",
        f"- Could not be graded: {summary['ungraded']}",
        f"- Without a result: {summary['no_result']}",
        "",
        "| measure | total | average |",
        "|---|---|---|",
    ]
    for field in TOTAL_FIELDS:
        digits = 4 if field == "cost" else 1
        total = summary["totals"][field]
        average = summary["averages"][field]
        lines.append(f"| {field} | {total:.{digits}f} | {average:.{digits}f} |")
    # Anything about single held-out tasks could leak what they ask.
    if summary["heldout"]:
        return "\n".join(lines) + "\n"
    lines += ["", f"Most expensive task: {summary['most_expensive']}"]
    rows = failed_rows(results)
    if rows:
        lines += ["", "## Failed tasks", "",
                  "| task | status | question | answer | limit | error |",
                  "|---|---|---|---|---|---|"]
        lines += rows
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m agent.report")
    parser.add_argument("--run", required=True)
    arguments = parser.parse_args(argv)
    results = load_results(arguments.run)
    if not results:
        parser.error(f"no tasks found for run '{arguments.run}'")
    text = to_markdown(summarize(results), results)
    (run_eval.RUNS_DIR / arguments.run / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
