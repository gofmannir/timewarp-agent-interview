#!/usr/bin/env python
"""End-to-end smoke test for the workspace (needs `make up`).

  1. each site answers and serves real content (shop search exercises Lucene/Java)
  2. offline scoring is sane: every deterministic task's own reference answer passes,
     an empty answer and a junk answer fail
  3. one real BrowserGym episode per site resets headless, accepts an answer, and
     returns reward 1.0 (the full harness path a candidate's agent would use)

Exit code 0 only if everything passes.
"""
from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import os  # noqa: E402

import tw_clean  # noqa: E402
import twctl  # noqa: E402

FAILS: list[str] = []


def check(label: str, ok: bool, detail: str = ""):
    print(f"  [{'ok' if ok else 'FAIL'}] {label}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILS.append(label)


def get(url: str) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, ""


def gold_of(task: dict) -> str | None:
    return task["eval"]["reference_answers"].get("fuzzy_match")


def main():
    os.environ.pop("TW_INTERVIEWER", None)
    twctl.apply_tw_env()
    U = twctl.URLS

    down = [n for n in U if twctl.http_code(U[n]) != 200]
    if down:
        print(f"The sites are not running ({', '.join(down)} unreachable).\n"
              "Start them first:  make up VERSION=1   (then wait for 'all up'), then re-run make verify.")
        sys.exit(2)

    print("1. sites")
    for name in U:
        code, _ = get(U[name])
        check(f"{name} up", code == 200, f"http {code}")
    code, body = get(f"{U['wiki']}/wiki/Physics")
    check("wiki article renders", code == 200 and "physics" in body.lower())
    code, body = get(f"{U['news']}/search?q=Morocco")
    check("news search returns results", code == 200 and "morocco" in body.lower())
    get(U["shop"])  # the shop needs the session page visited before searching
    code, body = get(U["shop"].rsplit("/", 1)[0] + "/search_results/abc/bed/1")
    n = len(re.findall(r"item_page", body))
    check("shop search (lucene/java) returns items", code == 200 and n > 0, f"http {code}, {n} items")

    print("2. offline scoring over all tasks")
    tasks = twctl.load_tasks()
    bad = []
    checked = 0
    for t in tasks:
        if "llm_judge" in t["eval"]["eval_types"]:
            continue
        g = gold_of(t)
        if g is None:
            bad.append((t["task_id"], "no reference answer"))
            continue
        checked += 1
        if twctl.score_answer(t, g)["score"] != 1.0:
            bad.append((t["task_id"], "own reference rejected"))
        if twctl.score_answer(t, "")["score"] != 0.0:
            bad.append((t["task_id"], "empty answer accepted"))
        if twctl.score_answer(t, "zzzz qqqq xxxx")["score"] != 0.0:
            bad.append((t["task_id"], "junk answer accepted"))
    check(f"{checked} deterministic tasks: reference passes, empty/junk fail", not bad, str(bad[:8]))

    print("3. BrowserGym episodes (one per site)")
    from tw_clean import make_env

    # Candidate view: a correct answer on a held-out task must yield reward 0 (hidden), not 1.
    env = make_env(1, headless=True)
    try:
        env.reset()
        _, hidden_reward, *_ = env.step(f"send_msg_to_user({json.dumps(gold_of(next(t for t in tasks if t['task_id'] == 1)))})")
        check("held-out reward is hidden from candidate harnesses", hidden_reward == 0.0, f"reward={hidden_reward}")
    finally:
        env.close()
    os.environ["TW_INTERVIEWER"] = "1"  # maintainer view for the checks below: real rewards

    picks = {}
    for t in tasks:
        if len(t["sites"]) == 1 and t["eval"]["eval_types"] == ["string_match"] and t["sites"][0] not in picks:
            if gold_of(t) and len(gold_of(t)) < 40:
                picks[t["sites"][0]] = t
    for site, t in picks.items():
        env = make_env(t["task_id"], headless=True)
        try:
            obs, _ = env.reset()
            ok_goal = t["intent"].split()[0] in obs["goal"]
            from browsergym.utils.obs import flatten_axtree_to_str
            tree = flatten_axtree_to_str(obs["axtree_object"])
            direct = any(k in tree for k in ("searchbox", "textbox", "combobox"))
            hidden = "'Search'" in tree or "'search'" in tree  # e.g. news v5: icon button reveals the box
            check(f"{site} start page has a search entry point "
                  f"({'input visible' if direct else 'behind a Search button' if hidden else 'NONE'})",
                  direct or hidden)
            _, reward, *_ = env.step(f"send_msg_to_user({json.dumps(gold_of(t))})")
            check(f"{site} task {t['task_id']}: goal loaded, reference answer -> reward 1.0",
                  ok_goal and reward == 1.0, f"goal_ok={ok_goal} reward={reward}")
        finally:
            env.close()

    print()
    if FAILS:
        print(f"FAILED: {len(FAILS)} check(s): {FAILS}")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
