#!/usr/bin/env python
"""twctl - thin wrapper around the TimeWarp benchmark for the interview exercise.

Run through the Makefile (``make help``); it uses the project venv. Subcommands:

  up / down / status / env     manage the three local sites (Wiki, News, Shop)
  tasks / task                 explore the dataset (gold answers are NOT shown)
  score                        grade a free-text answer with the benchmark's verifiers
  episode                      run one real BrowserGym episode (reset -> actions -> reward)
  doctor                       check that the machine is set up

Nothing in here is "the solution": it only removes the boring plumbing so the
interview can focus on designing agent tools.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "timewarp"
RUN = ROOT / ".run"
LOGS = RUN / "logs"
DATA_FILE = REPO / "src/browsergym/timewarp/data/test.raw.json"
JDK_HOME = next((p for p in (ROOT / ".tools/jdk21/Contents/Home", ROOT / ".tools/jdk21")
                 if (p / "bin/java").exists()), ROOT / ".tools/jdk21")

# Pinned ports: macOS AirPlay Receiver squats on 5000/7000, and the upstream
# launchers scan upward from 5000, so "whatever is free" is not reproducible.
PORTS = {
    "wiki": int(os.environ.get("TW_WIKI_PORT", 8101)),
    "news": int(os.environ.get("TW_NEWS_PORT", 8102)),
    "shop": int(os.environ.get("TW_SHOP_PORT", 8103)),
}
URLS = {
    "wiki": f"http://localhost:{PORTS['wiki']}",
    "news": f"http://localhost:{PORTS['news']}",
    # The shop keeps per-session state in the URL path; the benchmark expects /abc.
    "shop": f"http://localhost:{PORTS['shop']}/abc",
}
# Dataset placeholder (__WIKI__, __NEWS__, __WEBSHOP__) -> environment variable
TW_ENV = {"TW_WIKI": URLS["wiki"], "TW_NEWS": URLS["news"], "TW_WEBSHOP": URLS["shop"]}
PLACEHOLDERS = {"__WIKI__": URLS["wiki"], "__NEWS__": URLS["news"], "__WEBSHOP__": URLS["shop"]}

# Names are the theme directories the apps actually load (their num_to_theme maps).
# The labels in upstream's start_*.sh scripts are stale, so don't trust those.
THEMES = {
    "wiki": {1: "2001", 2: "2002", 3: "2003-4", 4: "2005-2022", 5: "2023-2025", 6: "minimal"},
    "news": {1: "2000s", 2: "2004s", 3: "2008s", 4: "2016s", 5: "2024s", 6: "base-minimal"},
    "shop": {1: "webshop2000", 2: "webshop2005", 3: "webshop2010", 4: "webshop2015",
             5: "webshop2025", 6: "classic"},
}
ANSWER_TYPE = {"string_match": "text", "number_match": "number", "list_match": "list",
               "exact_match": "text", "llm_judge": "judge"}


# --------------------------------------------------------------------------- helpers
def die(msg: str, code: int = 1):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)


OVERRIDES_FILE = ROOT / "interviewer" / "label_overrides.json"


def load_tasks() -> list[dict]:
    tasks = json.loads(DATA_FILE.read_text())
    if OVERRIDES_FILE.exists():  # interviewer-side label fixes; the file is not part of the candidate handoff
        patches = json.loads(OVERRIDES_FILE.read_text())
        for task in tasks:
            patch = patches.get(str(task["task_id"]))
            if patch:
                must = task["eval"]["reference_answers"]["must_include"]
                must[0] += "".join(f" |OR| {alt}" for alt in patch["accept_also"])
    return tasks


INTERVIEWER = os.environ.get("TW_INTERVIEWER") == "1"


from tw_clean import DEV_WARMUP, WITHDRAWN, split_of as _split_of  # noqa: E402  (shared definition)


def split_of(task: dict) -> str:
    return _split_of(task["task_id"])


def is_heldout(task: dict) -> bool:
    return split_of(task) == "heldout" and not INTERVIEWER


def get_task(task_id: int) -> dict:
    if task_id in WITHDRAWN and not INTERVIEWER:
        die(f"task {task_id} is not part of this exercise (use `make tasks` to list the available ones)")
    for t in load_tasks():
        if t["task_id"] == task_id:
            return t
    die(f"no task with id {task_id} (valid ids: 1-231)")


def answer_type(task: dict) -> str:
    kinds = []
    for e in task["eval"]["eval_types"]:
        k = ANSWER_TYPE.get(e, e)
        if k not in kinds:
            kinds.append(k)
    return "+".join(kinds)


def resolve(url: str) -> str:
    for k, v in PLACEHOLDERS.items():
        url = url.replace(k, v)
    return url


def http_code(url: str, timeout: float = 3.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:
        return None


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def read_state() -> dict:
    f = RUN / "state.json"
    return json.loads(f.read_text()) if f.exists() else {}


def service_env() -> dict:
    env = os.environ.copy()
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env['PATH']}"
    if JDK_HOME.exists():
        env["JAVA_HOME"] = str(JDK_HOME)  # pyserini/pyjnius (webshop search) needs Java 21
    env.update(TW_ENV)
    # pyserini (the shop's search) builds an OpenAI client at import time and newer `openai`
    # versions raise without a key. The shop never calls OpenAI, so a placeholder is enough.
    env.setdefault("OPENAI_API_KEY", "not-used-by-the-shop")
    return env


def apply_tw_env():
    os.environ.update(TW_ENV)
    if JDK_HOME.exists():
        os.environ.setdefault("JAVA_HOME", str(JDK_HOME))


# --------------------------------------------------------------------------- services
def service_cmd(name: str, version: int) -> tuple[list[str], Path]:
    py = sys.executable
    port = PORTS[name]
    if name == "wiki":
        return [py, "wiki_app.py", f"-{version}", f"--port={port}"], REPO / "env/wiki"
    if name == "news":
        return [py, "news_app.py", f"-{version}", f"--port={port}"], REPO / "env/news"
    return [py, "-m", "web_agent_site.app", str(version), f"--port={port}"], REPO / "env/webshop"


def health_url(name: str) -> str:
    return URLS[name]


def cmd_up(args):
    version = args.version
    if version not in range(1, 7):
        die("VERSION must be 1..6")
    state = read_state()
    if state.get("pids") and any(pid_alive(p) for p in state["pids"].values()):
        if state.get("version") == version and all(
            http_code(health_url(n)) == 200 for n in PORTS
        ):
            print(f"already running with UI version {version}")
            return cmd_status(args)
        print("services running with a different version / unhealthy: restarting")
        cmd_down(args, quiet=True)
    for name, port in PORTS.items():
        if http_code(f"http://localhost:{port}/") is not None:
            die(f"port {port} ({name}) is already in use by something else. "
                f"Free it or override with TW_{name.upper()}_PORT=<port>.")
    LOGS.mkdir(parents=True, exist_ok=True)
    pids = {}
    for name in PORTS:
        cmd, cwd = service_cmd(name, version)
        log = open(LOGS / f"{name}.log", "w")
        p = subprocess.Popen(cmd, cwd=cwd, env=service_env(), stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
        pids[name] = p.pid
        print(f"started {name:<4} pid={p.pid} port={PORTS[name]} theme={THEMES[name][version]!r}")
    (RUN / "state.json").write_text(json.dumps({"version": version, "pids": pids}))
    deadline = time.time() + args.timeout
    pending = set(PORTS)
    while pending and time.time() < deadline:
        for name in sorted(pending):
            if not pid_alive(pids[name]):
                die(f"{name} exited during startup; see {LOGS / (name + '.log')}")
            if http_code(health_url(name), timeout=5) == 200:
                pending.discard(name)
                print(f"  ready: {name} {URLS[name]}")
        if pending:
            time.sleep(1)
    if pending:
        die(f"timed out waiting for {sorted(pending)}; see {LOGS}/")
    print(f"\nall up (UI version {version}). In a shell:  eval \"$(make -s env)\"")


def cmd_down(args, quiet: bool = False):
    state = read_state()
    for name, pid in state.get("pids", {}).items():
        if pid_alive(pid):
            try:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
            except OSError:
                pass
            for _ in range(30):
                if not pid_alive(pid):
                    break
                time.sleep(0.2)
            else:
                try:
                    os.killpg(os.getpgid(pid), signal.SIGKILL)
                except OSError:
                    pass
            if not quiet:
                print(f"stopped {name} (pid {pid})")
    (RUN / "state.json").unlink(missing_ok=True)
    if not quiet and not state.get("pids"):
        print("nothing running")


def cmd_status(args):
    state = read_state()
    version = state.get("version")
    print(f"UI version: {version if version else '-'}")
    ok = True
    for name in PORTS:
        pid = state.get("pids", {}).get(name)
        alive = bool(pid and pid_alive(pid))
        code = http_code(health_url(name)) if alive else None
        ok &= code == 200
        theme = THEMES[name].get(version, "-") if version else "-"
        print(f"  {name:<5} {URLS[name]:<28} pid={pid or '-':<6} "
              f"http={code if code else 'DOWN':<5} theme={theme}")
    sys.exit(0 if ok else 1)


def cmd_env(args):
    for k, v in TW_ENV.items():
        print(f"export {k}={v}")
    if JDK_HOME.exists():
        print(f"export JAVA_HOME={JDK_HOME}")


# --------------------------------------------------------------------------- dataset
def cmd_tasks(args):
    rows = []
    pool = [t for t in load_tasks() if INTERVIEWER or t["task_id"] not in WITHDRAWN]
    for t in pool:
        if args.site and args.site not in t["sites"]:
            continue
        if args.type and args.type not in answer_type(t):
            continue
        if args.grep and args.grep.lower() not in t["intent"].lower():
            continue
        if args.split and split_of(t) != args.split:
            continue
        rows.append(t)
    if args.json:
        print(json.dumps([{"task_id": t["task_id"], "sites": t["sites"], "answer_type": answer_type(t),
                           "intent": t["intent"]} for t in rows], indent=1))
        return
    for t in rows[: args.limit]:
        intent = " ".join(t["intent"].split())
        if len(intent) > args.width:
            intent = intent[: args.width - 1] + "…"
        print(f"{t['task_id']:>3}  {split_of(t):<7} {','.join(t['sites']):<18} {answer_type(t):<11} {intent}")
    print(f"-- {min(len(rows), args.limit)} of {len(rows)} matching ({len(pool)} tasks in the exercise)")


def cmd_task(args):
    t = get_task(args.id)
    if args.json:
        out = {k: t[k] for k in ("task_id", "intent", "sites", "start_url") if k in t}
        out["start_url"] = [resolve(u) for u in t["start_url"].split(" |AND| ")]
        out["answer_type"] = answer_type(t)
        print(json.dumps(out, indent=1))
        return
    print(f"task {t['task_id']}   sites={t['sites']}   answer_type={answer_type(t)}")
    print("start_url:", *[resolve(u) for u in t["start_url"].split(" |AND| ")])
    print("\n" + textwrap.fill(t["intent"], 100))


# --------------------------------------------------------------------------- scoring
def score_answer(task: dict, answer: str) -> dict:
    """Run the benchmark's real verifiers on a free-text answer. No browser needed."""
    apply_tw_env()
    sys.path.insert(0, str(REPO / "src"))
    from browsergym.timewarp.evaluators import evaluator_router

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(task, f)
        cfg = f.name
    try:
        comb = evaluator_router(cfg)
        traj = [{}, {"action_type": "stop", "answer": answer}]
        checks = []
        for ev, et in zip(comb.evaluators, task["eval"]["eval_types"]):
            try:
                s = float(ev(traj, cfg, None, None))
                checks.append({"verifier": et, "score": s})
            except Exception as e:  # noqa: BLE001 - surface judge/config errors verbatim
                checks.append({"verifier": et, "score": None, "error": f"{type(e).__name__}: {e}"})
        errors = [c for c in checks if c["score"] is None]
        total = None if errors else float(all(c["score"] == 1.0 for c in checks))
        return {"task_id": task["task_id"], "score": total, "checks": checks}
    finally:
        os.unlink(cfg)


def cmd_score(args):
    t = get_task(args.id)
    if is_heldout(t):
        die(f"task {args.id} is a held-out task: scoring is done by the interviewer. "
            "Your dev tasks are listed by `make tasks SPLIT=dev`.", 4)
    if args.answer_file:
        answer = Path(args.answer_file).read_text() if args.answer_file != "-" else sys.stdin.read()
    elif args.answer is not None:
        answer = args.answer
    else:
        die("give --answer TEXT or --answer-file PATH|-")
    res = score_answer(t, answer)
    if args.json:
        print(json.dumps(res))
    else:
        verdict = "ERROR" if res["score"] is None else ("PASS" if res["score"] == 1.0 else "FAIL")
        print(f"task {args.id}: {verdict}")
        for c in res["checks"]:
            detail = c.get("error") or ("ok" if c["score"] == 1.0 else "answer rejected by this verifier")
            print(f"  - {c['verifier']}: {detail}")
        if verdict == "ERROR":
            print("  (llm_judge tasks need OPENAI_API_KEY or TW_JUDGE=gemma; see timewarp/README.md)")
    sys.exit(0 if res["score"] == 1.0 else 2 if res["score"] == 0.0 else 3)


# --------------------------------------------------------------------------- episode
def cmd_episode(args):
    """One real BrowserGym episode: the same path a benchmark run takes."""
    apply_tw_env()
    for n in PORTS:
        if http_code(health_url(n)) != 200:
            die("sites are not up. Run `make up` first.")
    from tw_clean import make_env

    env = make_env(args.id, headless=not args.headed)  # held-out rewards are hidden by the wrapper
    try:
        obs, _ = env.reset()
        print("GOAL :", " ".join(obs["goal"].split()))
        print("PAGES:", list(obs["open_pages_urls"]))

        def show(o):
            if args.axtree:
                from browsergym.utils.obs import flatten_axtree_to_str
                print(flatten_axtree_to_str(o["axtree_object"])[: args.axtree_chars])

        show(obs)
        reward = 0.0
        for act in args.action or []:
            obs, reward, term, trunc, info = env.step(act)
            err = obs.get("last_action_error")
            print(f"ACT  : {act}   url={obs['open_pages_urls'][obs['active_page_index'][0]]}"
                  + (f"   ERROR={err}" if err else ""))
            show(obs)
            if term or trunc:
                break
        if args.answer is not None:
            obs, reward, term, trunc, info = env.step(f"send_msg_to_user({json.dumps(args.answer)})")
            print(f"ANSWER: {args.answer!r}")
        print(f"REWARD: {reward}" if not is_heldout(get_task(args.id))
              else "REWARD: (hidden: held-out task, scored by the interviewer)")
    finally:
        env.close()


# --------------------------------------------------------------------------- doctor
def cmd_doctor(args):
    ok = True

    def check(label, cond, hint=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'ok' if cond else 'FAIL'}] {label}" + ("" if cond else f"   -> {hint}"))

    check("venv python", ".venv" in sys.executable, "run `make setup`")
    check("dataset json (231 upstream tasks)", DATA_FILE.exists() and len(load_tasks()) == 231)
    check("wiki index pickle", (REPO / "env/wiki/wiki_index.pkl").stat().st_size > 4e8
          if (REPO / "env/wiki/wiki_index.pkl").exists() else False, "make setup")
    check("news index pickle", (REPO / "env/news/news_index.pkl").exists(), "make setup")
    check("webshop product data", (REPO / "env/webshop/data/items_shuffle_1000.json").exists(), "make setup")
    check("webshop lucene index", (REPO / "env/webshop/search_engine/indexes_1k").exists()
          or (REPO / "env/webshop/search_engine/indexes").exists(), "make setup")
    check("java 21 for webshop search", (JDK_HOME / "bin/java").exists(), "make setup")
    try:
        import browsergym.timewarp  # noqa: F401
        check("browsergym.timewarp importable", True)
    except Exception as e:  # noqa: BLE001
        check("browsergym.timewarp importable", False, str(e))
    sys.exit(0 if ok else 1)


# --------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(prog="twctl", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("up", help="start Wiki/News/Shop")
    s.add_argument("--version", type=int, default=1, help="UI theme 1-6 (default 1)")
    s.add_argument("--timeout", type=int, default=240)
    s.set_defaults(fn=cmd_up)
    sub.add_parser("down", help="stop the sites").set_defaults(fn=cmd_down)
    sub.add_parser("status", help="show site health").set_defaults(fn=cmd_status)
    sub.add_parser("env", help="print TW_* exports").set_defaults(fn=cmd_env)
    sub.add_parser("doctor", help="check prerequisites").set_defaults(fn=cmd_doctor)

    s = sub.add_parser("tasks", help="list tasks")
    s.add_argument("--site", choices=["wiki", "news", "webshop"])
    s.add_argument("--type", choices=["text", "number", "list", "judge"])
    s.add_argument("--grep")
    s.add_argument("--split", choices=["dev", "heldout"], help="dev = tasks you may run and score; heldout = the rest")
    s.add_argument("--limit", type=int, default=40)
    s.add_argument("--width", type=int, default=110)
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_tasks)

    s = sub.add_parser("task", help="show one task")
    s.add_argument("id", type=int)
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_task)

    s = sub.add_parser("score", help="grade an answer")
    s.add_argument("id", type=int)
    s.add_argument("--answer")
    s.add_argument("--answer-file", help="file path, or - for stdin")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_score)

    s = sub.add_parser("episode", help="run one BrowserGym episode")
    s.add_argument("id", type=int)
    s.add_argument("--answer")
    s.add_argument("--action", action="append", help="BrowserGym action string, repeatable")
    s.add_argument("--headed", action="store_true")
    s.add_argument("--axtree", action="store_true", help="print the accessibility tree each step")
    s.add_argument("--axtree-chars", type=int, default=3000)
    s.set_defaults(fn=cmd_episode)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
