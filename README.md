# TimeWarp workspace

A local copy of **TimeWarp** ([paper](https://arxiv.org/abs/2603.04949), [repo](https://github.com/sparklabutah/timewarp)):
226 web-agent tasks over three self-hosted sites, each rendered in **six UI "eras"** (2000s to 2025).

| Site | What it is | Tasks that use it |
|---|---|---|
| **Wiki** | Simple-English Wikipedia reader | 70 only-wiki, 40 shared |
| **News** | Wikinews-style archive | 45 only-news, 39 shared |
| **Shop** | WebShop product catalogue (1,000 items) | 64 only-shop, 28 shared |

A task is a natural-language question. The agent finishes by sending a **free-text answer**, which is graded by
deterministic verifiers (string / number / list matching). Some tasks span two or three sites, and some
involve placing an order and reporting a confirmation code.

Everything runs on your machine. No API key is needed for the sites, the tasks or scoring; only your agent calls an LLM.

## Quick start

```bash
make setup            # one time, ~10 min: Python venv, Java for the shop search, ~600 MB of data (needs `uv`, `git`, `curl`)
make up VERSION=1     # start Wiki :8101, News :8102, Shop :8103  (VERSION = UI era 1..6)
make status
make verify           # end-to-end smoke test (sites, scoring, real BrowserGym episodes)
```

Then explore:

```bash
make tasks                                  # list all tasks
make tasks SITE=webshop TYPE=number         # filter: SITE=wiki|news|webshop  TYPE=text|number|list  GREP=word
make tasks SPLIT=dev                        # the 29 dev tasks you can freely run and score
make task ID=206                            # one task: question, sites, start URL(s)
make episode ID=206 ANSWER='some answer'    # run a real BrowserGym episode and print the reward
make score ID=206 ANSWER='some answer'      # grade text only: no browser, instant
```

Open the sites in your own browser to look around: <http://localhost:8101> (wiki), <http://localhost:8102> (news),
<http://localhost:8103/abc> (shop). Switching eras: `make up VERSION=3` (restarts everything).

`make help` lists every target. Logs: `make logs` (or `.run/logs/`).

## What you are given

| Path | Purpose |
|---|---|
| `Makefile`, `tools/twctl.py` | Wrappers: start/stop sites, browse tasks, score answers, run an episode |
| `twkit/`, `examples/` | Python API for tasks and sites, and a minimal example script |
| `tools/tw_clean.py` | `make_env(task_id, ...)`: the harness entry point (see below) |
| `tools/verify.py` | Smoke test used by `make verify` / `make verify-all` (all six eras) |
| `timewarp/` | The upstream benchmark, unmodified (sites in `env/`, tasks and verifiers in `src/`) |
| `.venv/` | Python 3.11 environment with BrowserGym, Playwright (Chromium), Flask, etc. |

Use the venv: `.venv/bin/python`, or `source .venv/bin/activate`.

## Python API: `twkit`

A small package for the tasks and sites, so scripts don't need to shell out to `make`:

```python
import twkit

ds = twkit.load()                          # all 226 tasks
task = ds[163]                             # one task by id
print(task.intent, task.sites, task.start_urls, task.answer_type, task.split)

ds.dev, ds.heldout                         # slices (29 dev / 197 held-out)
ds.filter(site="news", answer_type="number")
ds.dev.filter(text="Mattel")               # also: single_site=True, ids=[...]

with twkit.Sites(version=3) as sites:      # start Wiki/News/Shop in UI era 3, stop on exit
    for task in ds.dev:                    # iterate a slice
        ...
    sites.switch(5)                        # move to another era (restarts the sites)
    env = task.env(headless=True)          # BrowserGym environment for this task
    print(task.score("my answer"))         # grade text; dev tasks only
```

`ds.dev.iter_version(4)` starts the sites at era 4 and then yields the tasks. A complete minimal script is in
`examples/explore.py` (starts the sites, walks the dev tasks, fetches each start page with `httpx`, prints the HTML):

```bash
.venv/bin/python examples/explore.py 3
```

## Your task

Build a web agent that answers these tasks reliably, from three parts:

1. **Browser tools.** Design and implement the tools your agent calls: how it reads a page, follows links,
   searches, checks that a page exists, fills forms and places orders.
2. **An agent that uses them.** Pick any framework and model you like. Put your OpenRouter key in `.env` as
   `OPENROUTER_API_KEY=...`.
3. **A robust evaluation loop.** Run the dev tasks in parallel for fast feedback, score each answer with `task.score`,
   and report accuracy, tool calls, run time, tokens and cost. It should survive crashes and timeouts, be resumable,
   and make failures easy to inspect. Held-out tasks cannot be scored locally.

A note on the data: it is not perfect. A few tasks have debatable labels, dead links or strict verifiers (some only check
the first sentence of the answer). It is good enough for this exercise: note what you find and move on.

## Writing your own harness

Episodes are standard [BrowserGym](https://github.com/ServiceNow/BrowserGym) environments. Use
`make_env` rather than `gym.make` directly (it applies this workspace's task-prompt cleanup; see `tools/tw_clean.py`):

```python
import sys; sys.path.insert(0, "tools")
from tw_clean import make_env
from browsergym.utils.obs import flatten_axtree_to_str

env = make_env(206, headless=True)              # TW_* env vars are set by `eval "$(make -s env)"`
obs, info = env.reset()
print(obs["goal"])
print(flatten_axtree_to_str(obs["axtree_object"]))      # accessibility tree; bids like [12] are used in actions
obs, reward, terminated, truncated, info = env.step('click("12")')
obs, reward, terminated, truncated, info = env.step('send_msg_to_user("my answer")')   # ends the episode; reward = score
env.close()
```

Useful BrowserGym actions: `goto(url)`, `click(bid)`, `fill(bid, text)`, `press(bid, "Enter")`, `scroll(dx, dy)`,
`go_back()`, `new_tab()`, `tab_focus(i)`, `send_msg_to_user(text)`, `report_infeasible(reason)`.
Observations also include `dom_object`, `screenshot`, `open_pages_urls`, `last_action_error`.

Run it with the sites' environment variables set:

```bash
eval "$(make -s env)"      # exports TW_WIKI, TW_NEWS, TW_WEBSHOP (and JAVA_HOME)
.venv/bin/python my_harness.py
```

Facts about the environment:

* The task sets a **1 s `slow_mo` per browser action** and a 10 s navigation timeout (`timewarp/src/browsergym/timewarp/task.py`).
* **Dev vs held-out.** 29 tasks are your dev set (`make tasks SPLIT=dev`): run and score them as much as you like. The other 197
  tasks are held out and are scored by the interviewer: `make score` refuses them, and their reward is always 0.0 in `make_env` / `make episode`.
  Please don't feed the reward or `make score` back into your agent as a signal on held-out tasks; they are single-attempt.
* Scoring needs no browser: `make score` calls the same verifiers an episode uses. `tools/twctl.py score` also
  has `--json` output for programmatic use.
* Ports are pinned (8101/8102/8103) because macOS AirPlay occupies 5000.
* The three sites are plain Flask apps over static data, so state resets when you `make down && make up`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `make up` says a port is in use | `make down`, or override: `TW_WIKI_PORT=9101 make up` |
| shop search returns HTTP 500 | visit `http://localhost:8103/abc` first (creates the session) |
| `make up` is slow the first time | the wiki index (490 MB) is loaded into memory; wait for "ready" |
| `make doctor` reports a missing item | rerun `make setup` (idempotent) |
