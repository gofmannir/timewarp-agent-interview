# TimeWarp web agent

An agent that answers TimeWarp questions by browsing the local Wiki, News and Shop sites. It has its own
browser tools, a tool-use loop and a parallel, resumable evaluation loop. The model is Claude Haiku 5.5
(`anthropic/claude-haiku-5.5` on OpenRouter).

## Install and run

From the repository root:
```bash
make setup                                   # benchmark, venv, Chromium (see the root README)
source .venv/bin/activate
uv pip install -r requirements-agent.txt
# put OPENROUTER_API_KEY=... in a .env file at the root
make up VERSION=1
```

These commands call the model and cost money:
```bash
python -m agent.run_task --task 163 --run try1            # one task
python -m agent.run_eval --run dev3 --max-cost 0.50       # all 29 dev tasks, 4 in parallel
python -m agent.run_eval --run dev3 --max-cost 0.10 --tasks 207 208 --rerun
```

These are free:
```bash
python -m agent.report --run dev3           # summary table, also written to runs/dev3/report.md
python -m agent.check_browsergym --run dev3 # replay tasks 163, 206, 229 in the official environment
python -m pytest tests -q                   # the model is faked; the sites must be up
```

## How it works

```
run_eval  --- one process per task --->  run_task
(budget, kill,                              |
 resume)                                    v
                  model  <-- messages --  loop  -- tool calls -->  tools (Playwright) --> sites
                                            |
                                            v
                              runs/<run>/<task>.json  (answer, steps, cost, grade)
```

The model gets the question and the start URLs, then calls one tool at a time: `open_page`, `search`,
`find_in_page`, `page_exists`, `click`, `fill`, `place_order`. It ends with `finish`. The dev answer is then
graded with `task.score`. The result file keeps each tool call and its output, so a failure can be read step by step.

`check_browsergym` repeats the saved tool calls on a BrowserGym page, sends the saved answer with
`send_msg_to_user` and compares the reward with the saved grade. It does not call the model.

## Why Playwright with own tools and a hand-written loop

- Tools return short text with numbered links. Long pages are split into parts.
- The tools can enforce rules in code: only the three local sites, and buying only through `place_order`,
  which refuses options that do not exist and does not let the model skip them silently.
- The benchmark environment adds 1 second to every browser action; the agent's own browser does not.
- Money and time limits have to be checked before every model call. A short loop of our own makes that direct.

## Spending limits

The values are in `agent/config.py`; `--max-cost` is given on the command line.
| Limit | Value |
|---|---|
| Per launch | `--max-cost`, required by `run_eval` |
| All runs together | 3.00 USD (`DEV_BUDGET`), counted in `runs/spend.jsonl` |
| Per task | 0.05 USD, 25 model calls, 60,000 input tokens |
| Per reply | 4,000 output tokens |
| Time per task | final answer requested after 225 s, process killed at 360 s |

A call whose cost is unknown (timeout, connection error, server error) is logged at its worst-case price.
The SDK's own retries are off; the agent retries once, after 5 seconds.

## Crash, timeout, Ctrl+C, resume

- **A call fails twice:** the agent tries to get a final answer from what it has read. The failure is saved in the steps.
  A rejected request (for example a wrong key) ends the task with status `error`.
- **A task crashes or passes the hard limit:** `run_eval` kills its process group, browser included, records
  `crashed` or `killed` and charges the full per-task amount.
- **Ctrl+C, SIGTERM or a closed terminal:** running tasks are killed and recorded the same way, and the
  resume command is printed.
- **Resume:** run the same command again. Completed dev tasks are skipped, passed or not. The others run again,
  and an old result is kept as `<task>.1.json`.
- A lock in `runs/lock` allows one `run_eval` at a time.

## Results on dev (UI version 1)

- First full run: 27/29. Tasks 207 and 208 had correct content but not in the first sentence, which some
  verifiers require. One general prompt rule fixed them.
- Final run: 28/29, 0.0491 USD in total, 8.8 s per task on average.
- Task 221 passed in the first run and failed in the final one with the same content. Its verifier accepts
  "No news article ... exists" but not "no related article found". It is left as is, to avoid tuning for one
  verifier. So single runs vary by about one task.
- The prompt was tuned on dev, so the dev score is optimistic. Held-out tasks were not run.
- Full report of the final run: [report-dev.md](report-dev.md).

## Known limits

- Checked on UI version 1 only.
- Wiki titles with a slash (AC/DC) give 404 because of the site's route.
- The forced final call (`tool_choice` on `finish`) is accepted by Claude Haiku 5.5; newer Sonnet and Opus
  models reject it, so changing `MODEL` needs a change there. In the full runs it was used once, in task 108
  of the first run after two failed connections, and it worked. No run reached a money, token or call limit.
- `CALL_TIMEOUT_SECONDS` (45) is a per-read timeout. The hard limit is the 360 second kill.
- One attempt per held-out task, across run names, holds only for `run_eval` (markers in
  `runs/heldout_started`). `run_task` started by hand neither reads nor writes the marker, does not take
  the launch lock and has no hard kill.
- In the dev runs only task 229 places an order, and its product has no options. The option logic is
  covered by browser tests, not by a scored task.
- Judge-graded tasks would stay "not graded": no judge model is called.

## Debatable labels and data notes

- Task 221: the strict wording described above.
- Task 166: the question and the News article say 2024, but the article seems to be about the 2011 Joplin
  tornado with a wrong archive date.

## Next steps

From the transcripts; not done, because they change what the model sees and need a new measured run.

- `find_in_page` should name the page it searched.
- The first message should list the three base URLs: the model sometimes opens `/wiki/` on the wrong port.
- The error for an old element number should say that numbers change on every page.
