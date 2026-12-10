"""The TimeWarp tasks: look one up by id, slice, filter, iterate, score."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator

from . import _backend
from ._backend import tw_clean, twctl
from .sites import Sites


@dataclass(frozen=True)
class Score:
    passed: bool | None          # None = could not be graded (e.g. judge needs an API key)
    checks: tuple[dict, ...]     # one entry per verifier: {"verifier": ..., "score": 1.0/0.0/None}

    def __bool__(self) -> bool:
        return bool(self.passed)


@dataclass(frozen=True)
class Task:
    """One question. Only what the agent is allowed to know is exposed."""
    id: int
    intent: str                  # the question text, i.e. the agent's goal
    sites: tuple[str, ...]       # which sites the task touches: 'wiki' / 'news' / 'webshop'
    start_urls: tuple[str, ...]  # where the browser starts (same ports in every UI version)
    answer_type: str             # 'text' | 'number' | 'list' | combos like 'text+number'
    split: str                   # 'dev' (you may score it) or 'heldout' (interviewer scores it)

    def __repr__(self) -> str:
        q = " ".join(self.intent.split())
        return f"Task(id={self.id}, {'+'.join(self.sites)}, {self.answer_type}, {self.split}: {q[:70]}{'...' if len(q) > 70 else ''})"

    def env(self, **gym_kwargs):
        """A BrowserGym environment for this task (sites must be up).

        ``env = task.env(headless=True); obs, info = env.reset()``. Rewards of held-out tasks are
        always 0.0. See README.md for the action and observation format.
        """
        if Sites.running_version() is None:
            raise RuntimeError("the sites are not running: use `Sites(version).up()` or `make up`")
        twctl.apply_tw_env()
        return tw_clean.make_env(self.id, **gym_kwargs)

    def score(self, answer: str) -> Score:
        """Grade a free-text answer with the benchmark's verifiers (dev tasks only, no browser)."""
        if self.split != "dev" and not tw_clean.interviewer_mode():
            raise PermissionError(
                f"task {self.id} is held out: the interviewer scores it. "
                "Score only the tasks in `dataset.dev`."
            )
        res = twctl.score_answer(twctl.get_task(self.id), answer)
        return Score(passed=None if res["score"] is None else res["score"] == 1.0,
                     checks=tuple(res["checks"]))


class Dataset:
    """A collection of tasks.

        ds = load()                       # all 226 tasks
        ds[163]                           # one task by id
        ds.dev, ds.heldout                # slices
        ds.filter(site='news', answer_type='number')
        for task in ds.dev: ...
        for task in ds.iter_version(3): ...   # starts the sites at UI version 3, then yields
    """

    def __init__(self, tasks: Iterable[Task]):
        self._tasks = {t.id: t for t in sorted(tasks, key=lambda t: t.id)}

    # -- access ---------------------------------------------------------------------
    def __getitem__(self, task_id: int) -> Task:
        try:
            return self._tasks[task_id]
        except KeyError:
            raise KeyError(f"no task {task_id} in this dataset (it may be held out of this slice or not part of the exercise)") from None

    get = __getitem__

    def __iter__(self) -> Iterator[Task]:
        return iter(self._tasks.values())

    def __len__(self) -> int:
        return len(self._tasks)

    def __contains__(self, task_id: int) -> bool:
        return task_id in self._tasks

    @property
    def ids(self) -> list[int]:
        return list(self._tasks)

    def __repr__(self) -> str:
        return f"Dataset({len(self)} tasks)"

    # -- slices ---------------------------------------------------------------------
    @property
    def dev(self) -> "Dataset":
        return self.filter(split="dev")

    @property
    def heldout(self) -> "Dataset":
        return self.filter(split="heldout")

    def filter(self, *, site: str | None = None, answer_type: str | None = None,
               split: str | None = None, text: str | None = None, ids: Iterable[int] | None = None,
               single_site: bool | None = None) -> "Dataset":
        """Return the sub-dataset matching ALL given criteria.

        site: 'wiki' | 'news' | 'webshop' (tasks that touch it); answer_type: substring, e.g. 'number';
        text: case-insensitive substring of the question; single_site: True/False.
        """
        wanted = set(ids) if ids is not None else None
        out = []
        for t in self:
            if site and site not in t.sites:
                continue
            if answer_type and answer_type not in t.answer_type:
                continue
            if split and t.split != split:
                continue
            if text and text.lower() not in t.intent.lower():
                continue
            if wanted is not None and t.id not in wanted:
                continue
            if single_site is not None and (len(t.sites) == 1) != single_site:
                continue
            out.append(t)
        return Dataset(out)

    # -- iterate in a UI version ----------------------------------------------------
    def iter_version(self, version: int, *, sites: Sites | None = None) -> Iterator[Task]:
        """Make sure the sites run at UI ``version`` (starting or restarting them), then yield the tasks.

        The sites are left running afterwards; call ``Sites().down()`` or `make down` when done.
        """
        (sites or Sites(version)).up(version)
        yield from self


def load() -> Dataset:
    """All tasks available in this exercise (withdrawn tasks are excluded)."""
    tasks = []
    for raw in twctl.load_tasks():
        tid = raw["task_id"]
        if tid in tw_clean.WITHDRAWN and not tw_clean.interviewer_mode():
            continue
        tasks.append(Task(
            id=tid,
            intent=raw["intent"],
            sites=tuple(raw["sites"]),
            start_urls=tuple(twctl.resolve(u) for u in raw["start_url"].split(" |AND| ")),
            answer_type=twctl.answer_type(raw),
            split=tw_clean.split_of(tid),
        ))
    return Dataset(tasks)
