"""Create TimeWarp episodes with this workspace's task-prompt cleanup applied.

Use ``make_env`` instead of a bare ``gym.make("browsergym/timewarp.N")``; it is the same
BrowserGym environment, with the goal text normalized to the task question only.

    import sys; sys.path.insert(0, "tools")
    from tw_clean import make_env
    env = make_env(206, headless=True)
"""
from __future__ import annotations

import os

_PATCHED = False


def install() -> None:
    # Workspace prompt cleanup; rationale is in the interviewer notes.
    global _PATCHED
    if _PATCHED or os.environ.get("TW_KEEP_PLANS") == "1":
        return
    from browsergym.timewarp.task import GenericTimeWarpTask

    orig_init = GenericTimeWarpTask.__init__

    def init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        for conf in self.task_configs:
            conf.pop("additional_instructions", None)

    GenericTimeWarpTask.__init__ = init
    _PATCHED = True


# Candidate dev set = upstream `train` tasks (205-231) + four easy single-site warm-ups, minus withdrawn
# tasks. Everything else is held out: its reward is hidden here and scored by the interviewer.
WITHDRAWN = {32, 96, 143, 217, 226}
DEV_WARMUP = {78, 108, 163, 166}


def split_of(task_id: int) -> str:
    return "dev" if 205 <= task_id <= 231 or task_id in DEV_WARMUP else "heldout"


def interviewer_mode() -> bool:
    return os.environ.get("TW_INTERVIEWER") == "1"


def make_env(task_id: int, **kwargs):
    """gym.make("browsergym/timewarp.<id>") with this workspace's prompt cleanup applied.

    For held-out tasks the reward returned by ``step`` is always 0.0 (the interviewer scores them).
    """
    install()
    import gymnasium as gym

    import browsergym.timewarp  # noqa: F401  (registers the env ids)

    env = gym.make(f"browsergym/timewarp.{task_id}", **kwargs)
    if split_of(task_id) == "heldout" and not interviewer_mode():
        env = _HideReward(env)
    return env


def _hide_reward_cls():
    import gymnasium as gym

    class HideReward(gym.Wrapper):
        def step(self, action):
            obs, _reward, terminated, truncated, info = self.env.step(action)
            return obs, 0.0, terminated, truncated, info

    return HideReward


def _HideReward(env):
    return _hide_reward_cls()(env)
