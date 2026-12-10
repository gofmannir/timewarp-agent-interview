"""twkit: a small interface to the TimeWarp tasks and sites.

    import twkit

    ds = twkit.load()                      # 226 tasks
    task = ds[163]                         # by id
    print(task.intent, task.sites, task.answer_type)

    for t in ds.dev.filter(site="news"):   # slices and filters
        ...

    with twkit.Sites(version=3) as sites:  # the three sites in UI era 3 (stopped on exit)
        env = task.env(headless=True)
        obs, info = env.reset()
        ...
        print(task.score("my answer"))     # dev tasks only
        sites.switch(5)                    # move to UI era 5

Run it with the workspace venv from the workspace root:  .venv/bin/python your_script.py
"""
from .dataset import Dataset, Score, Task, load
from .sites import THEMES, VERSIONS, Sites

__all__ = ["load", "Dataset", "Task", "Score", "Sites", "VERSIONS", "THEMES"]
