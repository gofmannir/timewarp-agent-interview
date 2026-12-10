"""Smallest useful script: start the sites at a UI version, walk the dev tasks, fetch each start page.

Run from the workspace root:   .venv/bin/python examples/explore.py [version]
"""
import sys

import httpx

import twkit


def main(version: int = 1) -> None:
    ds = twkit.load()
    with twkit.Sites(version=version) as sites:          # starts all three sites; stops them on exit
        print(sites, sites.themes)
        for task in ds.dev:                               # 29 dev tasks
            url = task.start_urls[0]
            resp = httpx.get(url, follow_redirects=True)
            print(f"\n=== task {task.id} [{', '.join(task.sites)}] {resp.status_code} {url}")
            print(task.intent[:120].replace("\n", " "))
            print(resp.text[:300].replace("\n", " "))     # the raw HTML your tools will have to make sense of


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
