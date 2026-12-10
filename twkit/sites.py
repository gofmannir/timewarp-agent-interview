"""Start, stop and switch the three local sites (Wiki, News, Shop)."""
from __future__ import annotations

import subprocess
import sys

from . import _backend
from ._backend import twctl

VERSIONS = (1, 2, 3, 4, 5, 6)

#: Theme directory name per UI version, per site.
THEMES = {site: dict(names) for site, names in twctl.THEMES.items()}


class Sites:
    """The three sites at one UI version (1 = oldest era ... 6 = minimal).

        sites = Sites(version=3)
        sites.up()                 # no-op if already running at version 3
        sites.switch(5)            # restart everything at version 5
        sites.urls                 # {'wiki': 'http://localhost:8101', ...}
        sites.down()

    Also a context manager: ``with Sites(2): ...`` starts on entry and stops on exit
    (pass ``keep_running=True`` to leave them up).
    """

    def __init__(self, version: int = 1, *, keep_running: bool = False, timeout: int = 240):
        self._check(version)
        self.version = version
        self.keep_running = keep_running
        self.timeout = timeout

    @staticmethod
    def _check(version: int) -> None:
        if version not in VERSIONS:
            raise ValueError(f"UI version must be one of {VERSIONS}, got {version!r}")

    @property
    def urls(self) -> dict[str, str]:
        return dict(twctl.URLS)

    @property
    def themes(self) -> dict[str, str]:
        """Theme name of each site at the current version."""
        return {site: names[self.version] for site, names in THEMES.items()}

    def is_up(self) -> bool:
        """True if all three sites answer *and* run this object's UI version."""
        return self.running_version() == self.version

    @staticmethod
    def running_version() -> int | None:
        """UI version the sites currently run at, or None if they are not (all) up."""
        state = twctl.read_state()
        pids = state.get("pids", {})
        if not pids or not all(twctl.pid_alive(p) for p in pids.values()):
            return None
        if any(twctl.http_code(twctl.health_url(n)) != 200 for n in twctl.PORTS):
            return None
        return state.get("version")

    def up(self, version: int | None = None) -> "Sites":
        """Start the sites (restarts them if they run a different version)."""
        if version is not None:
            self._check(version)
            self.version = version
        if self.is_up():
            return self
        self._ctl("up", "--version", str(self.version), "--timeout", str(self.timeout))
        return self

    def switch(self, version: int) -> "Sites":
        """Move to another UI version."""
        return self.up(version)

    def down(self) -> None:
        self._ctl("down")

    def _ctl(self, *args: str) -> None:
        proc = subprocess.run(
            [sys.executable, str(_backend.TOOLS / "twctl.py"), *args],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"twctl {' '.join(args)} failed:\n{proc.stdout}{proc.stderr}")

    def __enter__(self) -> "Sites":
        return self.up()

    def __exit__(self, *exc) -> None:
        if not self.keep_running:
            self.down()

    def __repr__(self) -> str:
        return f"Sites(version={self.version}, up={self.is_up()})"
