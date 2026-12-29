"""Best-effort stable release notices and explicit, opt-in upgrades."""

from __future__ import annotations

import json
import math
import re
import shlex
import subprocess
import sys
from collections.abc import Mapping
from contextlib import suppress
from datetime import datetime, timezone
from http.client import HTTPMessage
from importlib import metadata
from threading import Thread
from time import monotonic
from typing import IO, Any
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

from . import __version__
from ._files import atomic_write_text
from .config import DEFAULT_CONFIG, HomePaths
from .logging_utils import scrub
from .shell import run_cmd


def parse_semver(raw: str) -> tuple[int, int, int] | None:
    match = re.fullmatch(r"v?(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", raw.strip())
    if not match:
        return None
    return int(match[1]), int(match[2]), int(match[3])


def _cached(paths: HomePaths, repo: str, ttl: float) -> dict[str, Any] | None:
    try:
        data = json.loads(paths.update_cache_file.read_bytes())
        if not isinstance(data, dict) or data.get("repo") != repo:
            return None
        checked = datetime.fromisoformat(data["checked_at"].replace("Z", "+00:00"))
        age = (datetime.now(timezone.utc) - checked).total_seconds()
        if 0 <= age < ttl * 3600 and parse_semver(data["latest"]):
            return data
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        pass
    return None


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(
        self, req: Request, fp: IO[bytes], code: int, msg: str, headers: HTTPMessage, newurl: str
    ) -> None:
        return None


def _redirect_tag(repo: str, headers: dict[str, str], timeout: float) -> str | None:
    """Read GitHub's release redirect without fetching the destination page."""
    req = Request(f"https://github.com/{repo}/releases/latest", headers=headers, method="HEAD")
    try:
        with build_opener(_NoRedirect()).open(req, timeout=timeout):
            return None  # A successful response without a redirect has no tag.
    except HTTPError as exc:
        # urllib surfaces an unfollowed redirect as an HTTPError.
        with exc:
            if exc.code not in (301, 302, 307, 308):
                return None
            location = exc.headers.get("Location", "")

    # Match the entire absolute URL, allowing case differences only in the origin and repo.
    match = re.fullmatch(
        rf"(?ai:https://github\.com/{re.escape(repo)})/releases/tag/(\S+)", location
    )
    return match[1] if match and parse_semver(match[1]) else None


def _fetch_release(repo: str, current_version: str, timeout: float) -> dict[str, Any] | None:
    """Bound DNS and multi-read delays as well as the socket timeout.

    A late response cannot update the cache or keep the CLI alive.
    """
    headers = {"User-Agent": f"asr-kit/{current_version}"}
    deadline = monotonic() + timeout
    data: dict[str, Any] | None = None

    def fetch() -> None:
        nonlocal data
        try:
            tag = _redirect_tag(repo, headers, timeout)
        except Exception:
            tag = None
        if tag:
            data = {"tag_name": tag}
            return

        remaining = deadline - monotonic()
        if remaining <= 0.2:
            return
        try:
            req = Request(f"https://api.github.com/repos/{repo}/releases/latest", headers=headers)
            with urlopen(req, timeout=remaining) as response:
                release = json.load(response)
            if isinstance(release, dict):
                data = release
        except HTTPError as exc:
            exc.close()
        except Exception:
            # Release notices are optional, including on offline and rate-limited hosts.
            return

    thread = Thread(target=fetch, daemon=True)
    thread.start()
    thread.join(max(0.0, deadline - monotonic()))
    return None if thread.is_alive() else data


def check_for_update(
    config: Mapping[str, Any],
    *,
    paths: HomePaths | None = None,
    force: bool = False,
    allow_network: bool = True,
    current_version: str = __version__,
) -> dict[str, Any]:
    settings = {**DEFAULT_CONFIG["update"], **config.get("update", {})}
    status: dict[str, Any] = {
        "enabled": bool(settings["enabled"]),
        "current": current_version,
        "latest": None,
        "update_available": False,
        "release_url": None,
        "upgrade_cmd": "asr-kit update --yes",
        "from_cache": False,
        "checked_at": None,
    }
    if not status["enabled"] and not (force and allow_network):
        return status
    paths = paths or HomePaths()
    repo = settings["repo"]
    try:
        release = None if force else _cached(paths, repo, float(settings["ttl_hours"]))
        if release:
            status["from_cache"] = True
        elif allow_network:
            timeout = float(settings["timeout_sec"])
            if timeout <= 0 or not math.isfinite(timeout):
                return status
            data = _fetch_release(repo, current_version, timeout)
            if not data:
                return status
            tag = data["tag_name"].strip()
            if data.get("draft") or data.get("prerelease") or not parse_semver(tag):
                return status
            release = {
                "repo": repo,
                "latest": tag.removeprefix("v"),
                "release_url": data.get("html_url")
                or f"https://github.com/{repo}/releases/tag/{tag}",
                "checked_at": datetime.now(timezone.utc).isoformat(),
            }
            with suppress(OSError):
                atomic_write_text(paths.update_cache_file, json.dumps(release))
        if release:
            latest = parse_semver(release["latest"])
            current = parse_semver(current_version)
            status.update(
                latest=release["latest"],
                release_url=release.get("release_url"),
                checked_at=release["checked_at"],
                update_available=bool(latest and current and latest > current),
            )
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, OverflowError):
        return status
    return status


def update_notice(status: Mapping[str, Any]) -> dict[str, Any] | None:
    if not status["update_available"]:
        return None
    return {key: status[key] for key in ("current", "latest", "release_url", "upgrade_cmd")}


def envelope_update_notice(
    config: Mapping[str, Any], *, paths: HomePaths | None = None, allow_network: bool = True
) -> dict[str, Any] | None:
    return update_notice(check_for_update(config, paths=paths, allow_network=allow_network))


def detect_install_method() -> dict[str, Any]:
    pip_target = "asr-kit"
    with suppress(metadata.PackageNotFoundError, OSError, ValueError, AttributeError):
        raw = metadata.distribution("asr-kit").read_text("direct_url.json")
        direct = json.loads(raw) if raw else {}
        if direct.get("dir_info", {}).get("editable"):
            return {
                "method": "editable",
                "argv": None,
                "command": "Update your source checkout and sync its environment manually.",
            }
        if direct.get("vcs_info", {}).get("vcs") == "git":
            url = urlsplit(str(direct.get("url", "")))
            if url.scheme in ("http", "https") and url.hostname:
                # Never copy embedded credentials or signed query strings into a plan.
                host = url.netloc.rpartition("@")[2]
                pip_target = "git+" + url._replace(netloc=host, query="", fragment="").geturl()
    executable = sys.executable.replace("\\", "/").lower()
    if "/uv/tools/" in executable:
        method, argv = "uv-tool", ["uv", "tool", "upgrade", "asr-kit"]
    elif "/pipx/venvs/" in executable:
        method, argv = "pipx", ["pipx", "upgrade", "asr-kit"]
    else:
        method, argv = "pip", [sys.executable, "-m", "pip", "install", "--upgrade", pip_target]
    command = subprocess.list2cmdline(argv) if sys.platform == "win32" else shlex.join(argv)
    return {"method": method, "argv": argv, "command": command}


def perform_update(
    config: Mapping[str, Any],
    *,
    paths: HomePaths | None = None,
    yes: bool = False,
    allow_network: bool = True,
    stream: bool = False,
) -> dict[str, Any]:
    status = check_for_update(config, paths=paths, force=True, allow_network=allow_network)
    if allow_network and status["latest"] is None:
        # A manual refresh bypasses the passive-check preference, including on a cache hit.
        settings = {**config.get("update", {}), "enabled": True}
        cached = check_for_update(
            {**config, "update": settings}, paths=paths, force=False, allow_network=False
        )
        if cached["from_cache"]:
            status = {**cached, "enabled": status["enabled"]}
    plan = {**status, **detect_install_method(), "executed": False}
    return apply_update_plan(plan, stream=stream) if yes else plan


def can_apply_update(plan: Mapping[str, Any]) -> bool:
    return bool(
        plan.get("update_available")
        and plan.get("method") != "editable"
        and plan.get("argv")
        and not plan.get("executed")
    )


def apply_update_plan(plan: Mapping[str, Any], *, stream: bool = False) -> dict[str, Any]:
    """Run exactly the previewed installer command without checking for releases again."""
    receipt = dict(plan)
    if plan["method"] == "editable":
        receipt["reason"] = "editable_install"
    elif can_apply_update(plan):
        result = run_cmd(plan["argv"], timeout_sec=600, stream_stderr=stream)
        receipt.update(executed=True, returncode=result.returncode)
        if result.returncode:
            receipt["stderr"] = scrub(result.stderr)[-2000:]
    return receipt
