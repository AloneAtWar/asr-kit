import json
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock
from urllib.error import URLError
from urllib.request import OpenerDirector, Request

import pytest

from asr_kit import __version__, updater
from asr_kit.config import HomePaths, load_config
from asr_kit.shell import CmdResult

LATEST = "https://github.com/AloneAtWar/asr-kit/releases/latest"
TAG = "https://github.com/AloneAtWar/asr-kit/releases/tag/"
API = "https://api.github.com/repos/AloneAtWar/asr-kit/releases/latest"


@pytest.mark.parametrize(
    ("tag", "version"),
    [
        ("v0.2.0", (0, 2, 0)),
        ("10.2.30", (10, 2, 30)),
        ("v1.0.0-rc.1", None),
        ("0.1.0a0", None),
        ("0.2", None),
        ("1.0.0.0", None),
        ("01.2.3", None),
        ("", None),
    ],
)
def test_semver(tag, version):
    assert updater.parse_semver(tag) == version


@pytest.fixture
def paths(tmp_path):
    return HomePaths(tmp_path / "home")


@pytest.fixture
def github(http_server, monkeypatch):
    """Run both urllib openers against loopback, including actual redirect handling."""
    http_server.targets = []
    http_server.timeouts = []
    original_open = OpenerDirector.open

    def open_local(opener, request, data=None, timeout=None):
        http_server.targets.append(request.full_url)
        http_server.timeouts.append(timeout)
        local = Request(
            http_server.url, headers=dict(request.header_items()), method=request.get_method()
        )
        return original_open(opener, local, data, timeout)

    monkeypatch.setattr(OpenerDirector, "open", open_local)
    return http_server


@pytest.mark.parametrize("code", [301, 302, 307, 308])
def test_release_redirect_is_single_hop_and_repo_case_insensitive(github, paths, code):
    github.responses.append((code, {"Location": TAG.lower() + "v0.2.0"}))
    status = updater.check_for_update({}, paths=paths)
    assert status["latest"] == "0.2.0" and status["update_available"]
    assert status["release_url"] == TAG + "v0.2.0"
    assert github.targets == [LATEST]
    assert github.timeouts == [3.0]
    assert github.requests[0][0] == "HEAD"
    assert github.requests[0][2]["User-Agent"] == f"asr-kit/{__version__}"


@pytest.mark.parametrize(
    "location",
    [
        TAG.replace("https:", "http:") + "v0.2.0",
        TAG.replace("github.com", "evil.example") + "v0.2.0",
        TAG.replace("github.com", "github.com@evil.example") + "v0.2.0",
        TAG.replace("AloneAtWar", "other") + "v0.2.0",
        "https://github.com/AloneAtWar/asr-kit/releases",
        "/AloneAtWar/asr-kit/releases/tag/v0.2.0",
        TAG + "v1.0.0-rc.1",
        TAG + "v0.2.0/extra",
        TAG + "v0.2.0?query",
        TAG + "v0.2.0#fragment",
    ],
)
def test_invalid_redirect_is_never_followed_or_cached(github, paths, location):
    github.responses.extend([(302, {"Location": location}), (403, {})])
    status = updater.check_for_update({}, paths=paths)
    assert github.targets == [LATEST, API]
    assert status["latest"] is None and not status["update_available"]
    assert status["release_url"] is None and not paths.update_cache_file.exists()


@pytest.mark.parametrize("code", [200, 302, 303, 403, 404, 405])
def test_unusable_head_falls_back_to_rest(github, paths, code):
    headers = {} if code == 302 else {"Location": TAG + "v0.3.0"}
    github.responses.extend(
        [(code, headers), (200, {"tag_name": "v0.2.0", "html_url": "https://example.org/new"})]
    )
    status = updater.check_for_update({}, paths=paths)
    assert github.targets == [LATEST, API]
    assert [req[0] for req in github.requests] == ["HEAD", "GET"]
    assert github.requests[1][2]["User-Agent"] == f"asr-kit/{__version__}"
    assert 0.2 < github.timeouts[1] <= github.timeouts[0]
    assert status["latest"] == "0.2.0" and status["release_url"] == "https://example.org/new"


def test_check_cache_expiry_force_and_notice(github, paths):
    github.responses.extend(
        [
            (302, {"Location": TAG + "v0.2.0"}),
            (302, {"Location": TAG + "0.3.0"}),
            (302, {"Location": TAG + "v0.4.0"}),
        ]
    )
    status = updater.check_for_update({}, paths=paths)
    assert status["update_available"] and not status["from_cache"]
    assert status["latest"] == "0.2.0" and status["checked_at"]
    assert updater.envelope_update_notice({}, paths=paths) == {
        "latest": "0.2.0",
        "current": __version__,
        "release_url": TAG + "v0.2.0",
        "upgrade_cmd": "asr-kit update --yes",
    }
    cached = updater.check_for_update({}, paths=paths, current_version="0.2.0")
    assert cached["from_cache"] and not cached["update_available"]
    assert len(github.requests) == 1
    refreshed = updater.check_for_update({}, paths=paths, force=True)
    assert refreshed["latest"] == "0.3.0" and not refreshed["from_cache"]
    cache = json.loads(paths.update_cache_file.read_bytes())
    cache["checked_at"] = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat()
    paths.update_cache_file.write_text(json.dumps(cache), encoding="utf-8")
    assert updater.envelope_update_notice({}, paths=paths, allow_network=False) is None
    assert updater.check_for_update({}, paths=paths)["latest"] == "0.4.0"
    assert len(github.requests) == 3


def test_no_network_and_disabled(paths, monkeypatch):
    send = Mock()
    monkeypatch.setattr(OpenerDirector, "open", send)
    monkeypatch.setenv("ASR_KIT_HOME", str(paths.root))
    monkeypatch.setenv("ASR_KIT_NO_UPDATE_CHECK", "1")
    config = load_config()
    status = updater.check_for_update(config)
    assert not status["enabled"] and not status["update_available"]
    assert updater.check_for_update(config, force=True, allow_network=False) == status
    assert updater.envelope_update_notice({}, paths=paths, allow_network=False) is None
    send.assert_not_called()
    assert not paths.root.exists()


def test_manual_check_bypasses_disabled_passive_checks(github, paths):
    config = {"update": {"enabled": False}}
    github.responses.append((302, {"Location": TAG + "v0.2.0"}))
    status = updater.check_for_update(config, paths=paths, force=True)
    assert status["latest"] == "0.2.0" and status["update_available"]
    assert not status["from_cache"] and not status["enabled"]
    assert updater.envelope_update_notice(config, paths=paths) is None
    assert len(github.requests) == 1


@pytest.mark.parametrize(
    ("status", "payload"),
    [
        (404, {}),
        (403, {}),
        (500, {}),
        (200, b"invalid"),
        (200, {"tag_name": "v1.0.0rc1"}),
        (200, {"tag_name": "v1.0.0", "prerelease": True}),
        (200, {"tag_name": "v1.0.0", "draft": True}),
        (200, {"other": "unexpected"}),
    ],
)
def test_bad_release_is_silent(github, paths, status, payload):
    github.responses.extend([(405, {}), (status, payload)])
    result = updater.check_for_update({}, paths=paths)
    assert github.targets == [LATEST, API]
    assert result["latest"] is None and not result["update_available"]
    assert not paths.update_cache_file.exists()


@pytest.mark.parametrize("error", [URLError("offline"), TimeoutError(), OSError("no network")])
def test_timeout_or_offline_never_raises(monkeypatch, paths, error):
    send = Mock(side_effect=error)
    monkeypatch.setattr(OpenerDirector, "open", send)
    assert updater.envelope_update_notice({}, paths=paths) is None
    assert send.call_count == 2
    assert not paths.update_cache_file.exists()


def test_corrupt_cache_and_unwritable_cache_are_optional(github, paths, monkeypatch):
    paths.cache_dir.mkdir(parents=True)
    paths.update_cache_file.write_bytes(b"broken")
    github.responses.append(
        (302, {"Location": "https://github.com/Org/project/releases/tag/v2.0.0"})
    )
    monkeypatch.setattr(updater, "atomic_write_text", Mock(side_effect=PermissionError()))
    status = updater.check_for_update(
        {"update": {"repo": "org/project", "timeout_sec": 2}}, paths=paths
    )
    assert status["latest"] == "2.0.0" and not status["from_cache"]
    assert github.targets == ["https://github.com/org/project/releases/latest"]
    assert github.timeouts == [2]


@pytest.mark.parametrize(
    ("executable", "editable", "method"),
    [
        (r"C:\Users\test\uv\tools\asr-kit\Scripts\python.exe", False, "uv-tool"),
        ("/home/user/.local/share/pipx/venvs/asr-kit/bin/python", False, "pipx"),
        ("/tmp/my venv/bin/python", False, "pip"),
        ("/home/user/uv/tools/asr-kit/bin/python", True, "editable"),
    ],
)
def test_install_method(monkeypatch, executable, editable, method):
    distribution = Mock()
    distribution.read_text.return_value = json.dumps({"dir_info": {"editable": editable}})
    monkeypatch.setattr(updater.metadata, "distribution", lambda name: distribution)
    monkeypatch.setattr(updater.sys, "executable", executable)
    result = updater.detect_install_method()
    assert result["method"] == method and result["command"]
    if editable:
        assert result["argv"] is None
    else:
        assert result["argv"][-1] == "asr-kit"


@pytest.mark.parametrize(
    ("vcs", "url", "target"),
    [
        (
            "git",
            "https://github.com/AloneAtWar/asr-kit.git",
            "git+https://github.com/AloneAtWar/asr-kit.git",
        ),
        ("git", "http://host:8080/org/repo", "git+http://host:8080/org/repo"),
        (
            "git",
            "https://user:secret@host/org/repo.git?token=secret",
            "git+https://host/org/repo.git",
        ),
        ("hg", "https://host/org/repo", "asr-kit"),
        ("git", "ssh://host/org/repo", "asr-kit"),
        ("git", "file:///local/path", "asr-kit"),
    ],
)
def test_pip_vcs_upgrade_target(monkeypatch, vcs, url, target):
    distribution = Mock()
    distribution.read_text.return_value = json.dumps({"vcs_info": {"vcs": vcs}, "url": url})
    monkeypatch.setattr(updater.metadata, "distribution", lambda name: distribution)
    python = "/home/user/venv/bin/python"
    monkeypatch.setattr(updater.sys, "executable", python)
    result = updater.detect_install_method()
    assert result["method"] == "pip"
    assert result["argv"] == [python, "-m", "pip", "install", "--upgrade", target]
    assert target in result["command"] and "secret" not in str(result)


@pytest.mark.parametrize("folder", ["uv/tools", "pipx/venvs"])
def test_managed_git_install_keeps_its_installer(monkeypatch, folder):
    distribution = Mock()
    distribution.read_text.return_value = json.dumps(
        {"vcs_info": {"vcs": "git"}, "url": "https://host/org/repo.git"}
    )
    monkeypatch.setattr(updater.metadata, "distribution", lambda name: distribution)
    monkeypatch.setattr(updater.sys, "executable", f"/home/user/{folder}/asr-kit/bin/python")
    result = updater.detect_install_method()
    assert result["argv"] == (
        ["uv", "tool", "upgrade", "asr-kit"]
        if folder == "uv/tools"
        else ["pipx", "upgrade", "asr-kit"]
    )


@pytest.mark.parametrize(("age", "enabled"), [(1, True), (1, False), (25, True)])
def test_upgrade_when_forced_check_fails_uses_only_fresh_cache(
    github, paths, monkeypatch, age, enabled
):
    github.responses.append((302, {"Location": TAG + "v0.2.0"}))
    assert updater.check_for_update({}, paths=paths)["update_available"]
    cache = json.loads(paths.update_cache_file.read_bytes())
    cache["checked_at"] = (datetime.now(timezone.utc) - timedelta(hours=age)).isoformat()
    paths.update_cache_file.write_text(json.dumps(cache), encoding="utf-8")
    github.responses.extend([(504, {}), (403, {})])
    run = Mock(return_value=CmdResult(0, "", "", []))
    monkeypatch.setattr(updater, "run_cmd", run)
    monkeypatch.setattr(
        updater, "detect_install_method", lambda: {"method": "pip", "argv": ["upgrade"]}
    )
    config = {"update": {"enabled": enabled}}
    assert not updater.perform_update(config, paths=paths, yes=True, allow_network=False)[
        "executed"
    ]
    status = updater.perform_update(config, paths=paths, yes=True)
    assert status["enabled"] is enabled
    assert github.targets == [LATEST, LATEST, API]
    if age == 1:
        assert status["from_cache"] and status["latest"] == "0.2.0" and status["executed"]
        run.assert_called_once_with(["upgrade"], timeout_sec=600, stream_stderr=False)
    else:
        assert not status["from_cache"] and status["latest"] is None and not status["executed"]
        run.assert_not_called()


def test_upgrade_plan_and_execution(monkeypatch, paths):
    check = Mock(return_value={"update_available": True, "latest": "0.2.0"})
    run = Mock(return_value=CmdResult(0, "", "", []))
    method = {
        "method": "uv-tool",
        "argv": ["uv", "tool", "upgrade", "asr-kit"],
        "command": "uv tool upgrade asr-kit",
    }
    monkeypatch.setattr(updater, "check_for_update", check)
    monkeypatch.setattr(updater, "detect_install_method", lambda: method)
    monkeypatch.setattr(updater, "run_cmd", run)
    assert not updater.perform_update({}, paths=paths)["executed"]
    check.assert_called_once_with({}, paths=paths, force=True, allow_network=True)
    run.assert_not_called()
    status = updater.perform_update({}, yes=True)
    assert status["executed"] and status["returncode"] == 0
    assert run.call_args.args[0] == method["argv"]
    check.return_value = {"update_available": False, "latest": __version__}
    assert not updater.perform_update({}, yes=True)["executed"]
    method.update(method="editable", argv=None)
    assert updater.perform_update({}, yes=True)["reason"] == "editable_install"
    run.assert_called_once()


def test_apply_exact_preview_once_without_rechecking(monkeypatch, paths):
    check = Mock(return_value={"update_available": True, "latest": "0.2.0"})
    detect = Mock(return_value={"method": "pipx", "argv": ["pipx", "upgrade", "asr-kit"]})
    run = Mock(return_value=CmdResult(0, "", "", []))
    monkeypatch.setattr(updater, "check_for_update", check)
    monkeypatch.setattr(updater, "detect_install_method", detect)
    monkeypatch.setattr(updater, "run_cmd", run)
    plan = updater.perform_update({}, paths=paths)
    receipt = updater.apply_update_plan(plan, stream=True)
    assert not plan["executed"] and receipt == {**plan, "executed": True, "returncode": 0}
    assert updater.apply_update_plan(receipt) == receipt
    assert not updater.apply_update_plan({**plan, "method": "editable"})["executed"]
    assert not updater.apply_update_plan({**plan, "argv": None})["executed"]
    check.assert_called_once_with({}, paths=paths, force=True, allow_network=True)
    detect.assert_called_once_with()
    run.assert_called_once_with(plan["argv"], timeout_sec=600, stream_stderr=True)


@pytest.mark.parametrize("elapsed", [0.5, 0.8, 0.9])
def test_fallback_uses_only_remaining_budget(monkeypatch, paths, elapsed):
    clock = Mock(return_value=0.0)

    def failed_head(*args):
        clock.return_value = elapsed
        raise URLError("HEAD unavailable")

    get = Mock(side_effect=TimeoutError())
    monkeypatch.setattr(updater, "monotonic", clock)
    monkeypatch.setattr(updater, "_redirect_tag", failed_head)
    monkeypatch.setattr(updater, "urlopen", get)
    result = updater.check_for_update({"update": {"timeout_sec": 1}}, paths=paths)
    assert result["latest"] is None and not result["update_available"]
    if elapsed == 0.5:
        get.assert_called_once()
        assert get.call_args.kwargs["timeout"] == 0.5
    else:
        get.assert_not_called()


@pytest.mark.parametrize("method", ["HEAD", "GET"])
def test_stalled_network_cannot_hold_up_cli(monkeypatch, paths, method):
    from threading import Event

    release = Event()
    finished = Event()

    def stalled(opener, req, data=None, timeout=None):
        if req.get_method() != method:
            raise URLError("try the fallback")
        release.wait(timeout=3)
        finished.set()
        raise TimeoutError()

    monkeypatch.setattr(OpenerDirector, "open", stalled)
    try:
        config = {"update": {"timeout_sec": 0.05 if method == "HEAD" else 0.5}}
        result = updater.check_for_update(config, paths=paths)
        assert not result["update_available"] and not finished.is_set()
    finally:
        release.set()
        assert finished.wait(timeout=3)
    assert not paths.update_cache_file.exists()
