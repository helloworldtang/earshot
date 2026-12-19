"""fda 单测:TCC 目录探测/弹框分流/授权等待(无真弹框,osascript 与 open 全替身)。"""

import sys
from pathlib import Path

import pytest

from earshot.config import Settings
from earshot.fda import (
    CHOICE_SCAN,
    CHOICE_SETTINGS,
    CHOICE_SKIP,
    _pop_dialog,
    browser_data_dirs,
    browser_granted,
    resolve_denied_login,
    wait_for_grant,
)


def test_browser_data_dirs_mapping(tmp_path: Path) -> None:
    chrome = tmp_path / "Library" / "Application Support" / "Google" / "Chrome"
    assert browser_data_dirs("chrome", home=tmp_path)[0] == chrome
    assert browser_data_dirs("safari", home=tmp_path)[0] == tmp_path / "Library" / "Cookies"
    assert browser_data_dirs("netscape", home=tmp_path) == []  # 未知浏览器不可探测


def test_browser_granted_detects_listability(tmp_path: Path) -> None:
    d = tmp_path / "Library" / "Application Support" / "Google" / "Chrome"
    d.mkdir(parents=True)
    assert browser_granted("chrome", home=tmp_path)  # 目录可枚举 = TCC 放行信号
    locked = tmp_path / "Library" / "Application Support" / "Microsoft Edge"
    locked.mkdir(parents=True)
    locked.chmod(0o000)
    try:
        assert not browser_granted("edge", home=tmp_path)  # EPERM = 未授权
    finally:
        locked.chmod(0o755)  # 清理,免得 tmp 残留不可删


def test_pop_dialog_parses_button(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []

    def fake_run(cmd: list[str], **_k: object) -> object:
        seen.append(cmd)
        return type("R", (), {"stdout": f"button returned:{CHOICE_SCAN}"})()

    monkeypatch.setattr("subprocess.run", fake_run)
    assert _pop_dialog("iTerm") == CHOICE_SCAN
    assert any("osascript" in c for c in seen)  # 走系统 osascript

    monkeypatch.setattr("subprocess.run", lambda *_a, **_k: type("R", (), {"stdout": ""})())
    assert _pop_dialog("iTerm") == CHOICE_SKIP  # Esc/关闭 → 跳过


def _fake_tty(monkeypatch: pytest.MonkeyPatch, tty: bool, readline: str | None = None) -> None:
    members: dict[str, object] = {"isatty": lambda self: tty}
    if readline is not None:
        members["readline"] = lambda self: readline
    monkeypatch.setattr(sys, "stdin", type("FakeTty", (), members)())


def _settings(home: Path) -> Settings:
    return Settings(home=home, model_root=home / "m", exomind_base_url="https://x", exomind_api_key="")


def test_resolve_denied_login_non_interactive_skips(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fake_tty(monkeypatch, False)
    assert resolve_denied_login("chrome") == (None, None)  # 非交互不弹框,直接匿名


def test_resolve_denied_login_scan_writes_own_cookie_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import earshot.fda as fda

    _fake_tty(monkeypatch, True)
    cookie_file = tmp_path / "qr.txt"
    monkeypatch.setattr(fda, "_pop_dialog", lambda _app: CHOICE_SCAN)
    monkeypatch.setattr(fda, "load_settings", lambda: _settings(tmp_path))
    monkeypatch.setattr(fda, "run_login", lambda home: cookie_file)
    assert resolve_denied_login("chrome") == (None, cookie_file)  # 扫码 → 自有文件


def test_resolve_denied_login_settings_grant_reuses_browser(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import earshot.fda as fda

    _fake_tty(monkeypatch, True)
    opened: list[str] = []
    monkeypatch.setattr(fda, "_pop_dialog", lambda _app: CHOICE_SETTINGS)
    monkeypatch.setattr(fda, "wait_for_grant", lambda *_a, **_k: True)

    def fake_run(cmd: list[str], **_k: object) -> object:
        opened.append(" ".join(cmd))
        return type("R", (), {"stdout": ""})()

    monkeypatch.setattr("subprocess.run", fake_run)
    assert resolve_denied_login("chrome") == ("chrome", None)  # 授权生效 → 沿用浏览器登录态
    assert opened and "x-apple.systempreferences" in opened[0]  # 深链直达 FDA 面板


def test_resolve_denied_login_settings_timeout_falls_back_anonymous(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import earshot.fda as fda

    _fake_tty(monkeypatch, True)
    monkeypatch.setattr(fda, "_pop_dialog", lambda _app: CHOICE_SETTINGS)
    monkeypatch.setattr(fda, "wait_for_grant", lambda *_a, **_k: False)
    monkeypatch.setattr("subprocess.run", lambda *_a, **_k: type("R", (), {"stdout": ""})())
    assert resolve_denied_login("chrome") == (None, None)  # 超时 → 匿名(指引已打印)


# ---------- wait_for_grant:轮询 + 回车立即重查 ----------


def _locked_chrome(tmp_path: Path) -> Path:
    d = tmp_path / "Library" / "Application Support" / "Google" / "Chrome"
    d.mkdir(parents=True)
    d.chmod(0o000)
    return d


def test_wait_for_grant_immediate(tmp_path: Path) -> None:
    from earshot.fda import wait_for_grant

    d = tmp_path / "Library" / "Application Support" / "Google" / "Chrome"
    d.mkdir(parents=True)
    assert wait_for_grant("chrome", home=tmp_path)  # 已可枚举,直接通过


def test_wait_for_grant_enter_denied_hints_restart(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    locked = _locked_chrome(tmp_path)
    _fake_tty(monkeypatch, True, readline="\n")  # 用户连按回车
    monkeypatch.setattr("select.select", lambda *_a, **_k: ([sys.stdin], [], []))
    try:
        ok = wait_for_grant("chrome", home=tmp_path)
    finally:
        locked.chmod(0o755)
    out = capsys.readouterr().out
    assert not ok  # 授权对已运行进程不生效时,轮询到超时
    assert out.count("完全退出重开") == 1  # 重开指引只提示一次,不刷屏


def test_wait_for_grant_enter_recheck_granted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import earshot.fda as fda

    _fake_tty(monkeypatch, True, readline="\n")
    states = iter([False, True])  # 首查未生效,回车重查时生效
    monkeypatch.setattr(fda, "browser_granted", lambda _b, home=None: next(states))
    assert wait_for_grant("chrome", home=tmp_path)
    assert "授权生效" in capsys.readouterr().out
