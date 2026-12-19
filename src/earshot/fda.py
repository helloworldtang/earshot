"""macOS 隐私权限引导:浏览器 cookie 库被 TCC 拦截时的弹框分流 + 授权等待。

macOS 对浏览器数据目录有 TCC 保护,终端无「完全磁盘访问权限」时 yt-dlp 连
Cookies 文件枚举都被拒。系统不允许程序给自己授权(SIP 保护 TCC 库),但可以
把体验做到一键到位:原生弹框讲清选项 → 深链直达设置面板 → 轮询授权自动续
(Raycast/备份类工具同款结构)。扫码登录(bililogin)是免权限主路线,本模块
服务愿意继续用浏览器登录态的用户。
"""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from earshot.config import load_settings, terminal_app_name
from earshot.qrlogin import QRLoginError, run_login

FDA_PANE_URL = "x-apple.systempreferences:com.apple.preference.security?Privacy_AllFiles"
GRANT_WAIT_S = 120.0
GRANT_POLL_S = 2.0

# 按钮 → 动作;顺序即弹框展示顺序,首个为默认按钮
CHOICE_SCAN = "扫码登录(推荐)"
CHOICE_SETTINGS = "打开系统设置"
CHOICE_SKIP = "跳过"
_DIALOG_BUTTONS = (CHOICE_SCAN, CHOICE_SETTINGS, CHOICE_SKIP)

_BROWSER_DATA_DIRS = {
    "chrome": "Library/Application Support/Google/Chrome",
    "chromium": "Library/Application Support/Chromium",
    "edge": "Library/Application Support/Microsoft Edge",
    "brave": "Library/Application Support/BraveSoftware/Brave-Browser",
    "vivaldi": "Library/Application Support/Vivaldi",
    "opera": "Library/Application Support/com.operasoftware.Opera",
    "firefox": "Library/Application Support/Firefox",
    "safari": "Library/Cookies",
}


def is_macos() -> bool:
    return sys.platform == "darwin"


def browser_data_dirs(browser: str, home: Path | None = None) -> list[Path]:
    """浏览器数据目录(macOS);未知浏览器返回空列表(无法轮询探测)。"""
    rel = _BROWSER_DATA_DIRS.get(browser.lower())
    return [(home or Path.home()) / rel] if rel else []


def browser_granted(browser: str, home: Path | None = None) -> bool:
    """cookie 数据目录当前可枚举(TCC 放行的操作信号)。"""
    return any(_listable(d) for d in browser_data_dirs(browser, home))


def _listable(d: Path) -> bool:
    try:
        next(iter(d.iterdir()), None)
        return True
    except OSError:
        return False


def _pop_dialog(app: str) -> str:
    """原生弹框三选(osascript);Esc/关闭按跳过处理。"""
    msg = (
        f"读取浏览器登录态需要给「{app}」开启完全磁盘访问权限。"
        "推荐扫码登录:免系统权限,手机 B站 App 扫一下即可。"
    )
    buttons = '", "'.join(_DIALOG_BUTTONS)
    script = f'display dialog "{msg}" with title "earshot" buttons {{"{buttons}"}} default button 1 with icon caution'
    r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, check=False)
    for choice in _DIALOG_BUTTONS:
        if choice in r.stdout:
            return choice
    return CHOICE_SKIP


def wait_for_grant(
    browser: str,
    print_fn: Callable[..., None] = print,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """轮询等待用户打开开关;授权即时生效时自动返回 True,超时 False。

    FDA 开关多数情况下对运行中的进程即时生效;超时通常是开关没开,或需要
    完全退出重开终端(个别版本授权对旧进程不刷新)。
    """
    if not browser_data_dirs(browser):
        return False  # 未知浏览器无法探测,不空等
    waited = 0.0
    while waited < GRANT_WAIT_S:
        if browser_granted(browser):
            print_fn("\r\033[K  ✓ 授权生效", flush=True)
            return True
        print_fn(f"\r→ 等待授权…(在系统设置打开开关后自动继续,{int(GRANT_WAIT_S - waited)}s)", end="", flush=True)
        sleep(GRANT_POLL_S)
        waited += GRANT_POLL_S
    print_fn("\r\033[K", end="", flush=True)
    return False


def resolve_denied_login(cookies_browser: str, print_fn: Callable[..., None] = print) -> tuple[str | None, Path | None]:
    """浏览器登录态被 TCC 拦后的引导分流:返回 (浏览器名, cookie文件) 至多一个生效。

    扫码(推荐)→ bililogin 流程落自有 cookie 文件;打开系统设置 → 深链直达
    FDA 面板并轮询授权,生效即沿用浏览器登录态;跳过/取消/超时/非交互 → 匿名。
    """
    if not is_macos() or not sys.stdin.isatty():
        return None, None
    app = terminal_app_name()
    choice = _pop_dialog(app)
    if choice == CHOICE_SCAN:
        try:
            return None, run_login(load_settings().home)
        except QRLoginError as e:
            print_fn(f"✗ {e}")
            return None, None
    if choice == CHOICE_SETTINGS:
        subprocess.run(["open", FDA_PANE_URL], check=False)
        if wait_for_grant(cookies_browser, print_fn):
            return cookies_browser, None
        print_fn(f"未检测到授权生效;若开关已打开,完全退出重开 {app} 后重跑同一命令")
        return None, None
    return None, None
