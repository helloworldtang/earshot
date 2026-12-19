"""macOS 隐私权限引导:浏览器 cookie 库被 TCC 拦截时的弹框分流 + 授权等待。

macOS 对浏览器数据目录有 TCC 保护,终端无「完全磁盘访问权限」时 yt-dlp 连
Cookies 文件枚举都被拒。系统不允许程序给自己授权(SIP 保护 TCC 库),但可以
把体验做到一键到位:原生弹框讲清选项 → 深链直达设置面板 → 轮询授权自动续
(Raycast/备份类工具同款结构)。扫码登录(bililogin)是免权限主路线,本模块
服务愿意继续用浏览器登录态的用户。
"""

from __future__ import annotations

import select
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
    msg = f"读取浏览器登录态需要给「{app}」开启完全磁盘访问权限。推荐扫码登录:免系统权限,手机 B站 App 扫一下即可。"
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
    home: Path | None = None,
) -> bool:
    """等用户在设置面板打开开关。返回 True=授权已生效,False=超时仍读不到。

    两条腿走路:①周期轮询——部分系统版本授权对运行中进程即时生效,能自动续;
    ②交互终端监听回车——用户回车立即重查;查不到时明说「本进程读不到,
    需完全退出重开终端」(实测 macOS 27.2.1 上授权对已运行进程不刷新,
    重开是唯一出路,不能让用户对着倒计时干等)。
    """
    if not browser_data_dirs(browser):
        return False  # 未知浏览器无法探测,不空等
    interactive = sys.stdin.isatty()
    waited = 0.0
    restart_hinted = False
    while waited < GRANT_WAIT_S:
        if browser_granted(browser, home):
            print_fn("\r\033[K  ✓ 授权生效", flush=True)
            return True
        remaining = int(GRANT_WAIT_S - waited)
        print_fn(f"\r→ 等待授权…({remaining}s,回车=立即重查;若开完开关仍倒计时,需重开终端)", end="", flush=True)
        if interactive:
            try:
                readable, _, _ = select.select([sys.stdin], [], [], GRANT_POLL_S)
            except (OSError, ValueError, TypeError):
                readable = None  # 特殊 stdin(无 fileno)不可 select,退化为纯轮询
            if readable:
                sys.stdin.readline()  # 吃掉回车行
                if browser_granted(browser, home):
                    print_fn("\r\033[K  ✓ 授权生效", flush=True)
                    return True
                if not restart_hinted:
                    print_fn(
                        "\r\033[K  ⚠ 本进程仍读不到:macOS 对已运行的终端不刷新授权——"
                        f"完全退出重开 {terminal_app_name()}(Cmd-Q)后重跑同一条命令即可通过;"
                        "或改扫码登录(免权限,弹框第一项 / earshot bililogin)",
                        flush=True,
                    )
                    restart_hinted = True
        else:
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
