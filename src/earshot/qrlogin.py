"""B站扫码登录:终端直出二维码,手机 B站 App 扫码确认 → cookie 落自有文件。

浏览器 cookie 路线(--cookies-from-browser)在 macOS 新版被 TCC 拦(Chrome 数据
目录受系统隐私保护,须给终端开「完全磁盘访问权限」,普通用户不可操作),本模块是
免权限替代:登录态由 earshot 自持(``~/.earshot/cookies-bilibili.txt``,Netscape
格式),video/ocr 喂给 yt-dlp 的 cookiefile,不碰任何浏览器数据目录。
"""

from __future__ import annotations

import http.cookies
import time
from collections.abc import Callable
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx

from earshot import ua_headers

PASSPORT_BASE = "https://passport.bilibili.com"
GENERATE_PATH = "/x/passport-login/web/qrcode/generate"
POLL_PATH = "/x/passport-login/web/qrcode/poll"
COOKIE_FILENAME = "cookies-bilibili.txt"
POLL_INTERVAL_S = 2.0
QR_TTL_S = 180.0  # B站二维码有效期约 3 分钟

# poll code → 用户可读状态(文档化的四个之外视为继续等)
_POLL_STATUS = {
    86101: "等待扫码…",
    86090: "已扫码,请在手机上确认…",
    86038: "二维码已过期",
}
# data.url 兜底还原时只认这几枚(拉字幕够用,杂 cookie 不收)
_KEEP_COOKIES = ("SESSDATA", "bili_jct", "DedeUserID", "buvid3")


class QRLoginError(RuntimeError):
    """扫码登录失败(网络/过期/超时)。"""


def cookie_path(home: Path) -> Path:
    """登录态 cookie 文件落点(``~/.earshot/cookies-bilibili.txt``)。"""
    return home / COOKIE_FILENAME


def poll_status(code: int) -> str:
    """B站 poll code → 用户可读状态(未知 code 给通用等待话术)。"""
    return _POLL_STATUS.get(code, "等待中…")


def _parse_set_cookie(headers: list[str]) -> list[dict[str, str]]:
    """set-cookie 头列表 → cookie 字典列表,值逐字保留。

    值必须保持原样(SESSDATA 里的 %2C 是线上形态,解码后投递可能被 B站拒)。
    """
    out: list[dict[str, str]] = []
    for header in headers:
        jar = http.cookies.SimpleCookie()
        jar.load(header)
        for morsel in jar.values():
            out.append(
                {
                    "name": morsel.key,
                    "value": morsel.value,
                    "domain": morsel["domain"] or ".bilibili.com",
                    "path": morsel["path"] or "/",
                    "expires": morsel["expires"] or "",
                }
            )
    return out


def _cookies_from_url(url: str) -> list[dict[str, str]]:
    """data.url 查询参数还原 cookie(不做 URL decode,保持线上编码形态)。

    兜底路径:个别代理会把 set-cookie 剥掉,只剩 data.url 里拼好的 cookie 参数。
    """
    query = url.split("?", 1)[-1]
    out: list[dict[str, str]] = []
    for part in query.split("&"):
        name, sep, value = part.partition("=")
        if sep and name in _KEEP_COOKIES:
            out.append({"name": name, "value": value, "domain": ".bilibili.com", "path": "/", "expires": ""})
    return out


def _expires_ts(expires: str) -> str:
    """Expires 头(RFC 1123)→ Unix 秒串;解析不了给 0(会话 cookie)。"""
    if not expires:
        return "0"
    try:
        return str(int(parsedate_to_datetime(expires).timestamp()))
    except (TypeError, ValueError):
        return "0"


def write_netscape(path: Path, cookies: list[dict[str, str]]) -> None:
    """cookie 字典列表 → Netscape cookies.txt(yt-dlp cookiefile 直接可吃)。"""
    lines = ["# Netscape HTTP Cookie File", ""]
    for c in cookies:
        lines.append(
            "\t".join(
                [
                    c.get("domain") or ".bilibili.com",
                    "TRUE",
                    c.get("path") or "/",
                    "FALSE",
                    _expires_ts(c.get("expires") or ""),
                    c["name"],
                    c["value"],
                ]
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_cookie_file(path: Path) -> None:
    """写盘后自检:标准库 MozillaCookieJar 能读回才算数(坏文件早失败)。"""
    import http.cookiejar  # noqa: PLC0415 与写方同模块域,读回校验用

    jar = http.cookiejar.MozillaCookieJar(str(path))
    jar.load(ignore_discard=True, ignore_expires=True)


def _render_qr(url: str) -> None:
    """终端渲染二维码(Unicode 块字符;iTerm/Terminal/Warp 均可扫)。"""
    import qrcode  # type: ignore[import-untyped] # noqa: PLC0415 延迟导入:bililogin 才加载

    qr = qrcode.QRCode(border=2)
    qr.add_data(url)
    qr.make(fit=True)
    qr.print_ascii(invert=True)


def run_login(
    home: Path,
    sleep: Callable[[float], None] = time.sleep,
    client: httpx.Client | None = None,
) -> Path:
    """生成二维码 → 轮询 → cookie 落盘,返回文件路径。

    Args:
        home: earshot 数据目录。
        sleep: 等待函数(测试注入)。
        client: httpx 客户端(测试注入 MockTransport)。

    Raises:
        QRLoginError: 生成失败/过期/超时/响应异常。
    """
    own_client = client or httpx.Client(headers=ua_headers(), timeout=15.0)
    gen = own_client.get(PASSPORT_BASE + GENERATE_PATH).json()
    if gen.get("code") != 0:
        msg = f"生成二维码失败: {gen.get('message')}"
        raise QRLoginError(msg)
    key = str(gen["data"]["qrcode_key"])
    qr_url = str(gen["data"]["url"])
    print("用手机 B站 App 扫码(右上角 + → 扫一扫,对准下方二维码):")
    _render_qr(qr_url)

    deadline = time.monotonic() + QR_TTL_S
    last_status = ""
    while time.monotonic() < deadline:
        resp = own_client.get(PASSPORT_BASE + POLL_PATH, params={"qrcode_key": key})
        body = resp.json()
        data = body.get("data") or {}
        # 新版端点:顶层 code=0 只代表请求成功,扫码状态在 data.code(86101/86090/86038/0);
        # 旧版端点把状态直接放顶层。取 data.code 优先,缺省回落顶层,两代契约通吃。
        raw = data.get("code", body.get("code"))
        code = -1 if raw is None else int(raw)
        if code == 0:
            cookies = _parse_set_cookie(resp.headers.get_list("set-cookie")) or _cookies_from_url(
                str((body.get("data") or {}).get("url") or "")
            )
            if not cookies:
                msg = "登录成功但未取到 cookie(响应缺 set-cookie)"
                raise QRLoginError(msg)
            path = cookie_path(home)
            write_netscape(path, cookies)
            validate_cookie_file(path)
            print("\r\033[K  ✓ 扫码成功", flush=True)
            return path
        status = poll_status(code)
        if status != last_status:  # 状态变化才重绘,不刷屏
            print(f"\r  {status}", end="", flush=True)
            last_status = status
        if code == 86038:
            print()
            msg = "二维码已过期,重跑 earshot bililogin 换一张"
            raise QRLoginError(msg)
        sleep(POLL_INTERVAL_S)
    print()
    msg = "等待超时,重跑 earshot bililogin 重试"
    raise QRLoginError(msg)
