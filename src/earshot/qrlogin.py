"""B站扫码登录:终端直出二维码,手机 B站 App 扫码确认 → cookie 落自有文件。

浏览器 cookie 路线(--cookies-from-browser)在 macOS 新版被 TCC 拦(Chrome 数据
目录受系统隐私保护,须给终端开「完全磁盘访问权限」,普通用户不可操作),本模块是
免权限替代:登录态由 earshot 自持(``~/.earshot/cookies-bilibili.txt``,Netscape
格式),video/ocr 喂给 yt-dlp 的 cookiefile,不碰任何浏览器数据目录。
"""

from __future__ import annotations

import http.cookies
import re
import time
from collections.abc import Callable
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx

from earshot import ua_headers

PASSPORT_BASE = "https://passport.bilibili.com"
GENERATE_PATH = "/x/passport-login/web/qrcode/generate"
POLL_PATH = "/x/passport-login/web/qrcode/poll"
COOKIE_INFO_PATH = "/x/passport-login/web/cookie/info"  # 检查是否该刷新
COOKIE_REFRESH_PATH = "/x/passport-login/web/cookie/refresh"  # 刷新(滚动续期)
COOKIE_CONFIRM_PATH = "/x/passport-login/web/confirm/refresh"  # 确认兑换(旧 refresh_token 失效)
CORRESPOND_URL = "https://www.bilibili.com/correspond/1/"  # 拼 correspondPath
COOKIE_FILENAME = "cookies-bilibili.txt"
COOKIE_META_FILENAME = "cookies-bilibili.meta.json"  # refresh_token sidecar(滚动续期用)
POLL_INTERVAL_S = 2.0
QR_TTL_S = 180.0  # B站二维码有效期约 3 分钟

# CorrespondPath 用的固定 RSA 公钥(JWK),社区逆向自官方 wasm,见 bilibili-API-collect cookie_refresh.md
# base64url 串不能断行,豁免行长限制
_RSA_JWK_N = (  # noqa: E501
    "y4HdjgJHBlbaBN04VERG4qNBIFHP6a3GozCl75AihQloSWCXC5HDNgyinEnhaQ_4-gaMud_GF50elYXLlCToR9se9Z8z433U3KjM-3Yx7ptKkmQNAMggQwAVKgq3zYAoidNEWuxpkY_mAitTSRLnsJW-NCTa0bqBFF6Wm1MxgfE"
)
_RSA_JWK_E = "AQAB"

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


def _meta_path(home: Path) -> Path:
    """refresh_token sidecar 落点(Netscape 文件装不下这个非 cookie 凭证)。"""
    return home / COOKIE_META_FILENAME


def _save_refresh_token(home: Path, token: str) -> None:
    import json  # noqa: PLC0415

    _meta_path(home).write_text(json.dumps({"refresh_token": token}) + "\n", encoding="utf-8")


def _load_refresh_token(home: Path) -> str:
    import json  # noqa: PLC0415

    try:
        data = json.loads(_meta_path(home).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    token = data.get("refresh_token") if isinstance(data, dict) else None
    return token if isinstance(token, str) else ""


def _cookie_pairs(path: Path) -> dict[str, str]:
    """读回 Netscape cookie 文件为 name→value(SESSDATA/bili_jct 取用)。"""
    pairs: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) == 7:
            pairs[parts[5]] = parts[6]
    return pairs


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
            rt = str(data.get("refresh_token") or "")
            if rt:  # 滚动续期的种子凭证,丢了就只能重扫
                _save_refresh_token(home, rt)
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


def _correspond_path(ts_ms: int) -> str:
    """CorrespondPath:RSA-OAEP(SHA-256) 加密 refresh_<毫秒时间戳>,小写 base16。

    算法逆向自官方 wasm(社区维护的 bilibili-API-collect cookie_refresh.md),
    公钥为 B站 固定 JWK。
    """
    import base64  # noqa: PLC0415

    from cryptography.hazmat.primitives import hashes  # noqa: PLC0415
    from cryptography.hazmat.primitives.asymmetric import padding, rsa  # noqa: PLC0415

    pad = "=" * (-len(_RSA_JWK_N) % 4)
    n = int.from_bytes(base64.urlsafe_b64decode(_RSA_JWK_N + pad), "big")
    e = int.from_bytes(base64.urlsafe_b64decode(_RSA_JWK_E + "=" * (-len(_RSA_JWK_E) % 4)), "big")
    pub = rsa.RSAPublicNumbers(e, n).public_key()
    encrypted = pub.encrypt(
        f"refresh_{ts_ms}".encode(),
        padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
    )
    return encrypted.hex()


def refresh_cookie_file(
    home: Path,
    print_fn: Callable[..., None] = print,
    client: httpx.Client | None = None,
) -> bool:
    """登录态滚动续期(SESSDATA 有效期约 30 天,官方刷新接口可无限滚动)。

    只在 B站 说该刷(refresh=true,临近过期)时才走完整兑换流:correspondPath →
    refresh_csrf → 刷新 → 确认。返回 True = cookie 文件当前健康(健康或刚续期),
    False = 缺凭证/流程失败(调用方沿用现状,重扫由指引兜底)。全程 fail-open:
    网络异常静默吞掉,不阻塞主任务。
    """
    path = cookie_path(home)
    if not path.is_file():
        return False
    pairs = _cookie_pairs(path)
    sessdata, bili_jct = pairs.get("SESSDATA"), pairs.get("bili_jct")
    refresh_token = _load_refresh_token(home)
    if not (sessdata and bili_jct and refresh_token):
        return False
    own_client = client or httpx.Client(headers=ua_headers(), timeout=8.0)
    auth = {"SESSDATA": sessdata, "bili_jct": bili_jct}
    try:
        check = own_client.get(PASSPORT_BASE + COOKIE_INFO_PATH, params={"csrf": bili_jct}, cookies=auth).json()
        if check.get("code") != 0:
            return False
        info = check.get("data") or {}
        if not info.get("refresh"):
            return True  # 健康且未临期,不用动
        cp = _correspond_path(int(info.get("timestamp") or 0))
        html = own_client.get(CORRESPOND_URL + cp, cookies=auth).text
        m = re.search(r'id="1-name">([^<]+)', html)
        if not m:
            return False
        refresh_csrf = m.group(1).strip()
        r2 = own_client.post(
            PASSPORT_BASE + COOKIE_REFRESH_PATH,
            data={
                "csrf": bili_jct,
                "refresh_csrf": refresh_csrf,
                "source": "main_web",
                "refresh_token": refresh_token,
            },
            cookies=auth,
        )
        body = r2.json()
        if body.get("code") != 0:
            print_fn(f"⚠ 登录态续期失败({body.get('message')}),沿用现有 cookie(失效时重扫 earshot bililogin)")
            return False
        new_cookies = _parse_set_cookie(r2.headers.get_list("set-cookie"))
        if not new_cookies:
            return False
        write_netscape(path, new_cookies)
        validate_cookie_file(path)
        new_rt = str((body.get("data") or {}).get("refresh_token") or "")
        if new_rt:
            _save_refresh_token(home, new_rt)
        new_pairs = {c["name"]: c["value"] for c in new_cookies}
        own_client.post(  # 确认兑换:旧 refresh_token 失效;失败不影响新 cookie 已生效
            PASSPORT_BASE + COOKIE_CONFIRM_PATH,
            data={"csrf": new_pairs.get("bili_jct", ""), "refresh_token": refresh_token},
            cookies=new_pairs,
        )
        print_fn("→ 登录态已滚动续期")
        return True
    except Exception:  # noqa: BLE001 网络离线/风控:fail-open,不阻塞主任务
        return False
