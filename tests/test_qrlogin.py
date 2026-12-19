"""qrlogin 单测:set-cookie 解析/Netscape 落盘/扫码流程(MockTransport,无真网络)。"""

import http.cookiejar
from pathlib import Path
from typing import Any

import httpx
import pytest

from earshot.qrlogin import (
    QRLoginError,
    _cookies_from_url,
    _parse_set_cookie,
    cookie_path,
    poll_status,
    run_login,
    validate_cookie_file,
    write_netscape,
)

SET_COOKIES = [
    "SESSDATA=abc%2Cdef; Path=/; Domain=.bilibili.com; Expires=Wed, 20 Jan 2027 08:00:00 GMT; Secure",
    "bili_jct=token123; Path=/; Domain=.bilibili.com",
    "DedeUserID=12345; Path=/; Domain=.bilibili.com",
]


def test_parse_set_cookie_preserves_encoded_value() -> None:
    cookies = _parse_set_cookie(SET_COOKIES)
    by_name = {c["name"]: c for c in cookies}
    assert by_name["SESSDATA"]["value"] == "abc%2Cdef"  # %2C 逐字保留,不 decode
    assert by_name["SESSDATA"]["domain"] == ".bilibili.com"
    assert by_name["SESSDATA"]["expires"].startswith("Wed")
    assert by_name["bili_jct"]["expires"] == ""  # 无 Expires 的给空串(落盘时折算 0)


def test_cookies_from_url_keeps_raw_encoding() -> None:
    url = "https://passport.bilibili.com/x?SESSDATA=a%2Cb&DedeUserID=1&gourl=x"
    cookies = _cookies_from_url(url)
    vals = {c["name"]: c["value"] for c in cookies}
    assert vals["SESSDATA"] == "a%2Cb"  # 不 decode
    assert "gourl" not in vals  # 白名单之外的参数不收


def test_write_netscape_roundtrip(tmp_path: Path) -> None:
    cookies = _parse_set_cookie(SET_COOKIES)
    path = tmp_path / "cookies.txt"
    write_netscape(path, cookies)
    validate_cookie_file(path)  # 标准库能读回(= yt-dlp 可吃的格式)
    jar = http.cookiejar.MozillaCookieJar(str(path))
    jar.load(ignore_discard=True, ignore_expires=True)
    values = {c.name: c.value for c in jar}
    assert values["SESSDATA"] == "abc%2Cdef"
    assert values["DedeUserID"] == "12345"


def test_poll_status_mapping() -> None:
    assert poll_status(86101).startswith("等待扫码")
    assert poll_status(86090).startswith("已扫码")
    assert "过期" in poll_status(86038)
    assert poll_status(99999)  # 未知码也有话术,流程不断


def _mock_client(poll_codes: list[int], with_cookies: bool) -> httpx.Client:
    """替身 passport 端点:generate 固定应答,poll 按 poll_codes 序列推进(0=成功)。

    poll 应答按新版 wire 契约:顶层 code=0(请求成功),扫码状态在 data.code。
    """
    calls = {"poll": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/x/passport-login/web/qrcode/generate":
            return httpx.Response(
                200,
                json={"code": 0, "data": {"qrcode_key": "k1", "url": "https://account.bilibili.com/scan?q=k1"}},
            )
        idx = min(calls["poll"], len(poll_codes) - 1)
        code = poll_codes[idx]
        calls["poll"] += 1
        if code == 0:
            headers: list[tuple[str, str]] = [("set-cookie", h) for h in SET_COOKIES] if with_cookies else []
            data: dict[str, Any] = {
                "code": 0,
                "url": "https://passport.bilibili.com/x?SESSDATA=a%2Cb&DedeUserID=1",
            }
            return httpx.Response(200, headers=headers, json={"code": 0, "data": data})
        return httpx.Response(200, json={"code": 0, "data": {"code": code, "message": "pending"}})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_poll_accepts_legacy_flat_code(tmp_path: Path) -> None:
    # 旧版端点契约:状态直接在顶层 code(无 data.code),也要能读
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/x/passport-login/web/qrcode/generate":
            return httpx.Response(
                200,
                json={"code": 0, "data": {"qrcode_key": "k1", "url": "https://x/scan"}},
            )
        return httpx.Response(200, json={"code": 86038, "data": {}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(QRLoginError, match="过期"):
        run_login(tmp_path, sleep=lambda _s: None, client=client)


def test_run_login_success_writes_cookie_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = run_login(tmp_path, sleep=lambda _s: None, client=_mock_client([86101, 86090, 0], with_cookies=True))
    assert path == cookie_path(tmp_path)
    assert path.is_file()
    assert "SESSDATA" in path.read_text(encoding="utf-8")
    out = capsys.readouterr().out
    assert "已扫码" in out and "扫码成功" in out  # 状态流转与成功均可见


def test_run_login_falls_back_to_url_cookies(tmp_path: Path) -> None:
    # set-cookie 被代理剥掉时,从 data.url 查询参数兜底还原
    path = run_login(tmp_path, sleep=lambda _s: None, client=_mock_client([0], with_cookies=False))
    assert "SESSDATA" in path.read_text(encoding="utf-8")


def test_run_login_expired_raises(tmp_path: Path) -> None:
    with pytest.raises(QRLoginError, match="过期"):
        run_login(tmp_path, sleep=lambda _s: None, client=_mock_client([86101, 86038], with_cookies=False))
