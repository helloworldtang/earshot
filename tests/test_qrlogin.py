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
                "refresh_token": "rt_seed",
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


# ---------- 登录态滚动续期(cookie refresh) ----------


def test_correspond_path_shape() -> None:
    import time as _time

    from earshot.qrlogin import _correspond_path

    cp = _correspond_path(int(_time.time() * 1000))
    assert len(cp) == 256 and all(c in "0123456789abcdef" for c in cp)  # 1024-bit RSA → 128 字节 → 256 hex
    assert cp != _correspond_path(int(_time.time() * 1000))  # OAEP 随机填充,非确定性


def test_cookie_pairs_roundtrip(tmp_path: Path) -> None:
    from earshot.qrlogin import _cookie_pairs

    path = tmp_path / "c.txt"
    write_netscape(path, _parse_set_cookie(SET_COOKIES))
    pairs = _cookie_pairs(path)
    assert pairs["SESSDATA"] == "abc%2Cdef" and pairs["bili_jct"] == "token123"


def test_run_login_persists_refresh_token(tmp_path: Path) -> None:
    import json

    run_login(tmp_path, sleep=lambda _s: None, client=_mock_client([0], with_cookies=True))
    meta = json.loads((tmp_path / "cookies-bilibili.meta.json").read_text(encoding="utf-8"))
    assert meta["refresh_token"] == "rt_seed"  # 滚动续期的种子凭证已落 sidecar


def _refresh_client(captured: dict[str, object]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/x/passport-login/web/cookie/info":
            return httpx.Response(200, json={"code": 0, "data": {"refresh": True, "timestamp": 1684466082562}})
        if path.startswith("/correspond/1/"):
            captured["cp_len"] = len(path.rsplit("/", 1)[-1])
            return httpx.Response(200, text='<html><div id="1-name">csrf123</div></html>')
        if path == "/x/passport-login/web/cookie/refresh":
            captured["refresh_form"] = request.read().decode()
            headers = [
                (
                    "set-cookie",
                    "SESSDATA=new%2Csess; Path=/; Domain=.bilibili.com; Expires=Wed, 20 Jan 2027 08:00:00 GMT",
                ),
                ("set-cookie", "bili_jct=newjct; Path=/; Domain=.bilibili.com"),
            ]
            return httpx.Response(
                200, headers=headers, json={"code": 0, "data": {"status": 0, "refresh_token": "rt_new"}}
            )
        if path == "/x/passport-login/web/confirm/refresh":
            captured["confirm_form"] = request.read().decode()
            return httpx.Response(200, json={"code": 0})
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler))


def _seed_login_state(tmp_path: Path) -> None:
    from earshot.qrlogin import _save_refresh_token

    write_netscape(cookie_path(tmp_path), _parse_set_cookie(SET_COOKIES))
    _save_refresh_token(tmp_path, "rt_old")


def test_refresh_dance_rotates_credentials(tmp_path: Path) -> None:
    import urllib.parse

    from earshot.qrlogin import _cookie_pairs, _load_refresh_token, refresh_cookie_file

    _seed_login_state(tmp_path)
    captured: dict[str, object] = {}
    ok = refresh_cookie_file(tmp_path, print_fn=lambda *a, **k: None, client=_refresh_client(captured))
    assert ok
    assert _cookie_pairs(cookie_path(tmp_path))["SESSDATA"] == "new%2Csess"  # 新 cookie 已落盘
    assert _load_refresh_token(tmp_path) == "rt_new"  # 种子凭证已换新
    refresh_form = urllib.parse.parse_qs(str(captured["refresh_form"]))
    assert refresh_form["refresh_csrf"] == ["csrf123"] and refresh_form["source"] == ["main_web"]
    assert refresh_form["refresh_token"] == ["rt_old"]  # 刷新用旧 token
    confirm_form = urllib.parse.parse_qs(str(captured["confirm_form"]))
    assert confirm_form["csrf"] == ["newjct"] and confirm_form["refresh_token"] == ["rt_old"]  # 确认兑换:新csrf+旧token
    assert captured["cp_len"] == 256


def test_refresh_noop_when_healthy(tmp_path: Path) -> None:
    from earshot.qrlogin import refresh_cookie_file

    _seed_login_state(tmp_path)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={"code": 0, "data": {"refresh": False, "timestamp": 1}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert refresh_cookie_file(tmp_path, print_fn=lambda *a, **k: None, client=client)
    assert calls["n"] == 1  # 健康未临期:只发一次检查请求


def test_refresh_fail_open_offline(tmp_path: Path) -> None:
    from earshot.qrlogin import refresh_cookie_file

    _seed_login_state(tmp_path)

    def raiser(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    client = httpx.Client(transport=httpx.MockTransport(raiser))
    assert not refresh_cookie_file(tmp_path, print_fn=lambda *a, **k: None, client=client)  # 离线静默返回 False
