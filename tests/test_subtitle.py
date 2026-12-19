"""subtitle 模块单测:bcc/srt 解析 + 字幕轨选择(纯函数,无网络)+ fetch 登录态降级(替身 yt-dlp)。"""

import sys
from types import ModuleType
from typing import Any

import pytest

from earshot.subtitle import (
    SubtitleError,
    _Track,
    choose_subtitle,
    fetch_video_note,
    parse_subtitle,
)
from earshot.transcribe import Segment

BCC = """{"body": [
    {"from": 0.0, "to": 2.5, "content": "知识飞轮的核心是复利回路"},
    {"from": 2.6, "to": 5.0, "content": "每次存入都会抽取实体和关系"},
    {"from": 5.1, "to": 6.0, "content": ""}
]}"""

SRT = """1
00:00:01,000 --> 00:00:03,500
第一句

2
00:00:04,000 --> 00:00:06,000
第二句
"""


def test_parse_bcc_drops_empty() -> None:
    segments = parse_subtitle(BCC, "bcc")
    assert [s.text for s in segments] == ["知识飞轮的核心是复利回路", "每次存入都会抽取实体和关系"]
    assert segments[0].start_s == 0.0
    assert segments[1].end_s == 5.0


def test_parse_srt_timestamps_and_text() -> None:
    segments = parse_subtitle(SRT, "srt")
    assert [s.text for s in segments] == ["第一句", "第二句"]
    assert segments[0].start_s == 1.0 and segments[0].end_s == 3.5
    assert segments[1].start_s == 4.0


def test_parse_srt_handles_vtt_dots() -> None:
    vtt = SRT.replace(",", ".")
    segments = parse_subtitle(vtt, "vtt")
    assert len(segments) == 2


def test_choose_prefers_manual_over_ai() -> None:
    tracks = [
        _Track(lang="ai-zh", ext="bcc", url="https://x/ai.bcc"),
        _Track(lang="zh-CN", ext="srt", url="https://x/manual.srt"),
    ]
    assert choose_subtitle(tracks) == _Track("zh-CN", "srt", "https://x/manual.srt")


def test_choose_prefers_bcc_ext_within_lang() -> None:
    tracks = [
        _Track(lang="ai-zh", ext="srt", url="https://x/a.srt"),
        _Track(lang="ai-zh", ext="bcc", url="https://x/b.bcc"),
    ]
    assert choose_subtitle(tracks) == _Track("ai-zh", "bcc", "https://x/b.bcc")


def test_choose_accepts_inline_data_track() -> None:
    # yt-dlp 对B站 ai-zh 已下载转为内联 data(url 为空)
    track = _Track(lang="ai-zh", ext="srt", data="1\n00:00:01,000 --> 00:00:02,000\n你好\n")
    assert choose_subtitle([track]) == track


def test_choose_returns_none_when_no_parsable() -> None:
    assert choose_subtitle([_Track(lang="en", ext="vtt", url="https://x/v.vtt")]) is None
    assert choose_subtitle([]) is None


def test_segment_dataclass_smoke() -> None:
    seg = Segment(start_s=0, end_s=1, text="t")
    assert (seg.start_s, seg.end_s, seg.text) == (0, 1, "t")


# ---------- fetch_video_note:cookie 库读不到时的匿名降级 ----------

_VIDEO_INFO: dict[str, Any] = {
    "title": "测试视频",
    "uploader": "UP主",
    "duration": 6.0,
    "subtitles": {"zh-CN": [{"ext": "srt", "url": "", "data": SRT}]},
    "automatic_captions": {},
    "chapters": [],
}


def _install_yt_dlp_stub(
    monkeypatch: pytest.MonkeyPatch,
    anonymous_ok: bool = True,
    cookie_error: bool = True,
    cookie_fail_times: int | None = None,
) -> list[dict[str, Any]]:
    """替身 yt_dlp 模块:带登录态按 cookie_error 报错(可限次数),匿名按 anonymous_ok 决定成败。"""
    calls: list[dict[str, Any]] = []
    cookie_fail_count = 0

    class _StubYDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            self.opts = opts

        def extract_info(self, url: str, download: bool = False) -> dict[str, Any]:
            nonlocal cookie_fail_count
            calls.append(dict(self.opts))
            if "cookiesfrombrowser" in self.opts or "cookiefile" in self.opts:
                if cookie_error and (cookie_fail_times is None or cookie_fail_count < cookie_fail_times):
                    cookie_fail_count += 1
                    raise RuntimeError('ERROR: could not find chrome cookies database in "/x"')
                if cookie_error:
                    return dict(_VIDEO_INFO)  # 限次耗尽 = 授权已生效,放行
                raise RuntimeError("Unsupported URL")
            if not anonymous_ok:
                raise RuntimeError("network unreachable")
            return dict(_VIDEO_INFO)

    stub = ModuleType("yt_dlp")
    stub.YoutubeDL = _StubYDL  # type: ignore[attr-defined] # 动态属性:替身模块不受类型约束
    monkeypatch.setitem(sys.modules, "yt_dlp", stub)
    return calls


def test_fetch_cookie_db_unreadable_falls_back_to_anonymous(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = _install_yt_dlp_stub(monkeypatch, anonymous_ok=True)
    meta, segments = fetch_video_note("https://x/v", "chrome")
    assert [s.text for s in segments] == ["第一句", "第二句"]
    assert meta.subtitle_lang == "zh-CN"
    assert len(calls) == 2
    assert "cookiesfrombrowser" in calls[0] and "cookiesfrombrowser" not in calls[1]
    out = capsys.readouterr().out
    assert "匿名拉取" in out and "earshot bililogin" in out  # 非交互不弹框,指引指向免权限路线


def test_fetch_cookie_error_and_anonymous_also_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_yt_dlp_stub(monkeypatch, anonymous_ok=False)
    with pytest.raises(SubtitleError, match="重试同样失败"):
        fetch_video_note("https://x/v", "chrome")


def test_fetch_non_cookie_error_no_anonymous_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install_yt_dlp_stub(monkeypatch, cookie_error=False)
    with pytest.raises(SubtitleError, match="yt-dlp 提取失败"):
        fetch_video_note("https://x/v", "chrome")
    assert len(calls) == 1  # 非 cookie 类失败(如链接不支持)重试匿名无意义,不重试


def test_fetch_cookie_file_used_then_falls_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = _install_yt_dlp_stub(monkeypatch, anonymous_ok=True)
    f = tmp_path / "cookies-bilibili.txt"
    f.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    meta, segments = fetch_video_note("https://x/v", None, cookies_file=f)
    assert [s.text for s in segments] == ["第一句", "第二句"]
    assert "cookiefile" in calls[0] and len(calls) == 2  # 文件读不到 → 匿名重试
    out = capsys.readouterr().out
    assert "earshot bililogin" in out  # 指引指向重扫,而非系统权限


def test_fetch_denied_login_grant_retries_with_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    """弹框授权生效后:重试继续带浏览器登录态,而不是降级匿名。"""
    calls = _install_yt_dlp_stub(monkeypatch, cookie_fail_times=1)
    monkeypatch.setattr("earshot.subtitle.resolve_denied_login", lambda _b: ("chrome", None))
    meta, segments = fetch_video_note("https://x/v", "chrome")
    assert [s.text for s in segments] == ["第一句", "第二句"]
    assert len(calls) == 2
    assert calls[0]["cookiesfrombrowser"] == ("chrome",)
    assert calls[1]["cookiesfrombrowser"] == ("chrome",)  # 必须元组;裸字符串会被 yt-dlp 按字符拆参(6 字母=6 参数)
