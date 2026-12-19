"""交互向导单测:非 tty 的回退行为与裸 earshot 入口。"""

from datetime import datetime
from pathlib import Path

import pytest

from earshot import cli
from earshot.compose import NoteMeta
from earshot.config import Settings
from earshot.transcribe import Segment


def _settings() -> Settings:
    return Settings(
        home=Path("/tmp/earshot-test"),
        model_root=Path("/tmp/earshot-test/models"),
        exomind_base_url="https://api.example.com",
        exomind_api_key="",
    )


@pytest.fixture()
def non_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)


def test_bare_earshot_non_tty_prints_help_and_fails(non_tty, capsys) -> None:  # type: ignore[no-untyped-def]
    rc = cli.main([])
    out = capsys.readouterr().out
    assert rc == 1
    assert "listen" in out  # 打印了用法


def test_video_without_url_non_tty_errors(non_tty, capsys) -> None:  # type: ignore[no-untyped-def]
    args = cli.build_parser().parse_args(["video"])
    rc = cli.cmd_video(args, _settings())
    assert rc == 1
    assert "缺少视频链接" in capsys.readouterr().out


def test_audio_without_file_non_tty_errors(non_tty, capsys) -> None:  # type: ignore[no-untyped-def]
    args = cli.build_parser().parse_args(["audio"])
    rc = cli.cmd_audio(args, _settings())
    assert rc == 1
    assert "缺少文件路径" in capsys.readouterr().out


def test_ocr_without_target_non_tty_errors(non_tty, capsys) -> None:  # type: ignore[no-untyped-def]
    args = cli.build_parser().parse_args(["ocr"])
    rc = cli.cmd_ocr(args, _settings())
    assert rc == 1
    assert "缺少视频路径或链接" in capsys.readouterr().out


def test_ocr_local_file_missing_fails(capsys) -> None:  # type: ignore[no-untyped-def]
    args = cli.build_parser().parse_args(["ocr", "/nonexistent/video.mp4"])
    rc = cli.cmd_ocr(args, _settings())
    assert rc == 1
    assert "文件不存在" in capsys.readouterr().out


def test_positionals_still_accept_args() -> None:
    parser = cli.build_parser()
    a = parser.parse_args(["video", "https://x"])
    assert a.url == "https://x" and a.cookies_from_browser is None
    b = parser.parse_args(["audio", "/tmp/a.mp4"])
    assert b.file == Path("/tmp/a.mp4")
    c = parser.parse_args(["ocr", "https://x", "--fps", "0.5", "--region", "full"])
    assert c.path_or_url == "https://x" and c.fps == 0.5 and c.region == "full" and c.min_score == 0.55


def test_clipboard_text_returns_str_without_crash() -> None:
    out = cli._clipboard_text()
    assert isinstance(out, str)


def test_short_url_strips_tracking_and_truncates() -> None:
    long_q = "https://www.bilibili.com/video/BV16qpF64E6V/?trackid=web_pegasus_0.router-2479516&spm_id_from=333.1007"
    assert cli._short_url(long_q) == "https://www.bilibili.com/video/BV16qpF64E6V/"
    assert cli._short_url("https://" + "a" * 100).endswith("…")
    assert len(cli._short_url("https://" + "a" * 100)) == 61


def test_video_no_subtitle_tracks_hints_ocr(monkeypatch: pytest.MonkeyPatch, capsys) -> None:  # type: ignore[no-untyped-def]
    """字幕轨 0 条(硬字幕)时不能空手而归:给出可执行的 ocr 改走指引。"""
    from earshot.subtitle import VideoMeta

    meta = VideoMeta(title="硬字幕视频", uploader="u", duration_s=1.0, url="https://b23.tv/x", subtitle_lang="")
    monkeypatch.setattr(cli, "fetch_video_note", lambda _url, _cookies, _file: (meta, []))
    args = cli.build_parser().parse_args(["video", "https://b23.tv/x", "-y"])
    rc = cli.cmd_video(args, _settings())
    out = capsys.readouterr().out
    assert rc == cli.EXIT_NO_CONTENT
    assert "earshot ocr https://b23.tv/x" in out


def test_run_pipeline_default_tag_follows_source(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """默认 tag 按摄入路线走(video→视频字幕),不再清一色「旁听」。"""
    captured: dict[str, object] = {}
    monkeypatch.setattr(cli, "_do_deliver", lambda *a: captured.update(tags=a[3]) or 0)
    args = cli.build_parser().parse_args(["video", "https://x", "-y", "--out", str(tmp_path)])
    meta = NoteMeta(started_at=datetime.now(), duration_s=1.0, device="-", source="video", note="")
    rc = cli._run_pipeline([Segment(0.0, 1.0, "内容")], meta, args, _settings())
    assert rc == 0
    assert captured["tags"] == ["视频字幕"]


def _tty_input(monkeypatch: pytest.MonkeyPatch, answer: str) -> None:
    """伪 tty + 定向应答:让 _run_pipeline 走交互确认分支。"""
    import sys

    monkeypatch.setattr(sys, "stdin", type("FakeTty", (), {"isatty": lambda self: True})())
    monkeypatch.setattr("builtins.input", lambda *_: answer)


def _replay_segments() -> list[Segment]:
    texts = ["第一个段位青铜天天唠嗑。", "第二个段位白银轮流宠幸。"]
    first = [Segment(i * 10.0, i * 10.0 + 8.0, t) for i, t in enumerate(texts)]
    second = [Segment(100.0 + i * 10.0, 100.0 + i * 10.0 + 8.0, t) for i, t in enumerate(texts)]
    return first + second


def test_run_pipeline_replay_folded_by_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    """质量点:listen 路线重复内容默认折叠投递——投出的 md 含标记、不含第二轮。"""
    captured: dict[str, object] = {}
    monkeypatch.setattr(cli, "_do_deliver", lambda *a: captured.update(md=a[1]) or 0)
    _tty_input(monkeypatch, "")  # 回车=投递(折叠版)
    args = cli.build_parser().parse_args(["listen", "--out", str(tmp_path)])
    meta = NoteMeta(started_at=datetime.now(), duration_s=1.0, device="-", source="listen", note="")
    rc = cli._run_pipeline(_replay_segments(), meta, args, _settings())
    out = capsys.readouterr().out
    assert rc == 0
    assert "已折叠 2 段重复内容" in out
    md = str(captured["md"])
    assert "重复 2 段已折叠" in md  # 标记进笔记
    assert md.count("白银") == 1  # 第二遍没进笔记


def test_run_pipeline_replay_k_delivers_original(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """质量点:[k] 反悔——原样投递(两遍都在、无标记),盘上笔记同步回写。"""
    captured: dict[str, object] = {}
    monkeypatch.setattr(cli, "_do_deliver", lambda *a: captured.update(md=a[1], path=a[2]) or 0)
    _tty_input(monkeypatch, "k")
    args = cli.build_parser().parse_args(["listen", "--out", str(tmp_path)])
    meta = NoteMeta(started_at=datetime.now(), duration_s=1.0, device="-", source="listen", note="")
    rc = cli._run_pipeline(_replay_segments(), meta, args, _settings())
    assert rc == 0
    md = str(captured["md"])
    assert "已折叠" not in md  # 无折叠标记
    assert md.count("白银") == 2  # 两遍都在
    assert Path(str(captured["path"])).read_text(encoding="utf-8") == md  # 盘上=所投


def _settings_home(home: Path) -> Settings:
    return Settings(
        home=home,
        model_root=home / "models",
        exomind_base_url="https://api.example.com",
        exomind_api_key="",
    )


def test_resolve_login_no_preflight_prompt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """不做预飞提问:什么都没有就匿名,登录态要用时才要(video 当场出二维码)。"""
    settings = _settings_home(tmp_path)
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    prompts: list[object] = []

    def _record(*a: object, **_k: object) -> str:
        prompts.append(a)
        return "x"

    monkeypatch.setattr(cli, "_prompt", _record)
    assert cli._resolve_login(None, settings) == (None, None)
    assert not prompts


def test_resolve_login_explicit_none_overrides_and_persists(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """显式 --cookies-from-browser none 走匿名并覆盖记忆;之后无旗标也沿用匿名。"""
    from earshot.config import load_state

    settings = _settings_home(tmp_path)
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    assert cli._resolve_login("none", settings) == (None, None)
    assert load_state(settings.home)["cookies_browser"] == ""
    assert cli._resolve_login(None, settings) == (None, None)  # 匿名也被记住,且不再追问


def test_resolve_login_own_cookie_file_beats_remembered_browser(tmp_path: Path) -> None:
    """扫码登录的 cookie 文件排在前:自持路线免 TCC,优先于浏览器记忆。"""
    from earshot.config import save_state
    from earshot.qrlogin import cookie_path

    settings = _settings_home(tmp_path)
    save_state(settings.home, cookies_browser="chrome")
    cookie_path(settings.home).write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    assert cli._resolve_login(None, settings) == (None, cookie_path(settings.home))


def test_video_offers_inline_qr_login(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    """主流结构:字幕缺登录态时当场出二维码,扫码后自动重试,不用预飞登录命令。"""
    from earshot.subtitle import SubtitleError, VideoMeta

    meta = VideoMeta(
        title="t", uploader="u", duration_s=1.0, url="https://www.bilibili.com/video/BVx", subtitle_lang="ai-zh"
    )
    calls: list[tuple[str, object, object]] = []

    def fake_fetch(url: str, browser: str | None, file: object) -> tuple[VideoMeta, list[Segment]]:
        calls.append((url, browser, file))
        if file is None:
            raise SubtitleError("无可用中文字幕。")
        return meta, [Segment(0.0, 1.0, "内容")]

    monkeypatch.setattr(cli, "fetch_video_note", fake_fetch)
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    prompt_texts: list[object] = []

    def fake_prompt(*a: object, **_k: object) -> str:
        prompt_texts.append(a)
        return ""

    monkeypatch.setattr(cli, "_prompt", fake_prompt)
    qr_file = tmp_path / "qr-login.txt"

    def fake_run_login(home: Path) -> Path:
        qr_file.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")  # 扫码成功才落文件
        return qr_file

    monkeypatch.setattr(cli, "run_login", fake_run_login)
    monkeypatch.setattr(cli, "_do_deliver", lambda *a, **k: cli.EXIT_OK)
    args = cli.build_parser().parse_args(["video", "https://www.bilibili.com/video/BVx", "-y", "--out", str(tmp_path)])
    rc = cli.cmd_video(args, _settings_home(tmp_path))
    out = capsys.readouterr().out
    assert rc == cli.EXIT_OK
    assert len(calls) == 2 and calls[1][2] == qr_file  # 匿名失败 → 扫码 → 带文件重试
    assert any("扫码" in str(a) for a in prompt_texts)  # 当场出二维码的提问出现
    assert "无可用中文字幕" in out


def test_video_no_qr_offer_for_non_bilibili(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    from earshot.subtitle import SubtitleError, VideoMeta

    calls: list[object] = []

    def fake_fetch(url: str, browser: str | None, file: object) -> tuple[VideoMeta, list[Segment]]:
        calls.append(url)
        raise SubtitleError("yt-dlp 提取失败: Unsupported URL")

    monkeypatch.setattr(cli, "fetch_video_note", fake_fetch)
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    prompts: list[object] = []

    def _record(*a: object, **_k: object) -> str:
        prompts.append(a)
        return ""

    monkeypatch.setattr(cli, "_prompt", _record)
    args = cli.build_parser().parse_args(["video", "https://example.com/v", "-y"])
    rc = cli.cmd_video(args, _settings_home(tmp_path))
    assert rc == cli.EXIT_FAIL
    assert len(calls) == 1 and not prompts  # 非 B站链接不弹扫码
