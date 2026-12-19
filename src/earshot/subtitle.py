"""B站字幕直拉:yt-dlp 提取元信息与字幕轨 → Segment 列表。

高信噪比路线:听录会混入环境噪音/被打断,字幕来自平台已生成文本,无此问题。
支持 .bcc/.json(B站)与 .srt/.vtt 格式;AI 字幕(ai-zh)通常需要登录态
(--cookies-from-browser)。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from earshot.fda import resolve_denied_login
from earshot.transcribe import Segment

# 人工字幕优先于 AI 字幕;同组内先列者优先
PREFERRED_LANGS = ("zh-CN", "zh-Hans", "zh", "ai-zh")
PARSABLE_EXTS = ("bcc", "json", "srt", "vtt")

_SRT_TIME = re.compile(r"(?P<h>\d{2}):(?P<m>\d{2}):(?P<s>\d{2})[.,](?P<ms>\d{3})")


class SubtitleError(RuntimeError):
    """字幕获取失败(无字幕/网络/解析)。"""


@dataclass(frozen=True, slots=True)
class VideoMeta:
    """视频元信息(写进笔记脚注)。

    Attributes:
        title: 视频标题。
        uploader: UP主/作者。
        duration_s: 视频时长(秒,缺失为 0)。
        url: 原始链接(回溯用)。
        subtitle_lang: 实际采用的字幕语言(如 zh-CN / ai-zh)。
    """

    title: str
    uploader: str
    duration_s: float
    url: str
    subtitle_lang: str
    chapter_starts: list[float] = field(default_factory=list)  # 章节起点(秒),按章节分段


@dataclass(frozen=True, slots=True)
class _Track:
    """一条字幕轨:url 与 data 二选一(yt-dlp 对B站已下载转内联 data)。"""

    lang: str
    ext: str
    url: str = ""
    data: str = ""


def choose_subtitle(tracks: list[_Track]) -> _Track | None:
    """按语言优先级与格式可解析性选字幕轨(纯函数)。

    人工 zh 字幕 > ai-zh;同语言内 bcc/json 优先于 srt/vtt。
    """
    by_lang: dict[str, list[_Track]] = {}
    for t in tracks:
        if t.ext in PARSABLE_EXTS and (t.url or t.data):
            by_lang.setdefault(t.lang, []).append(t)
    for lang in PREFERRED_LANGS:
        candidates = by_lang.get(lang)
        if candidates:
            for ext in ("bcc", "json", "srt", "vtt"):
                for t in candidates:
                    if t.ext == ext:
                        return t
            return candidates[0]
    return None


def parse_subtitle(content: str, ext: str) -> list[Segment]:
    """解析字幕内容为 Segment 列表(纯函数)。

    Args:
        content: 字幕文件文本。
        ext: bcc/json(B站 JSON 体)或 srt/vtt。

    Returns:
        按时间排序、非空文本的 Segment 列表。

    Raises:
        SubtitleError: 格式无法解析。
    """
    if ext in ("bcc", "json"):
        try:
            body = json.loads(content).get("body") or []
        except ValueError as e:
            msg = f"bcc/json 字幕解析失败: {e}"
            raise SubtitleError(msg) from e
        bcc_segments = [
            Segment(start_s=float(item["from"]), end_s=float(item["to"]), text=str(item["content"]).strip())
            for item in body
            if item.get("content")
        ]
        return bcc_segments
    # srt / vtt
    segments: list[Segment] = []
    blocks = content.replace("\r\n", "\n").split("\n\n")
    for block in blocks:
        lines = [ln for ln in block.split("\n") if ln.strip()]
        times = [ln for ln in lines if "-->" in ln]
        if not times:
            continue
        m_start = _SRT_TIME.search(times[0])
        m_end = _SRT_TIME.search(times[0], times[0].find("-->") + 3)
        text = " ".join(ln.strip() for ln in lines if "-->" not in ln and not ln.strip().isdigit())
        if m_start and m_end and text:
            segments.append(
                Segment(
                    start_s=_to_seconds(m_start),
                    end_s=_to_seconds(m_end),
                    text=text,
                )
            )
    if not segments:
        msg = f"srt/vtt 字幕解析失败(无有效块): ext={ext}"
        raise SubtitleError(msg)
    return segments


def _to_seconds(m: re.Match[str]) -> float:
    return int(m["h"]) * 3600 + int(m["m"]) * 60 + int(m["s"]) + int(m["ms"]) / 1000.0


def _is_cookie_load_error(msg: str) -> bool:
    """yt-dlp cookie 库读取类失败("failed to load cookies"/"could not find … cookies database")。"""
    low = msg.lower()
    return "failed to load cookies" in low or "cookies database" in low


def fetch_video_note(
    url: str,
    cookies_browser: str | None = None,
    cookies_file: Path | None = None,
) -> tuple[VideoMeta, list[Segment]]:
    """拉取视频字幕,返回 (元信息, Segment 列表)。

    Args:
        url: 视频链接(B站等 yt-dlp 支持的平台)。
        cookies_browser: 浏览器名(chrome/safari/firefox/edge),拉 ai-zh AI 字幕
            通常需要登录态;None 则匿名尝试。cookie 库读不到时自动降级匿名重试。
        cookies_file: Netscape cookie 文件(earshot bililogin 产物),与浏览器名二选一。

    Raises:
        SubtitleError: 提取失败或无可用字幕。
    """
    import yt_dlp  # noqa: PLC0415 延迟导入:不用 video 命令时不加载

    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        # yt-dlp 契约:不设 writesubtitles,提取器根本不会调字幕接口(info["subtitles"] 恒空)
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": list(PREFERRED_LANGS) + ["zh-Hant", "en"],
    }
    if cookies_browser:
        opts["cookiesfrombrowser"] = (cookies_browser,)
    elif cookies_file is not None:
        opts["cookiefile"] = str(cookies_file)
    try:
        info = yt_dlp.YoutubeDL(opts).extract_info(url, download=False)
    except Exception as e:  # yt_dlp 异常族庞大,统一收口
        if not _is_cookie_load_error(str(e)):
            msg = f"yt-dlp 提取失败: {e}"
            raise SubtitleError(msg) from e
        # 登录态读不到 ≠ 视频拉不到:macOS 弹框分流(扫码/开权限/跳过),其余匿名重试。
        # macOS 对浏览器数据目录有隐私保护(TCC),终端无「完全磁盘访问权限」时连
        # Cookies 文件枚举都被拒,yt-dlp 误报 "could not find … cookies database"。
        opts.pop("cookiesfrombrowser", None)
        opts.pop("cookiefile", None)
        next_browser, next_file = None, None
        if cookies_browser:
            print(f"⚠ 登录态({cookies_browser})读不到 cookie 库(macOS 隐私保护拦截)")
            next_browser, next_file = resolve_denied_login(cookies_browser)
        else:
            name = cookies_file.name if cookies_file else ""
            print(f"⚠ 登录态 cookie 文件({name})读取失败,改用匿名拉取(失效重扫:earshot bililogin)")
        if next_browser:
            opts["cookiesfrombrowser"] = (next_browser,)  # yt-dlp 契约:元组(名,档,环,容器),裸字符串会被按字符拆参
        elif next_file:
            opts["cookiefile"] = str(next_file)
        else:
            print("→ 改用匿名拉取(人工字幕仍可拉;AI 字幕免权限路线:earshot bililogin)")
        try:
            info = yt_dlp.YoutubeDL(opts).extract_info(url, download=False)
        except Exception as retry_err:
            msg = f"yt-dlp 提取失败(重试同样失败): {retry_err}"
            raise SubtitleError(msg) from retry_err
    if not info:
        msg = "yt-dlp 未返回视频信息"
        raise SubtitleError(msg)

    tracks: list[_Track] = []
    for subs_field in ("subtitles", "automatic_captions"):
        for lang, subs in (info.get(subs_field) or {}).items():
            for s in subs:
                tracks.append(
                    _Track(
                        lang=lang,
                        ext=str(s.get("ext") or "srt"),
                        url=str(s.get("url") or ""),
                        data=str(s.get("data") or ""),
                    )
                )
    track = choose_subtitle(tracks)
    if track is None:
        hints = []
        if not (cookies_browser or cookies_file):
            hints.append(
                "AI 字幕需要登录态:earshot bililogin 扫码登录(推荐,免浏览器权限)或 --cookies-from-browser chrome"
            )
        hints.append(
            "若字幕是烧在画面里的硬字幕(播放器右下角无 CC 开关),字幕轨本来就不存在,"
            "请改用 earshot ocr <视频链接>(画面OCR提取)"
        )
        msg = f"无可用中文字幕。{' ; '.join(hints)}"
        raise SubtitleError(msg)
    if track.data:  # yt-dlp 已下载并转好格式(B站 ai-zh 即此路径)
        content = track.data
    else:
        try:
            resp = httpx.get(track.url, timeout=60.0, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
        except httpx.HTTPError as e:
            msg = f"字幕下载失败({track.lang}/{track.ext}): {e}"
            raise SubtitleError(msg) from e
        content = resp.text
    segments = parse_subtitle(content, track.ext)
    meta = VideoMeta(
        title=str(info.get("title") or url),
        uploader=str(info.get("uploader") or info.get("channel") or "-"),
        duration_s=float(info.get("duration") or 0),
        url=url,
        subtitle_lang=track.lang,
        chapter_starts=[float(c["start_time"]) for c in (info.get("chapters") or []) if "start_time" in c],
    )
    return meta, segments
