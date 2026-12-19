"""earshot CLI:listen / audio / video / ocr / devices / doctor。"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np

from earshot import __version__
from earshot.auth import clear_credentials, device_login, save_credentials, verify_key
from earshot.capture import blackhole_missing_hint, list_capture_devices, pick_device, record_to_wav
from earshot.compose import (
    NoteMeta,
    add_punctuation,
    collapse_replays,
    derive_title,
    drop_cta,
    group_paragraphs,
    outbox_path,
    render_markdown,
)
from earshot.config import DEFAULT_EXOMIND_BASE_URL, Settings, load_settings, load_state, save_state
from earshot.deliver import DeliveryResult, deliver_exomind, deliver_exomind_api, deliver_webhook
from earshot.extract import ExtractError, ffmpeg_available, to_wav16k, wav_duration
from earshot.hardsub import FrameOcr, HardsubError, download_video, extract_hardsub, is_url, make_rapidocr_engine
from earshot.live import LiveSession
from earshot.models import ensure_models
from earshot.qrlogin import QRLoginError, cookie_path, refresh_cookie_file, run_login
from earshot.subtitle import SubtitleError, fetch_video_note
from earshot.transcribe import DEFAULT_LANG, SENSE_VOICE_LANGS, LocalTranscriber, Segment, TranscribeError
from earshot.transcribe_cloud import CloudTranscribeError, transcribe_cloud

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_NO_CONTENT = 2

_LEVEL_BLOCKS = "▁▂▃▄▅▆▇█"

# 各摄入路线的默认 tag(与来源语义对齐,不再是清一色「旁听」);手动补投无来源,用通用词
DEFAULT_TAG_BY_SOURCE = {"listen": "旁听", "video": "视频字幕", "audio": "本地转写", "ocr": "硬字幕"}


def _char_cols(ch: str) -> int:
    """单字符显示列宽(保守上界):组合符 0 列,全角/宽/歧义宽(A)按 2 列,其余 1 列。

    歧义宽(…、×、↪ 等)按 2 计:CJK 终端常渲染 2 列,按 1 计会低估宽度、
    截完仍超宽,原行刷新前提被破坏——宁可早截,不可溢出。
    """
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("F", "W", "A") else 1


def _clip_cols(text: str, max_cols: int) -> str:
    """按显示列宽截到单行:超宽时尾锚定(保最新词,粗稿看的是刚说出口的),头部加 …。

    原行刷新(``\r\033[K``)的前提是整行只占一个视觉行;超宽换行后 ``\r`` 只回
    最后一个视觉行行首,上方旧行清不掉、每次刷新泄漏一行旧快照(实时字幕
    「复读墙」根因)。截后显示列数必 ≤ max_cols(空串除外)。
    """
    if max_cols <= 0:
        return ""  # 窄到放不下任何内容:宁空不溢
    if sum(_char_cols(c) for c in text) <= max_cols:
        return text
    budget = max_cols - _char_cols("…")
    if budget <= 0:
        return ""
    kept: list[str] = []
    used = 0
    for ch in reversed(text):
        w = _char_cols(ch)
        if used + w > budget:
            break
        kept.append(ch)
        used += w
    return f"…{''.join(reversed(kept))}"


def _caption_line(text: str) -> str:
    """粗稿行单行化:按终端当前列宽截断(每次现取,窗口拉窄/拉宽都安全)。"""
    avail = shutil.get_terminal_size().columns - 6  # 6 列 = 前缀「  ↪ 」(保守计)+ 光标余量
    return _clip_cols(text, max(avail, 4))


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--title", help="笔记标题(默认取首句截断)")
    p.add_argument("--tag", action="append", default=None, help="投递标签,可多次(默认按来源定)")
    p.add_argument("--note", default="", help="来源备注,如「B站·xxx第3期」,写进脚注")
    p.add_argument("--engine", choices=["local", "server"], default="local", help="转写引擎(默认 local 端侧)")
    p.add_argument(
        "--deliver",
        choices=["exomind", "webhook", "none"],
        default="exomind",
        help="投递方式(默认 exomind CLI)",
    )
    p.add_argument("--webhook", help="webhook 地址(--deliver webhook 时必填)")
    p.add_argument("--out", type=Path, help="outbox 目录(默认 ~/.earshot/outbox)")
    p.add_argument("-y", "--yes", action="store_true", help="跳过内容确认,直接投递")


def _add_lang(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--lang",
        choices=SENSE_VOICE_LANGS,
        default=DEFAULT_LANG,
        help="转写语种(默认 zh;auto 逐段自动判,实时旁听短段会把中文误判成日/韩)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="earshot", description="媒体剪藏:听到看到的都能进知识库")
    parser.add_argument("--version", action="version", version=f"earshot {__version__}")
    sub = parser.add_subparsers(dest="command")  # 不带子命令时进入交互向导

    p_listen = sub.add_parser("listen", help="录系统声音(Ctrl-C=完成),转写并投递")
    _add_common(p_listen)
    p_listen.add_argument("--device", help="采集设备名子串(默认:默认扬声器的环回)")
    _add_lang(p_listen)

    p_audio = sub.add_parser("audio", help="转写已有音视频文件并投递")
    _add_common(p_audio)
    _add_lang(p_audio)
    p_audio.add_argument("file", type=Path, nargs="?", help="音视频文件路径(缺省时交互询问)")

    p_video = sub.add_parser("video", help="B站等视频链接直拉字幕入库(无噪音路线)")
    _add_common(p_video)
    p_video.add_argument("url", nargs="?", help="视频链接(B站等 yt-dlp 支持的平台;缺省时交互询问)")
    p_video.add_argument(
        "--cookies-from-browser",
        help="浏览器名(chrome/safari/firefox/edge;none=匿名)。拉 AI 字幕(ai-zh)通常需要登录态;选择会被记住",
    )

    p_ocr = sub.add_parser("ocr", help="硬字幕视频 OCR 提取(字幕烧在画面里、无音轨的场景)")
    _add_common(p_ocr)
    p_ocr.add_argument("path_or_url", nargs="?", help="视频文件路径或链接(B站等;缺省时交互询问)")
    p_ocr.add_argument("--fps", type=float, default=1.0, help="抽帧采样率(默认 1;长视频可 0.5,<1 会漏短字幕)")
    p_ocr.add_argument(
        "--region", choices=["bottom", "full"], default="bottom", help="识别区域(默认 bottom 底部字幕条带)"
    )
    p_ocr.add_argument("--min-score", type=float, default=0.55, help="行级置信度阈值,低于则丢弃(默认 0.55)")
    p_ocr.add_argument("--cookies-from-browser", help="浏览器名(chrome/safari/firefox/edge),下载需要登录态的视频时用")

    p_deliver = sub.add_parser("deliver", help="补投/重投 outbox 里的笔记")
    p_deliver.add_argument("file", type=Path, help="笔记 md 路径")
    p_deliver.add_argument("--title", help="标题(默认取首行 # 标题)")
    p_deliver.add_argument("--tag", action="append", default=None, help="标签,可多次(默认 旁听)")
    p_deliver.add_argument(
        "--deliver", choices=["exomind", "webhook", "none"], default="exomind", help="投递方式(默认 exomind)"
    )
    p_deliver.add_argument("--webhook", help="webhook 地址(--deliver webhook 时必填)")

    sub.add_parser("me", help="显示凭据状态与服务连通性")

    p_login = sub.add_parser("login", help="设备流登录 exomind(免装 emcli,写入 ~/.exomind/config.json)")
    p_login.add_argument("--base-url", default=DEFAULT_EXOMIND_BASE_URL, help="exomind API 地址")
    p_login.add_argument("--force", action="store_true", help="跳过「凭据仍有效」检查,无条件重新登录")

    p_update = sub.add_parser("update", help="替换 API Key(新 key 从 exomind 管理端复制;获取凭据用 login)")
    p_update.add_argument("--api-key", default=None, help="新 API Key(不填则交互粘贴)")

    sub.add_parser(
        "bililogin",
        help="B站扫码登录:二维码终端直出,cookie 落自有文件(免浏览器权限,AI 字幕用)",
    )

    sub.add_parser("logout", help="清除本地凭据(保留服务器地址;exomind-cli/fireCut 共用该配置,会一并失效)")

    p_help = sub.add_parser("help", help="显示帮助:earshot help [命令]")
    p_help.add_argument("topic", nargs="?", default=None, help="要查看帮助的命令名")

    sub.add_parser("devices", help="列出可用采集设备")
    sub.add_parser("doctor", help="环境自检")
    p_clean = sub.add_parser("clean", help="清理过期留档(outbox+tmp)")
    p_clean.add_argument("--days", type=int, default=30, help="删除超过 N 天的文件(默认 30)")
    return parser


def _transcribe(wav16k: Path, engine: str, settings: Settings, lang: str = DEFAULT_LANG) -> list[Segment]:
    """按引擎转写,返回 Segment 列表(server 引擎按行造伪段)。"""
    if engine == "server":
        print("→ 云端转写中(经 exomind /transcribe,dashscope)…")
        text = transcribe_cloud(wav16k, settings)
        return [Segment(0.0, 0.0, line.strip()) for line in text.splitlines() if line.strip()]
    print("→ 本地转写中(VAD+SenseVoice)…")
    ensure_models(settings.model_root)  # 缺失则首次运行自动下载(hf-mirror)
    transcriber = LocalTranscriber(settings.model_root, language=lang)

    def _progress(frac: float) -> None:
        print(f"\r→ 本地转写中… {frac * 100:3.0f}%", end="", flush=True)

    segments = transcriber.transcribe(wav16k, on_progress=_progress)
    print()
    return segments


def _run_pipeline(
    segments: list[Segment],
    meta: NoteMeta,
    args: argparse.Namespace,
    settings: Settings,
    chapter_breaks: list[float] | None = None,
) -> int:
    """组装 md → 落 outbox → 投递,返回退出码。"""
    kept = drop_cta(segments)  # 滤粉丝互动话术(求三连/关注),四路统一
    if dropped := len(segments) - len(kept):
        print(f"已滤除 {dropped} 句粉丝互动话术(三连/关注类)")
    segments = kept
    if not any(s.text.strip() for s in segments):
        print("未识别到语音内容(检查系统输出/设备,或音频本身无人声)")
        return EXIT_NO_CONTENT

    segments = add_punctuation(segments)  # 无标点转写(B站AI字幕)按时间轴补齐;已有标点自动跳过
    original_segments: list[Segment] | None = None
    folded = 0
    if meta.source in ("listen", "audio"):  # 重听/循环折叠只对实时采集路线有意义(平台字幕无重放)
        original_segments = segments
        segments, folded = collapse_replays(segments)
        if folded:
            print(f"已折叠 {folded} 段重复内容(重听/循环播放)")
    title = derive_title(segments, args.title)
    tags = args.tag if args.tag else [DEFAULT_TAG_BY_SOURCE.get(meta.source, "剪藏")]

    def _compose(segs: list[Segment]) -> tuple[str, list[str]]:
        paras = ["".join(s.text for s in group) for group in group_paragraphs(segs, chapter_breaks=chapter_breaks)]
        return render_markdown(meta, paragraphs=paras, title=title), paras

    md, paragraphs = _compose(segments)

    outbox = args.out if args.out else settings.outbox
    outbox.mkdir(parents=True, exist_ok=True)
    md_path = outbox_path(outbox, meta.started_at, title)
    md_path.write_text(md, encoding="utf-8")
    print(f"已保存笔记: {md_path}")

    # 投递前先看内容:识别差可当场放弃(笔记仍留档)
    print("\n=== 识别内容 ===")
    for para in paragraphs:
        print(para + "\n")
    print("=== 内容结束 ===")
    if sys.stdin.isatty() and not args.yes:
        prompt = "[回车] 投递 | [q] 放弃投递(笔记保留): "
        if folded:
            prompt = f"[回车] 投递(已折叠 {folded} 段重复) | [k] 原样投递 | [q] 放弃投递(笔记保留): "
        try:
            answer = input(prompt).strip().lower()
        except (KeyboardInterrupt, EOFError):
            print("\n已中断;笔记保留在 outbox")
            return EXIT_OK
        if answer == "q":
            print("已放弃投递;笔记保留在 outbox,可稍后编辑后手动 ingest")
            return EXIT_OK
        if answer == "k" and original_segments is not None:
            md, paragraphs = _compose(original_segments)  # 反悔:不折叠投原样
            md_path.write_text(md, encoding="utf-8")  # 盘上笔记与所投内容保持一致
            print(f"已改按原样投递;笔记已回写: {md_path}")

    if args.deliver == "none":
        print("跳过投递(--deliver none)")
        return EXIT_OK
    return _do_deliver(title, md, md_path, tags, args.deliver, args.webhook, settings, meta.source_url)


def _do_deliver(
    title: str,
    md: str,
    md_path: Path,
    tags: list[str],
    deliver_kind: str,
    webhook: str | None,
    settings: Settings,
    source_url: str = "",
) -> int:
    """执行投递并汇报,返回退出码(webhook / exomind API / exomind CLI)。"""
    if deliver_kind == "none":
        print("跳过投递(--deliver none)")
        return EXIT_OK
    result: DeliveryResult | None = None
    try:
        if deliver_kind == "webhook":
            if not webhook:
                print("✗ --deliver webhook 需要 --webhook <url>")
                return EXIT_FAIL
            result = deliver_webhook(webhook, title, md, tags)
        elif settings.exomind_api_key:
            # 直连 API,免装 CLI;video 路线带 source_url 作出处留痕
            result = deliver_exomind_api(md_path, title, tags, settings, source_url=source_url or None)
        elif shutil.which("exomind"):
            result = deliver_exomind(md_path, title, tags)  # 无凭据但有 CLI,回退
    except KeyboardInterrupt:
        print("\n⏳ 已中断:内容可能已提交(服务端会继续处理);笔记保留在 outbox")
        return EXIT_OK
    if result is None:
        cfg_path = Path.home() / ".exomind" / "config.json"
        print("✗ failed: 无 exomind 凭据也无 exomind CLI,自诊断:")
        print(f"  HOME={Path.home()}")
        print(f"  配置文件 {cfg_path} 存在={cfg_path.is_file()}")
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                print(f"  api_key 字段长度={len(str(cfg.get('api_key') or ''))}")
            except ValueError as e:
                print(f"  配置文件解析失败: {e}")
        print(f"  PATH={os.environ.get('PATH', '')[:200]}")
        print("  → 取凭据三选一:① earshot login(浏览器设备流授权) ② 设 EXOMIND_API_KEY 环境变量")
        print("    (从 exomind-api.ai-as.cn/ui/account 复制) ③ npm i -g exomind && exomind login")
        print("  → 或改用 --deliver webhook/none;笔记已留档,环境修好后可用 earshot deliver <md路径> 补投")
        return EXIT_FAIL
    mark = {"delivered": "✓", "pending": "⏳", "failed": "✗"}.get(result.status, "·")
    print(f"{mark} {result.status}: {result.detail}")
    return EXIT_OK if result.status in ("delivered", "pending") else EXIT_FAIL


def cmd_listen(args: argparse.Namespace, settings: Settings) -> int:
    try:
        mic, mode_label = pick_device(args.device)
    except LookupError as e:
        print(f"✗ {e}")
        return EXIT_FAIL
    print(f"采集: {mode_label}")

    tmp_dir = settings.home / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now()
    raw_wav = tmp_dir / f"listen-{started_at.strftime('%Y%m%d-%H%M%S')}.wav"

    # 实时字幕:本地引擎边录边转,粗稿即时上屏,段闭合 SenseVoice 终稿回写定格(两遍识别)
    live: LiveSession | None = None
    on_audio = None
    cap_lock = threading.Lock()
    cap_open = False  # 粗稿行当前亮着(电平让路,不踩字幕)
    if args.engine == "local":
        try:
            ensure_models(settings.model_root, include_stream=True)
            transcriber = LocalTranscriber(settings.model_root, language=args.lang)
        except (RuntimeError, TranscribeError) as e:
            print(f"✗ {e}")
            return EXIT_FAIL

        def _show_partial(text: str) -> None:
            nonlocal cap_open
            with cap_lock:
                print(f"\r\033[K  ↪ {_caption_line(text)}", end="", flush=True)  # 原行刷新(截单行:超宽换行会泄漏旧行)
                cap_open = True

        def _show(text: str) -> None:
            nonlocal cap_open
            with cap_lock:
                print(f"\r\033[K  ↪ {text}", flush=True)  # 清掉粗稿行,终稿换行定格
                cap_open = False

        live = LiveSession(transcriber, on_text=_show, on_partial=_show_partial)
        live.start()

        import soxr

        resampler = soxr.ResampleStream(48000, 16000, num_channels=1)

        def _push_16k(mono: np.ndarray) -> None:
            assert live is not None
            live.push(np.asarray(resampler.resample_chunk(mono), dtype=np.float32))

        on_audio = _push_16k

    print("录音中… 听完按 Ctrl-C 结束(实时字幕随说话滚动;无字幕/电平不动=检查麦克风权限)")
    import time as _time

    t0 = _time.monotonic()

    def _meter(rms: float) -> None:
        nonlocal cap_open
        with cap_lock:
            if cap_open:
                return  # 字幕行亮着(说话中),电平让路;静音终稿定格后自动恢复
            elapsed = _time.monotonic() - t0
            m, s = divmod(int(elapsed), 60)
            level = int(min(1.0, max(rms, 0.0) * 8.0) * len(_LEVEL_BLOCKS))
            bar = _LEVEL_BLOCKS[level - 1] * max(level, 1) if level else "·"
            print(f"\r⏺ {m:02d}:{s:02d} {bar:<8}", end="", flush=True)

    duration_s = record_to_wav(mic, raw_wav, on_level=_meter, on_audio=on_audio)
    print()
    if duration_s < 1.0:
        print(f"录音太短({duration_s:.1f}s),忽略")
        return EXIT_NO_CONTENT

    if live is not None:
        print("→ 收尾转写中(最后未闭段)…")
        try:
            segments = live.finalize()
        except TranscribeError as e:
            print(f"✗ {e}")
            return EXIT_FAIL
    else:
        wav16k = raw_wav.with_suffix(".16k.wav")
        try:
            to_wav16k(raw_wav, wav16k)
        except ExtractError as e:
            print(f"✗ {e}")
            return EXIT_FAIL
        try:
            segments = _transcribe(wav16k, args.engine, settings)
        except (TranscribeError, CloudTranscribeError) as e:
            print(f"✗ {e}")
            return EXIT_FAIL

    meta = NoteMeta(started_at=started_at, duration_s=duration_s, device=mic.name, source="listen", note=args.note)
    rc = _run_pipeline(segments, meta, args, settings)
    if rc == EXIT_OK:  # 成功后清掉临时录音(失败保留供排查)
        raw_wav.unlink(missing_ok=True)
        raw_wav.with_suffix(".16k.wav").unlink(missing_ok=True)
    return rc


def cmd_audio(args: argparse.Namespace, settings: Settings) -> int:
    src = args.file
    if src is None:
        if not _interactive():
            print("✗ 缺少文件路径:earshot audio <file>(或交互模式直接 earshot)")
            return EXIT_FAIL
        raw = _prompt("音视频文件路径(录屏 mp4 / 语音 m4a / 播客 mp3)")
        if not raw:
            print("✗ 未提供文件路径")
            return EXIT_FAIL
        src = Path(raw).expanduser()
    if not src.is_file():
        print(f"✗ 文件不存在: {src}")
        return EXIT_FAIL
    tmp_dir = settings.home / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    wav16k = tmp_dir / f"{src.stem}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.16k.wav"
    try:
        to_wav16k(src, wav16k)
        duration_s = wav_duration(wav16k)
    except ExtractError as e:
        print(f"✗ {e}")
        return EXIT_FAIL
    try:
        segments = _transcribe(wav16k, args.engine, settings, lang=args.lang)
    except (TranscribeError, CloudTranscribeError) as e:
        print(f"✗ {e}")
        return EXIT_FAIL
    meta = NoteMeta(
        started_at=datetime.fromtimestamp(src.stat().st_mtime),
        duration_s=duration_s,
        device="-",
        source="audio",
        note=args.note,
    )
    rc = _run_pipeline(segments, meta, args, settings)
    if rc == EXIT_OK:  # 成功后清掉临时 wav(失败保留供排查)
        wav16k.unlink(missing_ok=True)
    return rc


def _prompt(label: str, default: str = "", default_display: str | None = None, prefill: bool = False) -> str:
    """交互询问一个字段:回车取默认值。

    prefill=True 且默认值非空时,手工预填:提示+默认值先打印,光标停在值末尾,
    回车即用(所打即所用)。不走 readline startup_hook —— macOS libedit 上
    insert_text/redisplay 不重绘,预填文本不可见(2026-10-31 pty 实测两写法均不渲染)。

    Raises:
        KeyboardInterrupt / EOFError: 交由 main 统一优雅收场。
    """
    if prefill and default and len(default) <= 120:
        print(f"{label}(回车=用): {default}", end="", flush=True)
        try:
            raw = input()
        except KeyboardInterrupt:
            raise
        return raw.strip() or default
    shown = default_display if default_display is not None else default
    suffix = f"(回车={shown})" if shown else ""
    raw = input(f"{label}{suffix}: ").strip()
    return raw or default


def _clipboard_text() -> str:
    """跨平台读剪贴板文本,不可用时返回空串。"""
    candidates = (
        ["pbpaste"],  # macOS
        ["xclip", "-selection", "clipboard", "-o"],  # Linux(X11)
        ["xsel", "--clipboard", "--output"],
        ["powershell", "-NoProfile", "-Command", "Get-Clipboard"],  # Windows
    )
    import subprocess

    for cmd in candidates:
        if not shutil.which(cmd[0]):
            continue
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5)  # noqa: S603
        except Exception:
            continue
        if proc.returncode == 0:
            return proc.stdout.strip()
    return ""


def _interactive() -> bool:
    return bool(sys.stdin.isatty())


def _short_url(url: str, max_len: int = 60) -> str:
    """URL 展示形态:去追踪参数,超长截断 —— 让用户看清回车将用哪条链接。"""
    base = url.split("?", 1)[0]
    if len(base) > max_len:
        base = base[:max_len] + "…"
    return base


def _resolve_login(raw: str | None, settings: Settings) -> tuple[str | None, Path | None]:
    """字幕登录态解析:显式旗标 > earshot 扫码登录(自有 cookie 文件)> 上次记的浏览器 > 匿名。

    扫码登录排在前:自持文件不碰浏览器数据目录,不受 macOS TCC 拦截。
    不做预飞提问——登录态要用时才要(video 命令在字幕缺登录态时当场出二维码)。
    返回 (浏览器名或 None, cookie 文件或 None),两者至多一个生效。
    """
    if raw is not None:
        cookies = None if raw.lower() in ("n", "none") else raw
        save_state(settings.home, cookies_browser=cookies or "")
        return cookies, None
    own = cookie_path(settings.home)
    if own.is_file():
        refresh_cookie_file(settings.home)  # 临期滚动续期;fail-open,离线不阻塞
        print(f"→ 字幕登录态:earshot 扫码登录({own.name};失效重扫 earshot bililogin)")
        return None, own
    remembered = load_state(settings.home).get("cookies_browser")
    if remembered:
        print(f"→ 字幕登录态:{remembered}(上次的选择;免权限路线 earshot bililogin)")
        return remembered, None
    return None, None


def _qr_login_at_need(
    err: SubtitleError,
    url: str,
    cookies_browser: str | None,
    cookies_file: Path | None,
    settings: Settings,
) -> Path | None:
    """字幕失败疑似缺 B站登录态时,当场出二维码扫码重试(交互终端限定)。

    主流结构(gh/biliup/BBDown 同款):要登录的瞬间才要,扫完自动续,不让用户预飞登录命令。
    返回重试用的 cookie 文件;放弃/不适用返回 None(调用方按原错误失败)。
    """
    if cookies_browser is not None or cookies_file is not None:
        return None  # 已带登录态还拉不到,扫码救不了(登录失效重扫走 earshot bililogin)
    if not (_interactive() and is_url(url) and ("bilibili.com" in url or "b23.tv" in url)):
        return None
    print(f"提示: {err}")
    ans = _prompt("B站 AI 字幕需要登录态——现在出二维码扫码并重试?[回车=扫码/n=跳过]", default="y")
    if ans.lower() in ("n", "no"):
        return None
    try:
        return run_login(settings.home)
    except QRLoginError as e:
        print(f"✗ {e}")
        return None


def cmd_bililogin(args: argparse.Namespace, settings: Settings) -> int:
    """B站扫码登录:二维码终端直出,cookie 落自有文件,video/ocr 自动使用。"""
    try:
        path = run_login(settings.home)
    except QRLoginError as e:
        print(f"✗ {e}")
        return EXIT_FAIL
    print(f"✓ 登录态已存 {path}")
    print("→ video/ocr 自动使用;失效(拉不到 ai-zh)时重跑 earshot bililogin")
    return EXIT_OK


def cmd_video(args: argparse.Namespace, settings: Settings) -> int:
    url = args.url
    if not url:
        if not _interactive():
            print("✗ 缺少视频链接:earshot video <url>(或交互模式直接 earshot)")
            return EXIT_FAIL
        clip = _clipboard_text()
        if clip.lower().startswith("http"):
            # 预填剪贴板链接(去追踪参数):所见即所用,回车即取、可退格改
            url = _prompt("视频链接", default=_short_url(clip), prefill=True)
        else:
            url = _prompt("视频链接")
        if not url:
            print("✗ 未提供链接")
            return EXIT_FAIL
    cookies_browser, cookies_file = _resolve_login(args.cookies_from_browser, settings)
    try:
        meta, segments = fetch_video_note(url, cookies_browser, cookies_file)
    except SubtitleError as e:
        # 登录态要用时才要:当场出二维码扫码重试(交互 + B站链接 + 未带登录态才适用)
        retry_file = _qr_login_at_need(e, url, cookies_browser, cookies_file, settings)
        if retry_file is None:
            print(f"✗ {e}")
            return EXIT_FAIL
        try:
            meta, segments = fetch_video_note(url, None, retry_file)
        except SubtitleError as e2:
            print(f"✗ {e2}")
            return EXIT_FAIL
    print(f"→ {meta.title}(UP:{meta.uploader},字幕:{meta.subtitle_lang},{len(segments)} 段)")
    if not segments:
        # 字幕轨 0 条是正确事实(硬字幕烧在画面里),别让用户在这里空手而归——接住最常见的走错路
        print("✗ 该视频无外挂字幕轨(疑似硬字幕烧录)")
        print(f"  → 可改走画面识别:earshot ocr {url}")
        return EXIT_NO_CONTENT
    if not args.title:
        args.title = meta.title  # 视频有正标题,优先于首句截断
    if not args.note:
        args.note = url  # 脚注默认放原文链接,实体页可回跳
    note_meta = NoteMeta(
        started_at=datetime.now(),
        duration_s=meta.duration_s,
        device=meta.uploader,
        source="video",
        note=args.note,
        source_url=meta.url,
    )
    return _run_pipeline(segments, note_meta, args, settings, chapter_breaks=meta.chapter_starts)


def cmd_ocr(args: argparse.Namespace, settings: Settings) -> int:
    target = args.path_or_url
    if not target:
        if not _interactive():
            print("✗ 缺少视频路径或链接:earshot ocr <file|url>(或交互模式直接 earshot)")
            return EXIT_FAIL
        clip = _clipboard_text()
        if clip.lower().startswith("http"):
            target = _prompt("视频路径或链接", default=_short_url(clip), prefill=True)
        else:
            target = _prompt("视频路径或链接(本地文件 / B站链接)")
        if not target:
            print("✗ 未提供视频路径或链接")
            return EXIT_FAIL
    url_mode = is_url(target)
    title, uploader, source_url = "", "-", ""
    if not url_mode:  # 本地文件先校验存在性(免费检查,先于引擎构建与报「引擎未安装」)
        video_path = Path(target).expanduser()
        if not video_path.is_file():
            print(f"✗ 文件不存在: {video_path}")
            return EXIT_FAIL
        title = video_path.stem
    try:
        engine = make_rapidocr_engine()  # 引擎先建:未装 [ocr] extra 时尽早失败,别等下载完
    except HardsubError as e:
        print(f"✗ {e}")
        return EXIT_FAIL

    tmp_dir = settings.home / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    if url_mode:
        cookies_file = None
        if not args.cookies_from_browser:  # 显式旗标优先;否则扫码登录的 cookie 文件顶上
            own = cookie_path(settings.home)
            if own.is_file():
                cookies_file = own
        try:
            dl = download_video(target, tmp_dir, cookies_browser=args.cookies_from_browser, cookies_file=cookies_file)
        except HardsubError as e:
            print(f"✗ {e}")
            return EXIT_FAIL
        video_path = dl.path
        title, uploader, source_url = dl.title, dl.uploader, target
        print(f"→ 已下载:{title}(UP:{uploader})")
    print(f"→ 硬字幕 OCR 中({args.fps}fps,区域 {args.region})…")

    def _progress(done: int, total: int) -> None:
        print(f"\r→ OCR 中… {done}/{total} 帧({done / total * 100:3.0f}%)", end="", flush=True)

    last_text = ""

    def _show(frame: FrameOcr) -> None:
        # 实时字幕上屏(listen 同款):新字幕行出现即回显,不用等整片跑完才知道内容对不对
        nonlocal last_text
        if not frame.text or frame.text == last_text:
            return
        last_text = frame.text
        print(f"\r\033[K  ↪ {frame.text}", flush=True)  # 清掉进度行再上屏,进度随后 \r 重绘

    try:
        duration_s, segments = extract_hardsub(
            video_path,
            tmp_dir,
            fps=args.fps,
            region=args.region,
            min_score=args.min_score,
            engine=engine,
            on_progress=_progress,
            on_frame=_show,
        )
        print()
        if not args.title:
            args.title = title
        if not args.note:
            args.note = source_url or f"本地文件 {video_path.name}"
        note_meta = NoteMeta(
            started_at=datetime.now(),
            duration_s=duration_s,
            device=uploader,
            source="ocr",
            note=args.note,
            source_url=source_url,
        )
        return _run_pipeline(segments, note_meta, args, settings)
    finally:
        if url_mode:
            video_path.unlink(missing_ok=True)  # URL 模式不留全片(磁盘紧张;确认/放弃已在上方完成)


def cmd_deliver(args: argparse.Namespace, settings: Settings) -> int:
    md_path = args.file
    if not md_path.is_file():
        print(f"✗ 文件不存在: {md_path}")
        return EXIT_FAIL
    md = md_path.read_text(encoding="utf-8")
    title = args.title
    if not title:
        first = next((ln[2:].strip() for ln in md.splitlines() if ln.startswith("# ")), "")
        title = first or md_path.stem
    tags = args.tag if args.tag else ["剪藏"]  # 手动补投无来源信息,用通用 tag
    if args.deliver == "none":
        print("跳过投递(--deliver none)")
        return EXIT_OK
    return _do_deliver(title, md, md_path, tags, args.deliver, args.webhook, settings)


def cmd_devices(_args: argparse.Namespace, _settings: Settings) -> int:
    devices = list_capture_devices()
    if not devices:
        print("未发现任何输入设备")
        return EXIT_FAIL
    print("输入设备(★=环回):")
    for name, is_loopback in devices:
        mark = "★" if is_loopback else " "
        print(f" {mark} {name}")
    hint = blackhole_missing_hint()
    if hint:
        print(f"\n提示: {hint}")
    return EXIT_OK


def cmd_doctor(_args: argparse.Namespace, settings: Settings) -> int:
    ok = True

    def check(label: str, fine: bool, fix: str = "") -> None:
        nonlocal ok
        ok = ok and fine
        print(f"{'✓' if fine else '✗'} {label}" + ("" if fine else f"  → {fix}"))

    check("ffmpeg(系统或内置)", ffmpeg_available(), "重装 earshot 依赖(imageio-ffmpeg 应自带)")
    try:
        import rapidocr  # noqa: F401,PLC0415 轻量探测:不实例化,doctor 不加载模型

        print("✓ OCR 引擎(RapidOCR,硬字幕提取)")
    except ImportError:
        # 可选能力,缺失不算失败:降级为提示
        print('○ OCR 引擎:未安装,硬字幕提取(earshot ocr)需 uv tool install "earshot-cli[ocr]"')
    try:
        devices = list_capture_devices()
        loopbacks = [n for n, lb in devices if lb]
        mac_hint = blackhole_missing_hint()
        if loopbacks:
            print(f"✓ 采集设备({len(loopbacks)} 个环回)")
        elif mac_hint is not None:
            # 麦录兜底存在,不算失败:降级为提示
            print(f"○ 采集设备:无环回,listen 将退回麦克风收音。{mac_hint}")
        else:
            check("采集设备", False, "无环回设备,检查系统音频")
    except Exception as e:  # soundcard 底层异常族不稳定,收口
        check("采集设备", False, f"soundcard 枚举失败: {e}")
    from earshot.models import missing_models, missing_stream_models

    missing = missing_models(settings.model_root)
    if missing:
        print(f"○ 模型:{len(missing)} 个缺失,首次转写时自动下载(~230MB,hf-mirror)")
    else:
        print("✓ 模型(SenseVoice int8 + silero VAD)")
    stream_missing = missing_stream_models(settings.model_root)
    if stream_missing:
        print(f"○ 实时粗稿模型:{len(stream_missing)} 个缺失,首次 earshot listen 自动补齐(~190MB,缺则字幕退回仅终稿)")
    else:
        print("✓ 实时粗稿模型(流式 zipformer,实时字幕两遍识别)")
    check(
        "exomind 投递(API 凭据或 CLI)",
        bool(settings.exomind_api_key) or shutil.which("exomind") is not None,
        "exomind login 生成 ~/.exomind/config.json,或 npm i -g exomind,或 --deliver webhook/none",
    )
    print("\n全部通过 ✓" if ok else "\n存在未通过项 ✗")
    return EXIT_OK if ok else EXIT_FAIL


def cmd_clean(args: argparse.Namespace, settings: Settings) -> int:
    """清理超过 N 天的 outbox 笔记与 tmp 录音。"""
    import time as _time

    cutoff = _time.time() - args.days * 86400
    removed = 0
    for folder in (settings.outbox, settings.home / "tmp"):
        if not folder.is_dir():
            continue
        for f in folder.iterdir():
            if f.is_file() and f.stat().st_mtime < cutoff:
                f.unlink()
                removed += 1
    print(f"已清理 {removed} 个超过 {args.days} 天的文件(outbox + tmp)")
    return EXIT_OK


def cmd_me(_args: argparse.Namespace, settings: Settings) -> int:
    """显示凭据状态与服务连通性(与 wxpub/emcli me 对齐)。"""
    print(f"服务地址:{settings.exomind_base_url}")
    if not settings.exomind_api_key:
        print("凭据:未配置(earshot login,或设 EXOMIND_API_KEY 环境变量)")
        return EXIT_FAIL
    key = settings.exomind_api_key
    masked = f"{key[:8]}…{key[-4:]}" if len(key) > 12 else key
    print(f"凭据:{masked}")
    if verify_key(settings.exomind_base_url, key):
        # 设备流签发的是长期 API Key(无 expires_at),与 wxpub 委托票的 15 分钟 TTL 不同——
        # 一致性口径对齐 wxpub me 的 sk_ 分支:「长期有效」;失效才需要重登
        print("凭据状态:有效(长期 API Key,无到期时间)")
        return EXIT_OK
    print("凭据状态:无效或服务不可达(重登用: earshot login --force)")
    return EXIT_FAIL


def cmd_login(args: argparse.Namespace, settings: Settings) -> int:
    """设备流登录 exomind:已有凭据探活仍有效则直接返回(与 emcli/wxpub 同款智能登录)。"""
    base_url = args.base_url
    if not args.force and settings.exomind_api_key:
        existing_base = settings.exomind_base_url or base_url
        if verify_key(existing_base, settings.exomind_api_key):
            print(f"✓ 凭据仍有效({existing_base}),未重新登录。强制重登用: earshot login --force")
            return EXIT_OK
    print(f"连接 exomind:{base_url}")
    print("设备登录:")
    api_key = device_login(base_url)
    if not verify_key(base_url, api_key):
        print("✗ 拿到的凭据探活失败,未写入配置;请重试 earshot login")
        return EXIT_FAIL
    path = save_credentials(base_url, api_key)
    print(f"✓ 登录成功,凭据已写入 {path}")
    print("  投递与云端转写(--engine server)现在可用")
    return EXIT_OK


def cmd_update(args: argparse.Namespace, settings: Settings) -> int:
    """替换 API Key:已拿到新 key(exomind 管理端复制)时本地换上。

    只管替换,不管新 key 怎么来——获取凭据走 login 的设备流。探活不通过不写入
    (与 cmd_login 同款纪律,避免无效 key 覆盖现有有效配置)。
    """
    key = args.api_key
    if not key:
        key = _prompt("新 API Key(回车取消)")
    if not key:
        print("未提供凭据,未改动。")
        return EXIT_OK
    base_url = settings.exomind_base_url or DEFAULT_EXOMIND_BASE_URL
    if not verify_key(base_url, key):
        print(f"✗ 凭据探活失败({base_url}),未写入;确认 key 有效后重试")
        return EXIT_FAIL
    path = save_credentials(base_url, key)
    masked = f"{key[:8]}…{key[-4:]}" if len(key) > 12 else key
    print(f"✓ 凭据已替换:{masked}")
    print(f"  已写入 {path}")
    return EXIT_OK


def cmd_logout(_args: argparse.Namespace, _settings: Settings) -> int:
    """清除本地凭据(保留 base_url);~/.exomind/config.json 三家共用,登出影响一并说清。"""
    path = clear_credentials()
    if path is None:
        print("未登录(本地无凭据),无需登出。")
        return EXIT_OK
    print(f"✓ 已登出,本地凭据已清除({path})")
    print("  服务器地址保留;重新登录: earshot login")
    print("  注意: ~/.exomind/config.json 由 earshot/exomind-cli/fireCut 共享,它们的调用也会失效")
    print("  服务端吊销该 key 请到 exomind 管理端(account 页)操作")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = load_settings()
    handlers = {
        "listen": cmd_listen,
        "audio": cmd_audio,
        "video": cmd_video,
        "ocr": cmd_ocr,
        "deliver": cmd_deliver,
        "login": cmd_login,
        "bililogin": cmd_bililogin,
        "update": cmd_update,
        "logout": cmd_logout,
        "me": cmd_me,
        "devices": cmd_devices,
        "doctor": cmd_doctor,
        "clean": cmd_clean,
    }
    if args.command == "help":
        if args.topic:
            # 复用 argparse 自己的 -h 渲染:earshot help listen ≡ earshot listen --help
            try:
                parser.parse_args([args.topic, "--help"])
            except SystemExit as exc:
                return int(exc.code or 0)
        parser.print_help()
        return EXIT_OK
    if args.command is None:
        if not _interactive():
            parser.print_help()
            return EXIT_FAIL
        menu = "earshot 模式 [1]视频字幕 [2]听录 [3]本地音视频转写 [4]硬字幕OCR(回车=1;输入 q 退出)"
        choice = _prompt(menu, default="1")
        if choice == "q":
            return EXIT_OK
        mapping = {"1": "video", "2": "listen", "3": "audio", "4": "ocr"}
        sub = mapping.get(choice)
        if sub is None:
            print(f"✗ 无效选择: {choice}")
            return EXIT_FAIL
        args = parser.parse_args([sub])  # 取该子命令的默认值
    try:
        return int(handlers[args.command](args, settings))
    except (KeyboardInterrupt, EOFError):
        # Ctrl-C 语义 =「点完成」或「不等了」,不该以 traceback 收场
        print("\n(已中断)")
        return 130


if __name__ == "__main__":
    sys.exit(main())
