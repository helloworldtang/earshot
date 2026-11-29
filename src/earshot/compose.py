"""转写段 → Markdown 笔记:分段、标题、元信息脚注、outbox 落盘。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

from earshot.transcribe import Segment

PARAGRAPH_GAP_S = 2.5  # 段间隔超过此值即换段(自然段)
PARAGRAPH_MAX_CHARS = 400  # 单段上限,超出在句号处拆(口播字幕无长停顿时的兜底)
SENTENCE_MAX_CHARS = 60  # 句长预算:连续无句号超过该字数,强制断句
TITLE_MAX_CHARS = 40

SOURCE_LABELS = {"listen": "旁听录音", "audio": "音频文件", "video": "视频字幕", "ocr": "硬字幕OCR"}

# 粉丝互动话术(求三连/关注/下期再见):不是知识内容,入库只会污染实体抽取。
# 严格模式控制误杀:须「命中模式 且 整段 ≤50 字」才丢(知识视频真讨论"点赞机制"时多为长句)。
CTA_MAX_CHARS = 50
CTA_PATTERNS = (
    re.compile(r"三连|投币"),
    re.compile(r"点赞.{0,8}(收藏|关注|转发|加购)"),
    re.compile(r"(关注|订阅).{0,6}(我|频道|账号|公众号)"),
    re.compile(r"下期(再?见|再见)|不见不散|不迷路"),
    re.compile(r"(谢谢|感谢)观看"),
)


def drop_cta(segments: list[Segment]) -> list[Segment]:
    """滤除粉丝互动话术段(纯函数,listen/audio/video/ocr 四路统一)。"""
    return [s for s in segments if not _is_cta(s.text)]


def _is_cta(text: str) -> bool:
    t = text.strip()
    return len(t) <= CTA_MAX_CHARS and any(p.search(t) for p in CTA_PATTERNS)


REPLAY_SIMILARITY = 0.85  # 重听折叠主通道阈值:两轮 ASR 同音字各错各的,实测相似度 0.88~0.98;同内容直读 ~1.0
REPLAY_CONTAINMENT = 0.9  # 碎片兜底通道阈值:主通道无窗可折时,单段 ≥90% 包含在旧候选里也算重复
REPLAY_MIN_NEW_CHARS = 4  # 碎片通道下限:过短的段(单字应答)不按包含度折,防误吞泛用短语
REPLAY_LOOKBACK = 30  # 往前比对的保留段窗口(个)
REPLAY_WINDOW_S = 600.0  # 且距上一保留段不超过该秒数——更早的重放/呼应不折叠
REPLAY_JOIN_MAX = 3  # 边界错位容忍:两轮 VAD 切分不同,新/旧两侧各允许 1~3 个连续段拼接对齐
REPLAY_BUFFER = REPLAY_JOIN_MAX  # 缓存未定性新段的上限,攒满才放行最老一段(等跨段对齐窗口)


_REPLAY_PUNCT = re.compile(r"[\s，。、；：？?!,.·…—（）()「」『』\"']+")


def collapse_replays(segments: list[Segment]) -> tuple[list[Segment], int]:
    """折叠重听/循环播放产生的重复段(纯函数,listen/audio 路线用):首遍保留,
    重复段折成留痕标记行,返回 (新段列表, 折叠段数)。

    外放收音时短视频自动循环、或用户觉得前文转得差而重听,都会把同内容再录
    一遍。两轮 ASR 错误不重合(同音字各错各的),精确匹配抓不住,按去标点
    文本的相似度比对(difflib)。三层判定:①主通道——新侧「最近 1~3 段」
    后缀窗 × 旧侧 1~3 连段拼接,整段 ratio ≥ 0.85 择优折叠;②碎片兜底——
    主通道无窗可折时,单段 ≥90% 包含在旧候选里(VAD 把句子切得更碎)也折;
    ③放行终检——段被保留前 solo 补测一次(缓存头被尾部连折叠饿着排不上队
    的孤儿,放行瞬间必被测到)。切分边界不同,新/旧两侧各允许 1~3 段拼接
    对齐。只删冗余不删信息:讲课刻意重复、歌词副歌折叠后仍留「重复 N 段
    已折叠」标记可查。
    """
    out: list[Segment] = []  # 输出:真段 + 折叠标记段
    ref: list[Segment] = []  # 参与比对的真段(标记段不入,防标记文本自己撞上相似度)
    pending: list[Segment] = []  # 尚未定性的新段:单段判不了时等跨段窗口
    n_folded = 0
    run = 0  # 当前连着的折叠段数
    run_start = 0.0
    run_end = 0.0

    def _norm(text: str) -> str:
        return _REPLAY_PUNCT.sub("", text)

    def _flush_run() -> None:
        nonlocal run
        if run:
            out.append(Segment(start_s=run_start, end_s=run_end, text=f"(重听/循环播放,重复 {run} 段已折叠)"))
            run = 0

    def _keep(seg: Segment) -> None:
        nonlocal n_folded, run, run_start, run_end
        # 放行前 solo 终检(第三道):缓存头可能在尾部连折叠时饿着排不到队,
        # 放行瞬间补测一次——是重复就折,别让孤儿原样溜进笔记
        joined = _norm(seg.text)
        if joined and (
            _best_old_ratio(joined, seg.start_s) >= REPLAY_SIMILARITY or _contained_in_old(joined, seg.start_s)
        ):
            n_folded += 1
            if run == 0:
                run_start = seg.start_s
            run += 1
            run_end = seg.end_s
            return
        _flush_run()  # 连着的折叠被真内容打断,标记行落在真内容之前
        out.append(seg)
        ref.append(seg)

    def _best_old_ratio(joined_new: str, start_s: float) -> float:
        """joined_new 对旧保留内容(1~3 连段拼接,近窗优先)的最高相似度(主通道)。"""
        if not ref or start_s - ref[-1].end_s > REPLAY_WINDOW_S:
            return 0.0
        recent = [_norm(s.text) for s in ref[-REPLAY_LOOKBACK:]]
        best = 0.0
        for i in range(len(recent) - 1, -1, -1):  # 从最近往前扫,循环重放首轮即高命中
            acc = ""
            for w in range(1, REPLAY_JOIN_MAX + 1):
                if i + w > len(recent):
                    break
                acc = acc + recent[i + w - 1]
                r = SequenceMatcher(None, joined_new, acc).ratio()
                if r > best:
                    best = r
        return best

    def _contained_in_old(joined_new: str, start_s: float) -> bool:
        """碎片兜底通道:新段几乎整体包含在旧候选里(且不长于它)——VAD 把句子
        切得更碎时,整段 ratio 不够但包含度够。「新段更长」不适用:新长句偶然
        含旧短句是真内容,不能吞(方向门)。"""
        if not ref or start_s - ref[-1].end_s > REPLAY_WINDOW_S:
            return False
        if len(joined_new) < REPLAY_MIN_NEW_CHARS:
            return False
        recent = [_norm(s.text) for s in ref[-REPLAY_LOOKBACK:]]
        for i in range(len(recent) - 1, -1, -1):
            acc = ""
            for w in range(1, REPLAY_JOIN_MAX + 1):
                if i + w > len(recent):
                    break
                acc = acc + recent[i + w - 1]
                if len(joined_new) > len(acc):
                    continue
                matched = sum(b.size for b in SequenceMatcher(None, joined_new, acc).get_matching_blocks())
                if matched / len(joined_new) >= REPLAY_CONTAINMENT:
                    return True
        return False

    def _fold_suffix(k: int) -> None:
        nonlocal n_folded, run, run_start, run_end
        n_folded += k
        if run == 0:
            run_start = pending[len(pending) - k].start_s
        run += k
        run_end = pending[-1].end_s
        del pending[len(pending) - k :]

    def _classify_pending() -> None:
        nonlocal n_folded, run, run_start, run_end
        while pending:
            # 主通道:新侧取「最近 1~3 段」后缀窗、旧侧 1~3 连段拼接,各算相似度取最优。
            # 判定锚在最新内容上,缓存头里等着的上一轮尾段不会被新窗连坐折叠
            best_k, best_r = 0, 0.0
            for k in range(1, min(REPLAY_JOIN_MAX, len(pending)) + 1):
                window = pending[len(pending) - k :]
                joined = "".join(_norm(s.text) for s in window)
                if not joined:
                    continue
                r = _best_old_ratio(joined, window[0].start_s)
                if r > best_r:
                    best_k, best_r = k, r
            if best_k and best_r >= REPLAY_SIMILARITY:
                _fold_suffix(best_k)
                continue
            # 碎片兜底通道:主通道无窗可折时,单段几乎整体包含在旧内容里也算重复。
            # 不与主通道竞争择优(会拆散本可成立的跨段对齐),只在主通道失败后兜底
            tail = _norm(pending[-1].text)
            if tail and _contained_in_old(tail, pending[-1].start_s):
                _fold_suffix(1)
                continue
            if len(pending) >= REPLAY_BUFFER:
                _keep(pending.pop(0))  # 攒满仍判不了:放行最老一段,其余继续等窗口
            else:
                return  # 段数不足,等下一段来了再试(可能要跨段拼)

    for seg in segments:
        pending.append(seg)
        _classify_pending()
    while pending:  # 收尾:逐段放行,每放行一段就重判一次(余段可能以它为比对锚)
        _keep(pending.pop(0))
        _classify_pending()
    _flush_run()
    out.sort(key=lambda s: s.start_s)  # 标记行按折叠区起点归位(缓存放行不改变时间轴)
    merged: list[Segment] = []
    for seg in out:  # 排序后才相邻的折叠标记(缓存放行错位所致)并成一行
        if seg.text.startswith("(重听/循环播放") and merged and merged[-1].text.startswith("(重听/循环播放"):
            prev = merged[-1]
            a = int(str(prev.text).split("重复 ")[1].split(" 段")[0])
            b = int(str(seg.text).split("重复 ")[1].split(" 段")[0])
            merged[-1] = Segment(
                start_s=prev.start_s, end_s=max(prev.end_s, seg.end_s), text=f"(重听/循环播放,重复 {a + b} 段已折叠)"
            )
        else:
            merged.append(seg)
    return merged, n_folded


@dataclass(frozen=True, slots=True)
class NoteMeta:
    """笔记元信息(渲染进脚注)。

    Attributes:
        started_at: 录音开始时间。
        duration_s: 音频时长(秒)。
        device: 采集设备名(audio 文件模式为 ``-``)。
        source: ``listen`` 或 ``audio``。
        note: 来源备注(如"B站·xx视频"),可为空。
    """

    started_at: datetime
    duration_s: float
    device: str
    source: str
    note: str
    source_url: str = ""  # 原文链接(video 路线=视频 URL),投递时传服务端作 source_url 留痕


def group_paragraphs(
    segments: list[Segment],
    gap_s: float = PARAGRAPH_GAP_S,
    chapter_breaks: list[float] | None = None,
) -> list[list[Segment]]:
    """聚段为自然段:章节边界 > 时间间隔 > 长度兜底。

    Args:
        segments: 时间排序的转写段。
        gap_s: 相邻段时间间隔超过该值则分段。
        chapter_breaks: 视频章节起点(秒,B站章节标记),跨过即强制换段。

    Returns:
        段的列表(每个元素是一个自然段);单段不超过 PARAGRAPH_MAX_CHARS 字(句号处拆)。
    """
    chapters = sorted(chapter_breaks or [])
    paragraphs: list[list[Segment]] = []
    for seg in segments:
        make_new = not paragraphs or seg.start_s - paragraphs[-1][-1].end_s > gap_s
        if not make_new and chapters and paragraphs:
            prev_start = paragraphs[-1][0].start_s  # 现段起点跨过章节边界而本段首未跨 → 新段
            make_new = any(prev_start < cb <= seg.start_s for cb in chapters)
        if make_new:
            paragraphs.append([seg])
        else:
            paragraphs[-1].append(seg)

    result: list[list[Segment]] = []
    for para in paragraphs:
        if sum(len(s.text) for s in para) <= PARAGRAPH_MAX_CHARS:
            result.append(para)
            continue
        current: list[Segment] = []
        current_chars = 0
        for s in para:  # 超长段在句号处拆(口播字幕无长停顿时的兜底)
            current.append(s)
            current_chars += len(s.text)
            if current_chars >= PARAGRAPH_MAX_CHARS and s.text.rstrip().endswith(("。", "?", "!", "！", "？")):
                result.append(current)
                current = []
                current_chars = 0
        if current:
            result.append(current)
    return result


SENTENCE_END_GAP_S = 0.8  # 段间隔超过此值视为一句话说完
_PUNCT_ENDINGS = "。！？；，、,.!?;:"


def add_punctuation(segments: list[Segment]) -> list[Segment]:
    """按时间轴给无标点转写恢复标点(B站 AI 字幕原文无标点;SenseVoice 已有,自动跳过)。

    规则:段尾已有标点不动;与下段时间间隔大→句号(问句语气词→问号),小→逗号;末段补句号。
    句长预算:连续无句号超过 SENTENCE_MAX_CHARS 字时强制断句(口播字幕行间隔密集,
    固定间隔阈值会漏断,产生超长逗号串)。

    Args:
        segments: 时间排序的转写段。

    Returns:
        补齐标点的新 Segment 列表(原列表不改)。
    """
    out: list[Segment] = []
    chars_since_period = 0
    for i, seg in enumerate(segments):
        text = seg.text.strip()
        if not text:
            continue
        chars_since_period += len(text)
        if text[-1] in _PUNCT_ENDINGS:
            if text[-1] in "。！？!?":
                chars_since_period = 0
        elif i + 1 < len(segments):
            gap = segments[i + 1].start_s - seg.end_s
            if gap > SENTENCE_END_GAP_S or chars_since_period >= SENTENCE_MAX_CHARS:
                text += "？" if text[-1] in ("吗", "呢", "吧") else "。"
                chars_since_period = 0
            else:
                text += "，"
        else:
            text += "？" if text[-1] in ("吗", "呢", "吧") else "。"
            chars_since_period = 0
        out.append(Segment(start_s=seg.start_s, end_s=seg.end_s, text=text))
    return out


def derive_title(segments: list[Segment], override: str | None = None) -> str:
    """标题:``--title`` 覆盖优先,否则取首个非空段截断。

    Returns:
        标题文本;无任何内容时返回 ``"(无语音内容)"``。
    """
    if override:
        return override.strip()
    first = next((s.text.strip() for s in segments if s.text.strip()), "")
    first = first.rstrip(_PUNCT_ENDINGS)
    if not first:
        return "(无语音内容)"
    if len(first) > TITLE_MAX_CHARS:
        return first[:TITLE_MAX_CHARS].rstrip() + "…"
    return first


def format_duration(seconds: float) -> str:
    """时长人性化:``1时02分03秒`` / ``12分34秒`` / ``45秒``。"""
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}时{m:02d}分{s:02d}秒"
    if m:
        return f"{m}分{s:02d}秒"
    return f"{s}秒"


def slugify(title: str) -> str:
    """标题 → 文件名安全片段(保留中文/字母/数字,其余折叠为 ``-``)。"""
    slug = re.sub(r"[^\w一-鿿]+", "-", title).strip("-")
    slug = slug[:30].strip("-")
    return slug or "note"


def render_markdown(meta: NoteMeta, paragraphs: list[str], title: str) -> str:
    """渲染完整 Markdown 笔记。

    Args:
        meta: 元信息。
        paragraphs: 已拼接好的自然段文本列表。
        title: 笔记标题(同时用于投递侧 ``--title``)。

    Returns:
        Markdown 字符串,含元信息脚注。
    """
    source_label = SOURCE_LABELS.get(meta.source, meta.source)
    lines = [f"# {title}", ""]
    for para in paragraphs:  # Markdown 相邻行会合并同段,段落间必须空行
        lines.append(para)
        lines.append("")
    lines += [
        "",
        "---",
        "",
        f"- 来源: {source_label}",
        f"- 开始: {meta.started_at.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 时长: {format_duration(meta.duration_s)}",
        f"- 设备: {meta.device}",
    ]
    if meta.note:
        lines.append(f"- 备注: {meta.note}")
    return "\n".join(lines).strip() + "\n"


def outbox_path(outbox: Path, started_at: datetime, title: str) -> Path:
    """outbox 文件路径:``YYYYMMDD-HHMMSS-<slug>.md``。"""
    return outbox / f"{started_at.strftime('%Y%m%d-%H%M%S')}-{slugify(title)}.md"
