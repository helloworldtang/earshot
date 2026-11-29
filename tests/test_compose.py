"""compose 模块单测:分段/标题/时长/渲染/outbox 路径。"""

from datetime import datetime
from pathlib import Path

from earshot.compose import (
    NoteMeta,
    add_punctuation,
    collapse_replays,
    derive_title,
    drop_cta,
    format_duration,
    group_paragraphs,
    outbox_path,
    render_markdown,
    slugify,
)
from earshot.transcribe import Segment


def _seg(start: float, end: float, text: str) -> Segment:
    return Segment(start_s=start, end_s=end, text=text)


def _replay_segs(texts: list[str], gap_s: float = 10.0) -> list[Segment]:
    return [_seg(i * gap_s, i * gap_s + gap_s - 1.0, t) for i, t in enumerate(texts)]


def test_group_paragraphs_splits_on_gap() -> None:
    segs = [
        _seg(0.0, 2.0, "第一句。"),
        _seg(2.5, 5.0, "第二句,间隔 0.5s 同段。"),
        _seg(10.0, 12.0, "间隔 5s,另起一段。"),
    ]
    groups = group_paragraphs(segs)
    assert len(groups) == 2
    assert [s.text for s in groups[0]] == ["第一句。", "第二句,间隔 0.5s 同段。"]
    assert groups[1][0].text.startswith("间隔")


def test_group_paragraphs_empty() -> None:
    assert group_paragraphs([]) == []


def test_derive_title_override_wins() -> None:
    assert derive_title([_seg(0, 1, "随便")], "自定义标题") == "自定义标题"


def test_derive_title_truncates_long_first_segment() -> None:
    long_text = "这是一段非常长的开场白" * 5
    title = derive_title([_seg(0, 5, long_text)])
    assert len(title) == 41  # 40 字 + 省略号
    assert title.endswith("…")


def test_derive_title_no_content() -> None:
    assert derive_title([]) == "(无语音内容)"
    assert derive_title([_seg(0, 1, "   ")]) == "(无语音内容)"


def test_add_punctuation_by_timing() -> None:
    segs = [
        _seg(0.0, 2.0, "想理解递归"),  # 与下一段间隔 0.2s → 逗号
        _seg(2.2, 4.0, "你得先理解递归"),  # 与下一段间隔 1.5s → 句号
        _seg(5.5, 7.0, "这句话像个玩笑"),  # 末段 → 句号
    ]
    out = add_punctuation(segs)
    assert [s.text for s in out] == ["想理解递归，", "你得先理解递归。", "这句话像个玩笑。"]


def test_add_punctuation_sentence_budget_forces_period() -> None:
    # 口播字幕密集场景:行间隔全 < 0.8s,靠句长预算强制断句
    texts = ["连续口播没有停顿" * 5 for _ in range(4)]  # 每段 30 字
    segs = []
    t = 0.0
    for tx in texts:
        segs.append(_seg(t, t + 2.8, tx))
        t += 3.0  # 间隔 0.2s
    out = add_punctuation(segs)
    marks = [s.text[-1] for s in out]
    # 60 字预算:第 2 段(累计 60 字)起强制句号
    assert marks[0] == "，"
    assert "。" in marks


def test_group_paragraphs_by_chapter_breaks() -> None:
    segs = [
        _seg(0.0, 9.0, "第一章节内容。"),  # 章节起点 60s,此处按间隔聚合
        _seg(9.2, 19.0, "仍在第一章。"),
        _seg(19.2, 29.0, "第二章开始。"),
    ]
    groups = group_paragraphs(segs, chapter_breaks=[15.0])
    assert len(groups) == 2
    assert groups[0][0].text.startswith("第一章节")
    assert groups[1][0].text.startswith("第二章")


def test_group_paragraphs_splits_overlong_paragraph() -> None:
    from earshot.compose import PARAGRAPH_MAX_CHARS

    segs = [_seg(i * 2.0, i * 2.0 + 1.9, f"第{i}句完整的话。") for i in range(80)]  # ~720 字,远超上限
    groups = group_paragraphs(segs)
    assert len(groups) > 1
    assert all(sum(len(s.text) for s in g) < PARAGRAPH_MAX_CHARS + 30 for g in groups)


def test_add_punctuation_question_particle() -> None:
    segs = [_seg(0, 1, "什么是递归呢"), _seg(2.0, 3, "往下看")]
    out = add_punctuation(segs)
    assert out[0].text == "什么是递归呢？"  # 间隔 1s>0.8 且语气词结尾 → 问号


def test_add_punctuation_skips_already_punctuated() -> None:
    segs = [_seg(0, 2, "今天讲递归。"), _seg(2.5, 4, "先看定义。")]
    out = add_punctuation(segs)
    assert [s.text for s in out] == ["今天讲递归。", "先看定义。"]  # 原样不动(SenseVoice 路径)


def test_add_punctuation_original_list_untouched() -> None:
    segs = [_seg(0, 1, "无标点"), _seg(1.5, 2, "尾巴")]
    add_punctuation(segs)
    assert segs[0].text == "无标点"  # 不可变:返回新列表
    assert format_duration(45) == "45秒"
    assert format_duration(754) == "12分34秒"
    assert format_duration(3723) == "1时02分03秒"


def test_slugify_keeps_cjk() -> None:
    assert slugify("知识飞轮:复利回路!") == "知识飞轮-复利回路"
    assert slugify("///") == "note"


def test_render_markdown_contains_footer() -> None:
    meta = NoteMeta(
        started_at=datetime(2026, 10, 30, 14, 0, 3),
        duration_s=754,
        device="BlackHole 2ch",
        source="listen",
        note="B站·第3期",
    )
    md = render_markdown(meta, ["第一段。", "第二段。"], title="测试标题")
    assert md.startswith("# 测试标题")
    assert "- 来源: 旁听录音" in md
    assert "- 开始: 2026-10-30 14:00:03" in md
    assert "- 时长: 12分34秒" in md
    assert "- 设备: BlackHole 2ch" in md
    assert "- 备注: B站·第3期" in md
    assert "第一段。" in md and "第二段。" in md


def test_render_markdown_omits_empty_note() -> None:
    meta = NoteMeta(started_at=datetime(2026, 1, 1), duration_s=10, device="-", source="audio", note="")
    md = render_markdown(meta, ["正文"], title="t")
    assert "备注" not in md


def test_outbox_path_pattern(tmp_path: Path) -> None:
    path = outbox_path(tmp_path, datetime(2026, 10, 30, 9, 5, 7), "知识飞轮入门")
    assert path == tmp_path / "20261030-090507-知识飞轮入门.md"


def test_drop_cta_removes_fan_interaction_lines() -> None:
    segments = [
        Segment(0.0, 3.0, "如果喜欢我们的影片，请一键三连支持我们。"),
        Segment(4.0, 8.0, "今天讲讲注意力机制的三个关键设计。"),
        Segment(9.0, 12.0, "关注我，下期再见。"),
        Segment(13.0, 16.0, "点赞、收藏、转发一条龙。"),
    ]
    kept = drop_cta(segments)
    assert [s.text for s in kept] == ["今天讲讲注意力机制的三个关键设计。"]


def test_drop_cta_keeps_long_content_mentioning_keywords() -> None:
    # 严格模式:真讨论"点赞机制"的长句(>50字)不丢,只有短促话术才丢
    long_text = "短视频平台的点赞机制本质是一套正反馈系统，" + "冷启动期的数据表现会被算法持续放大，" * 5
    segments = [Segment(0.0, 30.0, long_text)]
    assert drop_cta(segments) == segments


def test_drop_cta_empty_when_all_cta() -> None:
    segments = [Segment(0.0, 2.0, "谢谢观看"), Segment(3.0, 5.0, "一键三连")]
    assert drop_cta(segments) == []


# ---- 重听/循环折叠(collapse_replays,listen/audio 路线专用)----


def test_collapse_replays_misaligned_second_pass_fully_folded() -> None:
    """质量点(用户实录回归):两轮同内容、ASR 错误不重合且 VAD 边界错位——
    第二轮全折叠、首遍逐字保留、单一标记并按时间轴归位。"""
    r1 = [
        "差距真的很大。第一个段位，青铜段位天天跟着豆包deps唠嗑，聊完，觉得AI无所不能，然后觉得自己。",
        "也跟着无所不能了。",
        "第二个段位，白银段位。",
        "唱gPTcloud见面来轮流宠幸。",
        "第五个段位，王者段位直接开AI公司，模型还没训练出来，估值已经几十亿美元。",
        "你现在是哪个段位？",
        "评论区来聊聊吧。",
    ]
    r2 = [
        "现在的AI从业者段位差距真的很大。第一个段位，青铜段位天天跟着豆包deps唠嗑，聊完觉得AI5。",
        "无所不能，然后觉得自己也跟着无所不能了。",
        "第二个段位，白银段位。",
        "畅的gPcloud见面来轮流宠幸。",
        "第五个段位。",
        "王者段位直接开AI公司，模型还没训练出来，估值已经几十亿美元。",
        "你现在是哪个段位？",
        "评论区来聊聊吧。",
    ]
    out, n = collapse_replays(_replay_segs(r1 + r2))
    assert n == len(r2)  # 第二轮全折叠
    assert [s.text for s in out[: len(r1)]] == r1  # 首遍逐字保留
    marks = [s for s in out if s.text.startswith("(重听/循环播放")]
    assert len(marks) == 1 and f"重复 {len(r2)} 段已折叠" in marks[0].text
    assert marks[0].start_s >= _replay_segs(r1)[-1].start_s  # 标记时间位在第一遍之后


def test_collapse_replays_exact_loop_keeps_first_round_only() -> None:
    """质量点:同文本精确循环(短视频自动循环)——只留第一遍,其余并成一个标记。"""
    texts = ["今天讲光合作用。", "光反应发生在类囊体膜上。"]
    out, n = collapse_replays(_replay_segs(texts * 3))
    assert n == 4  # 第 2、3 轮全部
    assert [s.text for s in out if not s.text.startswith("(")] == texts
    assert sum(s.text.startswith("(") for s in out) == 1


def test_collapse_replays_replay_folded_extension_kept() -> None:
    """质量点:重听一遍后接着讲新内容——重复折叠,新延伸一字不动。"""
    texts = ["第一个知识点。", "第二个知识点。", "第一个知识点。", "第二个知识点我们接着深入讲。"]
    out, n = collapse_replays(_replay_segs(texts))
    assert n == 1  # 只有重听的那一段
    assert out[-1].text == texts[3]  # 新延伸保留在末尾


def test_collapse_replays_gap_beyond_window_not_folded() -> None:
    """质量点:远超时间窗的呼应(如 20 分钟后重复一句)不折叠——窗口闸门生效。"""
    out, n = collapse_replays([_seg(0.0, 4.0, "开场白。"), _seg(1200.0, 1204.0, "开场白。")])
    assert n == 0
    assert len(out) == 2


def test_collapse_replays_fragment_of_old_sentence_folds() -> None:
    """质量点(20261129 二轮实录回归):VAD 把句子切得更碎,新段是旧句碎片
    (整段包含、但 ratio 不够)也折叠——碎片通道。"""
    out, n = collapse_replays(
        _replay_segs(["第二个段位，白银段位。", "白银段位。"])
    )
    assert n == 1  # 碎片「白银段位。」折叠
    assert [s.text for s in out][0] == "第二个段位，白银段位。"


def test_collapse_replays_new_long_sentence_holding_old_phrase_kept() -> None:
    """质量点:新长句偶然包含旧短句是真内容,不能吞——「新比旧长」不做包含折叠。"""
    texts = [
        "第二个段位，白银段位。",
        "第二个段位白银段位讲完我们接着讲第三个段位的黄金段位特征。",
    ]
    out, n = collapse_replays(_replay_segs(texts))
    assert n == 0  # 包含度通道有方向门:新段更长不折叠
    assert len(out) == 2


def test_collapse_replays_empty_and_single_passthrough() -> None:
    """质量点:空输入与单段输入原样返回,零折叠。"""
    assert collapse_replays([]) == ([], 0)
    one = _replay_segs(["只有一段。"])
    assert collapse_replays(one) == (one, 0)
