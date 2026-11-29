"""实时旁听核心单测:run_live 与 LiveSession(假 VAD/假解码,不依赖模型)。

FakeVad 语义:每次 accept_waveform(= 一个 VAD 窗,512 样本)即闭一段,
段样本就是该窗 —— 与 silero 的真实闭合时机不同,但足以驱动核心循环。
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from earshot.live import LiveSession
from earshot.transcribe import VAD_WINDOW, LocalTranscriber, Segment, TranscribeError, run_live


class _FakeSeg:
    def __init__(self, start: int, samples: np.ndarray) -> None:
        self.start = start
        self.samples = samples


class FakeVad:
    def __init__(self) -> None:
        self._pending: list[np.ndarray] = []
        self._fed = 0

    def accept_waveform(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float32)
        self._pending.append(arr)
        self._fed += len(arr)

    def empty(self) -> bool:
        return not self._pending

    @property
    def front(self) -> _FakeSeg:
        return _FakeSeg(self._fed - len(self._pending[0]), self._pending[0])

    def pop(self) -> None:
        self._pending.pop(0)

    def flush(self) -> None:  # 无未闭段概念
        return None

    def is_speech_detected(self) -> bool:
        return False


def _windows(n: int) -> np.ndarray:
    return np.zeros(n * VAD_WINDOW, dtype=np.float32)


def _decode(samples: np.ndarray) -> str:
    return f"w{len(samples) // VAD_WINDOW}"


def test_run_live_one_segment_per_window() -> None:
    got: list[Segment] = []
    segments = run_live(vad=FakeVad(), chunks=iter([_windows(3)]), decode=_decode, on_segment=got.append)
    assert [s.text for s in segments] == ["w1", "w1", "w1"]
    assert segments == got  # 回调与返回一致
    starts = [s.start_s for s in segments]
    assert starts == sorted(starts)  # 时间轴单调


def test_run_live_carry_tail_is_flushed() -> None:
    # 0.5 秒静音 = 15 个整窗 + 320 样本尾巴;尾巴走收尾 flush 也成一段
    tail = np.zeros(8000, dtype=np.float32)
    segments = run_live(vad=FakeVad(), chunks=iter([tail]), decode=_decode)
    assert len(segments) == 16
    assert segments[-1].text == "w0"  # 尾段不足一窗


def test_run_live_carry_spans_chunks() -> None:
    # 块与窗不对齐时,carry 跨块拼接不丢样本
    from collections.abc import Iterator

    a = np.zeros(700, dtype=np.float32)

    def gen() -> Iterator[np.ndarray]:
        yield a[:333]
        yield a[333:]

    segments = run_live(vad=FakeVad(), chunks=gen(), decode=_decode)
    # 700 = 1 整窗(跨两块拼成) + 188 尾;尾段由收尾 flush 闭出
    assert [s.text for s in segments] == ["w1", "w0"]


class _StubTranscriber:
    def _new_vad(self) -> Any:
        return FakeVad()

    def _decode(self, samples: np.ndarray) -> str:  # noqa: ARG002
        return "字幕"


def test_live_session_thread_and_finalize() -> None:
    seen: list[str] = []
    session = LiveSession(_StubTranscriber(), on_text=seen.append)
    session.start()
    session.push(_windows(32))  # 32 窗
    session.push(_windows(32))
    segments = session.finalize(timeout_s=10)
    assert len(segments) == 64
    assert seen == ["字幕"] * 64


class NoNaturalCloseVad(FakeVad):
    """从不自然闭段,只有 flush() 才把累积音频闭成一段 —— 模拟连续口播:
    停顿全部低于 min_silence 阈值,VAD 永不自己 pop。"""

    def __init__(self) -> None:
        super().__init__()
        self._closed_pending: list[np.ndarray] = []

    def accept_waveform(self, x: np.ndarray) -> None:  # 只累积不闭段
        self._pending.append(np.asarray(x, dtype=np.float32))
        self._fed += len(x)

    def empty(self) -> bool:
        return not self._closed_pending

    @property
    def front(self) -> _FakeSeg:
        return _FakeSeg(0, np.concatenate(self._closed_pending))

    def pop(self) -> None:
        self._closed_pending = []

    def flush(self) -> None:
        self._closed_pending, self._pending = self._pending, []

    def is_speech_detected(self) -> bool:
        return True


def test_run_live_force_flush_keeps_captions_rolling() -> None:
    # 连续口播 + 字幕滚动预算 1s:2 秒音频应中途强制闭段出字幕,而非全等收尾 flush
    vad = NoNaturalCloseVad()
    seen: list[Segment] = []
    segments = run_live(
        vad=vad,
        chunks=iter([_windows(64)]),  # 64 窗 ≈ 2.05s
        decode=_decode,
        on_segment=seen.append,
        max_speech_run_s=1.0,
    )
    assert len(segments) >= 2  # 中途强制闭段 + 收尾 flush,各出一段
    assert all(s.text for s in segments)


def test_live_session_error_surfaced_at_finalize() -> None:
    class _Boom(_StubTranscriber):
        def _decode(self, samples: np.ndarray) -> str:
            raise RuntimeError("boom")

    session = LiveSession(_Boom(), on_text=None)
    session.start()
    session.push(_windows(1))
    with pytest.raises(TranscribeError):
        session.finalize(timeout_s=10)


class FakePartialFeed:
    """计数型粗稿供给器:每喂一窗产出唯一新文本,reset 只计数。"""

    def __init__(self) -> None:
        self.n_feed = 0
        self.n_reset = 0

    def __call__(self, window: np.ndarray) -> str:  # noqa: ARG002
        self.n_feed += 1
        return f"粗稿{self.n_feed}"

    def reset(self) -> None:
        self.n_reset += 1


def test_run_live_partial_feeds_and_resets_per_segment() -> None:
    """每窗一喂;FakeVad 每窗闭一段 → 粗稿流每段重开,粗稿按序上屏。"""
    pf = FakePartialFeed()
    partials: list[str] = []
    segments = run_live(
        vad=FakeVad(),
        chunks=iter([_windows(3)]),
        decode=_decode,
        partial_feed=pf,
        on_partial=partials.append,
    )
    assert len(segments) == 3
    assert pf.n_feed == 3
    assert pf.n_reset == 3  # 每段闭合都重开粗稿流
    assert partials == ["粗稿1", "粗稿2", "粗稿3"]


def test_run_live_partial_dedup_within_segment() -> None:
    """段内粗稿文本没变不重复上屏;reset 只在段闭合时发生。"""

    class _Same(FakePartialFeed):
        def __call__(self, window: np.ndarray) -> str:  # noqa: ARG002
            self.n_feed += 1
            return "粗稿"

    pf = _Same()
    partials: list[str] = []
    segments = run_live(
        vad=NoNaturalCloseVad(),
        chunks=iter([_windows(3)]),
        decode=_decode,
        partial_feed=pf,
        on_partial=partials.append,
    )
    assert partials == ["粗稿"]  # 同文本 3 喂只上屏 1 次
    assert pf.n_reset == 1  # 收尾 flush 闭段才重置
    assert len(segments) == 1


def test_live_session_partial_and_final_callbacks() -> None:
    """粗稿/终稿双通道各自上屏,顺序保持。"""

    class _PartialStub(_StubTranscriber):
        def __init__(self) -> None:
            self.feed = FakePartialFeed()

        def _new_partial_feed(self) -> FakePartialFeed:
            return self.feed

    t = _PartialStub()
    partials: list[str] = []
    finals: list[str] = []
    session = LiveSession(t, on_text=finals.append, on_partial=partials.append)
    session.start()
    session.push(_windows(4))
    segments = session.finalize(timeout_s=10)
    assert len(segments) == 4
    assert finals == ["字幕"] * 4
    assert partials == [f"粗稿{i}" for i in range(1, 5)]
    assert t.feed.n_reset == 4


def test_live_session_partial_dropped_when_transcriber_lacks_feed() -> None:
    """transcriber 无粗稿能力时降级为仅终稿,不炸(批量/云引擎路线同路径)。"""
    partials: list[str] = []
    finals: list[str] = []
    session = LiveSession(_StubTranscriber(), on_text=finals.append, on_partial=partials.append)
    session.start()
    session.push(_windows(2))
    segments = session.finalize(timeout_s=10)
    assert finals == ["字幕", "字幕"]
    assert partials == []
    assert len(segments) == 2


def test_local_transcriber_rejects_invalid_lang(tmp_path: Path) -> None:
    """语种拼错(如 jp)在模型检查前即被拒:给可行动报错,不触发模型下载。"""
    with pytest.raises(TranscribeError, match="语种非法"):
        LocalTranscriber(tmp_path, language="jp")


def test_lang_flag_wired_on_local_routes() -> None:
    """--lang 挂在本地转写两路(listen/audio),默认 zh,auto 可显式选。"""
    from earshot.cli import build_parser

    parser = build_parser()
    assert parser.parse_args(["listen"]).lang == "zh"
    assert parser.parse_args(["audio", "x.mp3", "--lang", "auto"]).lang == "auto"


# ---- 粗稿行单行化(复读墙根因修复:超宽换行后 \r\033[K 清不干净,逐次泄漏旧行)----


def _cols(text: str) -> int:
    from earshot.cli import _char_cols

    return sum(_char_cols(c) for c in text)


def test_caption_line_clips_cjk_by_columns_not_chars(monkeypatch: pytest.MonkeyPatch) -> None:
    """质量点:按显示列宽截,不按字符数——60 个中文字=120 列,100 列终端必截。"""
    from earshot.cli import _caption_line

    monkeypatch.setenv("COLUMNS", "100")
    text = "和" * 60
    out = _caption_line(text)
    assert _cols(out) <= 94  # 单行不变量:可用列 = 100 - 6(前缀+光标余量)
    assert out.startswith("…")  # 超宽才加省略号
    assert text.endswith(out.removeprefix("…"))  # 尾锚定:保最新词


def test_caption_line_short_text_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    """质量点:不超宽原样返回,不注入省略号、不改内容。"""
    from earshot.cli import _caption_line

    monkeypatch.setenv("COLUMNS", "100")
    assert _caption_line("今天天气不错") == "今天天气不错"


def test_caption_line_ascii_counts_one_column(monkeypatch: pytest.MonkeyPatch) -> None:
    """质量点:ASCII 每字符 1 列,长英文粗稿同样按列截断。"""
    from earshot.cli import _caption_line

    monkeypatch.setenv("COLUMNS", "50")
    out = _caption_line("a" * 200)
    assert len(out) <= 44  # 可用列 = 50 - 6;ASCII 字符数=列数
    assert out.startswith("…")


def test_caption_line_stays_single_row_while_growing(monkeypatch: pytest.MonkeyPatch) -> None:
    """质量点(复读墙回归):粗稿逐字增长到远超终端宽,每步上屏行都不得超可用列。"""
    from earshot.cli import _caption_line

    monkeypatch.setenv("COLUMNS", "100")
    base = "和人之间从来不只有对错还有权利规则和利益的拉扯" * 4  # 180 字 ≈ 360 列
    for i in range(1, len(base) + 1):
        assert _cols(_caption_line(base[:i])) <= 94


def test_caption_line_narrow_terminal_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    """质量点:极窄终端(COLUMNS=8)不炸、不溢,截后仍单行。"""
    from earshot.cli import _caption_line

    monkeypatch.setenv("COLUMNS", "8")
    out = _caption_line("超宽文本" * 50)
    assert _cols(out) <= max(8 - 6, 4)  # 下限托底 4 列
