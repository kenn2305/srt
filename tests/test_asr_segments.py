from dataclasses import dataclass

from src.asr_qwen import timestamps_to_segments


@dataclass
class Stamp:
    text: str
    start_time: float
    end_time: float


def test_timestamp_punctuation_creates_subtitles():
    items = [
        Stamp("你", 0.1, 0.3), Stamp("好", 0.3, 0.5), Stamp("。", 0.5, 0.6),
        Stamp("走", 1.0, 1.2), Stamp("吧", 1.2, 1.4), Stamp("！", 1.4, 1.5),
    ]
    segments = timestamps_to_segments(items, offset=2.0)
    assert [(x.source, x.start, x.end) for x in segments] == [
        ("你好。", 2.1, 2.6), ("走吧！", 3.0, 3.5)
    ]

