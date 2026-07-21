from src.models import SubtitleSegment
from src.srt_utils import format_timestamp, parse_srt, render_srt, subtitle_qc


def test_timestamp_rounding():
    assert format_timestamp(3661.2344) == "01:01:01,234"


def test_srt_round_trip():
    source = "1\n00:00:01,000 --> 00:00:02,500\n你好。\n\n2\n00:00:03,000 --> 00:00:04,000\n走吧！\n"
    segments = parse_srt(source)
    segments[0].target = "Xin chào."
    segments[1].target = "Đi thôi!"
    rendered = render_srt(segments)
    assert "Xin chào." in rendered
    assert len(parse_srt(rendered)) == 2


def test_qc_detects_fast_line():
    segment = SubtitleSegment(1, 0, 0.5, "x", "Đây là một câu phụ đề quá dài để đọc trong nửa giây.")
    assert any("quá nhanh" in issue for issue in subtitle_qc([segment]))

