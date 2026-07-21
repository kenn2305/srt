from src.diarization import SpeakerTurn, assign_speakers
from src.models import SubtitleSegment


def test_assign_speaker_by_maximum_overlap():
    segments = [
        SubtitleSegment(1, 0.5, 2.0, "你好"),
        SubtitleSegment(2, 2.1, 4.0, "走吧"),
    ]
    turns = [SpeakerTurn(0.0, 2.0, "A"), SpeakerTurn(2.0, 4.2, "B")]
    assigned = assign_speakers(segments, turns)
    assert [item.speaker for item in assigned] == ["A", "B"]

