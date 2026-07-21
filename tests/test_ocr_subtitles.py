from src.ocr_subtitles import OcrObservation, observations_to_segments


def test_ocr_groups_repeated_frames_and_fixes_trailing_seven():
    items = [
        OcrObservation(0.0, "导员好", 0.98),
        OcrObservation(0.5, "导员好", 0.99),
        OcrObservation(1.0, "", 0.0),
        OcrObservation(1.5, "新房子还没找好", 0.98),
        OcrObservation(2.0, "新房子还没找好", 0.97),
    ]
    segments = observations_to_segments(items, 0.5)
    assert [item.source for item in segments] == ["导员好", "新房子还没找好"]
    assert segments[0].start == 0.0
    assert segments[-1].end == 2.5


def test_ocr_merges_same_caption_across_short_missed_detection():
    items = [
        OcrObservation(0.0, "学生会查寝", 0.95),
        OcrObservation(0.5, "", 0.0),
        OcrObservation(1.0, "", 0.0),
        OcrObservation(1.5, "学生会查寝", 0.99),
    ]
    segments = observations_to_segments(items, 0.5)
    assert len(segments) == 1
    assert segments[0].source == "学生会查寝"
