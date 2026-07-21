from src.models import SubtitleSegment, VideoContext
from src.translator import _apply_addressing_guard, _hard_addressing_rules, _valid_vietnamese


def test_rejects_chinese_or_serialized_json_in_target():
    assert not _valid_vietnamese("唯独 phòng này bị trừ điểm")
    assert not _valid_vietnamese('{"id": 1, "text": "Xin chào"}')


def test_accepts_natural_vietnamese_target():
    assert _valid_vietnamese("Còn phải trải thảm đỏ đón cậu nữa chắc?")


def test_visual_gender_fact_locks_male_adviser_address():
    rules = _hard_addressing_rules(["Người được gọi là '辅导员' (cố vấn) là nam."])
    assert rules == [
        "Nhân vật 辅导员/cố vấn là nam: sinh viên gọi là 'thầy'; tuyệt đối không dùng 'cô' cho nhân vật này."
    ]


def test_confirmed_male_adviser_overrides_wrong_model_gender():
    segment = SubtitleSegment(1, 0, 1, "导员好", "Cô giáo ạ")
    context = VideoContext(addressing_rules=[
        "[RÀNG BUỘC CỨNG] Nhân vật 辅导员/cố vấn là nam: sinh viên gọi là 'thầy'; tuyệt đối không dùng 'cô' cho nhân vật này."
    ])
    _apply_addressing_guard([segment], context)
    assert segment.target == "Chào thầy ạ!"
