from __future__ import annotations

import json
import re
from collections.abc import Callable

from .models import SubtitleSegment, VideoContext
from .ollama_client import OllamaClient


CONTEXT_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "genre": {"type": "string"},
        "tone": {"type": "string"},
        "relationships": {"type": "array", "items": {"type": "string"}},
        "glossary": {"type": "object", "additionalProperties": {"type": "string"}},
        "translation_notes": {"type": "array", "items": {"type": "string"}},
        "character_profiles": {"type": "array", "items": {"type": "string"}},
        "addressing_rules": {"type": "array", "items": {"type": "string"}},
        "visual_evidence": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "summary", "genre", "tone", "relationships", "glossary", "translation_notes",
        "character_profiles", "addressing_rules", "visual_evidence",
    ],
}

VISUAL_CONTEXT_SCHEMA = {
    "type": "object",
    "properties": {
        "scene": {"type": "string"},
        "characters": {"type": "array", "items": {"type": "string"}},
        "role_facts": {"type": "array", "items": {"type": "string"}},
        "addressing_hints": {"type": "array", "items": {"type": "string"}},
        "evidence": {"type": "array", "items": {"type": "string"}},
        "uncertainties": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["scene", "characters", "role_facts", "addressing_hints", "evidence", "uncertainties"],
}

TRANSLATION_SCHEMA = {
    "type": "object",
    "properties": {
        "translations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["id", "text"],
            },
        }
    },
    "required": ["translations"],
}

_HAN_TEXT = re.compile(r"[\u3400-\u9fff]")


def _source_payload(segments: list[SubtitleSegment]) -> list[dict[str, object]]:
    return [
        {
            "id": item.id,
            "speaker": item.speaker,
            "start": round(item.start, 2),
            "end": round(item.end, 2),
            "text": item.source,
        }
        for item in segments
    ]


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        normalized = value.strip()
        if normalized and normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return result


def _hard_addressing_rules(role_facts: list[str]) -> list[str]:
    """Turn confident visual gender facts into non-negotiable Vietnamese address rules."""
    joined = " ".join(role_facts).lower()
    has_adviser = "辅导员" in joined or "cố vấn" in joined or "giáo viên" in joined
    if not has_adviser:
        return []
    if "là nam" in joined or "giới tính nam" in joined:
        return [
            "Nhân vật 辅导员/cố vấn là nam: sinh viên gọi là 'thầy'; tuyệt đối không dùng 'cô' cho nhân vật này."
        ]
    if "là nữ" in joined or "giới tính nữ" in joined:
        return [
            "Nhân vật 辅导员/cố vấn là nữ: sinh viên gọi là 'cô'; tuyệt đối không dùng 'thầy' cho nhân vật này."
        ]
    return []


class ContextTranslator:
    def __init__(self, client: OllamaClient):
        self.client = client

    def analyze_visual_context(
        self,
        frame_paths: list[str],
        timestamps: list[float],
        source_name: str = "",
    ) -> dict[str, object]:
        system = (
            "Bạn là biên tập viên hình ảnh cho phim ngắn Trung Quốc. Các ảnh được lấy theo thứ tự thời gian. "
            "Chỉ ghi nhận điều nhìn thấy chắc chắn: bối cảnh, số nhân vật, giới tính thể hiện bên ngoài, tuổi tương đối, "
            "trang phục, vai trò có bằng chứng từ chữ trên màn hình hoặc hành động. Đặc biệt xác định người được gọi là "
            "辅导员/老师 là nam, nữ hay chưa chắc. Không đồng nhất các vai chỉ vì cùng diễn viên; không đoán tên thật. "
            "Tạo addressing_hints bằng tiếng Việt, ví dụ 'cố vấn nam: sinh viên gọi là thầy, thầy xưng thầy'. "
            "Nếu không chắc phải ghi rõ không chắc. Trả đúng JSON schema."
        )
        user = json.dumps({
            "video_filename": source_name,
            "frame_timestamps_seconds_in_image_order": [round(x, 2) for x in timestamps],
            "task": "Lập hồ sơ thị giác để khóa vai trò, giới tính và cách xưng hô trước khi dịch.",
        }, ensure_ascii=False)
        return self.client.chat_json(
            system, user, VISUAL_CONTEXT_SCHEMA, 0.05, False, images=frame_paths
        )

    def analyze_context(
        self,
        segments: list[SubtitleSegment],
        visual_context: dict[str, object] | None = None,
        source_name: str = "",
    ) -> VideoContext:
        transcript = json.dumps(_source_payload(segments), ensure_ascii=False)
        system = (
            "Bạn là biên dịch viên phim Trung-Việt nhiều kinh nghiệm. Phân tích TOÀN BỘ lời thoại "
            "trước khi dịch: tình huống, quan hệ nhân vật, đại từ xưng hô, tên riêng, tiếng lóng, "
            "ẩn ý và câu gây cười. Nguồn lấy từ OCR nên có thể nhầm chữ gần hình dạng: phải âm thầm "
            "khôi phục cụm tiếng Trung hợp ngữ cảnh, không diễn giải lỗi OCR theo nghĩa đen. Trong bối cảnh "
            "ký túc xá cần nhận đúng các cụm quen thuộc như 辅导员, 寝室, 查寝, 叠被, 熄灯, 熬夜, 背不完. "
            "Glossary chỉ ghi thuật ngữ/tên riêng thật sự cần nhất quán, không chép và dịch từng câu, "
            "tuyệt đối không để giá trị trống. Bằng chứng thị giác đi kèm là ưu tiên cao nhất khi xác định "
            "giới tính/vai trò. Phải tạo character_profiles và addressing_rules rõ ràng, nhất quán xuyên suốt; "
            "ví dụ nếu cố vấn là nam thì dùng 'thầy', tuyệt đối không đổi thành 'cô' ở bất kỳ câu nào. "
            "visual_evidence chỉ ghi bằng chứng thật sự có trong dữ liệu ảnh; nếu không có dữ liệu ảnh thì để []. "
            "Không bịa chi tiết ngoài lời thoại hoặc hình ảnh. Mọi giá trị JSON phải viết bằng tiếng Việt. "
            "Trả đúng JSON schema."
        )
        user = json.dumps({
            "video_filename": source_name,
            "visual_context": visual_context or {"status": "không có dữ liệu hình ảnh"},
            "transcript_chinese": json.loads(transcript),
        }, ensure_ascii=False)
        context = VideoContext.from_dict(self.client.chat_json(system, user, CONTEXT_SCHEMA, 0.1))
        if visual_context:
            characters = [str(x) for x in visual_context.get("characters", [])]
            role_facts = [str(x) for x in visual_context.get("role_facts", [])]
            hints = [str(x) for x in visual_context.get("addressing_hints", [])]
            evidence = [str(x) for x in visual_context.get("evidence", [])]
            hard_rules = _hard_addressing_rules(role_facts)
            context.character_profiles = _unique(
                [f"[HÌNH ẢNH - ƯU TIÊN] {x}" for x in characters]
                + context.character_profiles
            )
            context.relationships = _unique(
                [f"[HÌNH ẢNH - ƯU TIÊN] {x}" for x in role_facts]
                + context.relationships
            )
            context.addressing_rules = _unique(
                [f"[RÀNG BUỘC CỨNG] {x}" for x in hard_rules + hints]
                + context.addressing_rules
            )
            context.visual_evidence = _unique(evidence)
        return context

    def translate(
        self,
        segments: list[SubtitleSegment],
        context: VideoContext,
        style: str,
        custom_style: str = "",
        chunk_size: int = 55,
        progress: Callable[[str], None] | None = None,
    ) -> list[SubtitleSegment]:
        all_ids = {item.id for item in segments}
        translated: dict[int, str] = {}
        for start in range(0, len(segments), chunk_size):
            chunk = segments[start:start + chunk_size]
            before = segments[max(0, start - 4):start]
            after = segments[start + chunk_size:start + chunk_size + 4]
            if progress:
                progress(f"Dịch câu {start + 1}–{start + len(chunk)}/{len(segments)}")
            result = self._translate_chunk(chunk, before, after, context, style, custom_style)
            expected = {item.id for item in chunk}
            received = {int(x["id"]) for x in result.get("translations", []) if "id" in x}
            if expected != received:
                missing = sorted(expected - received)
                raise RuntimeError(f"Model bỏ sót ID phụ đề: {missing}")
            for item in result["translations"]:
                item_id = int(item["id"])
                if item_id in all_ids:
                    translated[item_id] = _clean_text(str(item["text"]))
        for segment in segments:
            segment.target = translated.get(segment.id, "")
        invalid = [segment for segment in segments if _needs_repair(segment)]
        if invalid:
            if progress:
                progress(f"Dịch lại {len(invalid)} câu còn tiếng Trung hoặc sai định dạng")
            remaining = invalid
            for _ in range(2):
                repaired: dict[int, str] = {}
                for start in range(0, len(remaining), 12):
                    repaired.update(
                        self._repair_invalid(
                            remaining[start:start + 12], context, style, custom_style
                        )
                    )
                next_remaining: list[SubtitleSegment] = []
                for segment in remaining:
                    candidate = _clean_text(repaired.get(segment.id, ""))
                    if _valid_vietnamese(candidate):
                        segment.target = candidate
                    else:
                        next_remaining.append(segment)
                remaining = next_remaining
                if not remaining:
                    break
            for segment in remaining:
                # Trường hợp hiếm model chỉ sót một từ Hán trong câu Việt: bỏ mẩu sót
                # còn an toàn hơn trả cả job lỗi hoặc xuất phụ đề lẫn hai ngôn ngữ.
                stripped = _clean_text(_HAN_TEXT.sub("", segment.target))
                if _valid_vietnamese(stripped):
                    segment.target = stripped
                else:
                    raise RuntimeError(
                        f"Model chưa dịch hoàn toàn sang tiếng Việt ở ID {segment.id}: {segment.target!r}"
                    )
        _apply_addressing_guard(segments, context)
        return segments

    def _repair_invalid(
        self,
        segments: list[SubtitleSegment],
        context: VideoContext,
        style: str,
        custom_style: str,
    ) -> dict[int, str]:
        payload = [
            {
                "id": item.id,
                "seconds": round(item.duration, 2),
                "max_vietnamese_characters": max(8, int(item.duration * 20)),
                "source_chinese": item.source,
                "bad_draft": item.target,
            }
            for item in segments
        ]
        system = (
            "Bạn sửa phụ đề Trung-Việt bị lỗi. Dịch lại trực tiếp source_chinese theo toàn cảnh. "
            "Trường text đầu ra bắt buộc chỉ là tiếng Việt tự nhiên; tuyệt đối không còn chữ Hán, "
            "bad_draft có thể chính là nguyên văn tiếng Trung: tuyệt đối không sao chép nó sang text đầu ra. "
            "không ngoặc giải thích, không chú thích, không thêm dấu ba chấm, không phiên âm máy móc. "
            "Viết như đúng lời nhân vật đang nói và không vượt max_vietnamese_characters nếu có thể. "
            "Nếu OCR sai một chữ, hãy tự khôi phục câu tiếng Trung hợp ngữ cảnh trước khi dịch. Giữ đủ đúng ID. "
            f"Phong cách: {style}. Yêu cầu riêng: {custom_style or 'không có'}. "
            f"Toàn cảnh: {json.dumps(context.to_dict(), ensure_ascii=False)}"
        )
        result = self.client.chat_json(
            system, json.dumps(payload, ensure_ascii=False), TRANSLATION_SCHEMA, 0.05, False
        )
        return {
            int(item["id"]): str(item["text"])
            for item in result.get("translations", [])
            if "id" in item and "text" in item
        }

    def _translate_chunk(
        self,
        chunk: list[SubtitleSegment],
        before: list[SubtitleSegment],
        after: list[SubtitleSegment],
        context: VideoContext,
        style: str,
        custom_style: str,
    ) -> dict[str, object]:
        style_rule = {
            "Tự nhiên": "Việt hóa tự nhiên như hội thoại đời thường; ưu tiên ý và sắc thái hơn dịch từng chữ.",
            "Nghiêm túc": "Câu chữ chặt chẽ, điềm tĩnh, không tự thêm tiếng lóng hoặc gây cười.",
            "Hài hước": "Giữ đúng tình tiết nhưng Việt hóa punchline, khẩu ngữ và nhịp gây cười tự nhiên.",
        }.get(style, style)
        if custom_style.strip():
            style_rule += f" Yêu cầu riêng: {custom_style.strip()}"
        context_json = json.dumps(context.to_dict(), ensure_ascii=False)
        system = f"""Bạn là biên dịch viên phụ đề phim ngắn Douyin Trung → Việt.
Mục tiêu: đúng ngữ cảnh, tự nhiên như người Việt nói, nhất quán xưng hô và tên riêng.
Phong cách: {style_rule}
Quy tắc bắt buộc:
- Dịch theo ý trong toàn cảnh; không dịch máy từng dòng, không bịa thêm tình tiết.
- Giữ sắc thái, hàm ý, mức độ lịch sự, câu mắng và trò đùa; không kiểm duyệt vô cớ.
- Nhận diện thành ngữ/khẩu ngữ như một cụm ý. Ví dụ định hướng: “少来这套” → “Thôi đi/Đừng có viện cớ”; “差点没赶上” → “Suýt nữa thì không kịp”; “好好好” khi nhượng bộ → “Rồi rồi/Được rồi”; “算我赔罪” → “Coi như tôi bù lỗi”. Chọn cách nói hợp chính ngữ cảnh.
- Không phiên âm Hán-Việt từ khẩu ngữ phổ thông (cấm kiểu “Hảo rồi”). Nếu chưa chắc giới tính/quan hệ, tránh tự thêm anh/em/cô/chú; giữ đại từ nhất quán.
- character_profiles và addressing_rules trong hồ sơ là RÀNG BUỘC CỨNG. Không được đổi giới tính, vai trò hoặc cách gọi giữa các dòng.
- Nếu summary/relationships do model suy đoán mâu thuẫn với mục có nhãn HÌNH ẢNH - ƯU TIÊN hoặc RÀNG BUỘC CỨNG, phải bỏ qua phần suy đoán và tuân theo bằng chứng hình ảnh.
- Mỗi ID vào phải có đúng một ID ra, giữ nguyên thứ tự; chỉ trả JSON.
- Không chèn tên người nói vào câu dịch. Không chú thích giải nghĩa trong phụ đề.
- Nguồn có thể do OCR nên sai một vài chữ gần hình dạng; phải tự suy ra câu Trung hợp ngữ cảnh trước khi dịch.
- Chỉ trả lời thoại tiếng Việt: cấm ngoặc giải thích, cấm chú thích, cấm mở đầu bằng dấu ba chấm.
- Câu Việt phải đọc kịp thời lượng. Ngắn gọn nhưng không làm mất thông tin quan trọng.
Hồ sơ toàn cảnh: {context_json}"""
        user = json.dumps({
            "context_before_do_not_output": _source_payload(before),
            "translate_these": _source_payload(chunk),
            "context_after_do_not_output": _source_payload(after),
        }, ensure_ascii=False)
        return self.client.chat_json(system, user, TRANSLATION_SCHEMA, 0.18, False)

    def polish(self, segments: list[SubtitleSegment], context: VideoContext, style: str) -> list[SubtitleSegment]:
        polished: dict[int, str] = {}
        for start in range(0, len(segments), 70):
            chunk = segments[start:start + 70]
            payload = [
                {"id": s.id, "speaker": s.speaker, "seconds": round(s.duration, 2),
                 "source": s.source, "translation": s.target}
                for s in chunk
            ]
            system = (
                "Bạn là biên tập viên trưởng QC phụ đề Trung-Việt. Với MỖI ID, hãy đối chiếu lại trực tiếp "
                "source tiếng Trung; translation chỉ là bản nháp và phải dịch lại nếu sai ý hoặc cứng. "
                "Trước khi trả lời, tự kiểm tra thầm: chủ thể, phủ định, thời/thể, tên/số, thành ngữ, hàm ý, "
                "xưng hô xuyên suốt và độ dài theo seconds. Câu cuối phải giống lời thoại người Việt, ưu tiên "
                "cách nói ngắn tự nhiên; không dịch từng chữ. Ví dụ: 少来这套 thường là “Thôi đi/Đừng viện cớ”, "
                "差点没赶上 là “Suýt nữa thì không kịp”, 好好好 khi nhượng bộ là “Rồi rồi/Được rồi”, "
                "算我赔罪 là “coi như tôi bù lỗi”. Cấm phiên âm kiểu “Hảo rồi”. Nếu chưa biết quan hệ/giới tính, "
                "không tự thêm anh/em và phải giữ đại từ nhất quán trong cùng câu. "
                "Không thêm tình tiết, không gộp/tách ID. Trả đủ đúng các ID dưới dạng JSON. "
                f"Phong cách: {style}. Hồ sơ: {json.dumps(context.to_dict(), ensure_ascii=False)}"
            )
            result = self.client.chat_json(
                system, json.dumps(payload, ensure_ascii=False), TRANSLATION_SCHEMA, 0.08, False
            )
            for item in result.get("translations", []):
                candidate = _clean_text(str(item["text"]))
                if _valid_vietnamese(candidate):
                    polished[int(item["id"])] = candidate
        for segment in segments:
            if segment.id in polished:
                segment.target = polished[segment.id]
        return segments


def _clean_text(text: str) -> str:
    text = re.sub(r"^[-–—]\s*", "", text.strip())
    text = re.sub(r"\s+([,.!?…:;])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text


def _valid_vietnamese(text: str) -> bool:
    text = text.strip()
    if not text or _HAN_TEXT.search(text):
        return False
    if any(mark in text for mark in ("},{", "```", '"id"', '"text"', "(", ")", "（", "）")):
        return False
    lowered = text.lower()
    if text.startswith(("...", "…")) or any(
        phrase in lowered for phrase in ("ý nói", "cách viết", "lời nói mang tính", "chỉ việc")
    ):
        return False
    return True


def _needs_repair(segment: SubtitleSegment) -> bool:
    if not _valid_vietnamese(segment.target):
        return True
    return len(segment.target) / segment.duration > 24


def _apply_addressing_guard(
    segments: list[SubtitleSegment], context: VideoContext
) -> None:
    """Enforce only visually confirmed role/gender terms; leave uncertain pronouns untouched."""
    rules = " ".join(context.addressing_rules).lower()
    adviser_male = "辅导员" in rules and "là nam" in rules and "không dùng 'cô'" in rules
    adviser_female = "辅导员" in rules and "là nữ" in rules and "không dùng 'thầy'" in rules
    for segment in segments:
        source = segment.source.replace(" ", "")
        if "导员好" in source or "辅导员好" in source:
            if adviser_male:
                segment.target = "Chào thầy ạ!"
            elif adviser_female:
                segment.target = "Chào cô ạ!"
        elif "导员" in source or "辅导员" in source:
            if adviser_male:
                segment.target = re.sub(r"\bcô(?: giáo)?\b", "thầy", segment.target, flags=re.I)
            elif adviser_female:
                segment.target = re.sub(r"\bthầy(?: giáo)?\b", "cô", segment.target, flags=re.I)
