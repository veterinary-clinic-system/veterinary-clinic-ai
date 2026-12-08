"""Unit tests confirming FIX-15 triage priority order: RED > ORANGE > YELLOW > BLUE > GREEN."""

import unittest
from pathlib import Path
from unittest.mock import AsyncMock

from pydantic import ValidationError

from src.extractor import (
    JevSymptomExtractor,
    TRIAGE_CRITERIA,
    TRIAGE_LABELS,
    TRIAGE_PRIORITY_ORDER,
    TRIAGE_SEVERITY,
)
from src.router import get_meta
from src.schemas import PetInfoInput, TriageResult


EXPECTED_ORDER = ["RED", "ORANGE", "YELLOW", "BLUE", "GREEN"]
REPO_ROOT = Path(__file__).resolve().parent.parent


class TriagePriorityOrderTest(unittest.IsolatedAsyncioTestCase):
    def _make_extractor(self) -> JevSymptomExtractor:
        # Bypass __init__ so tests do not require LLM_API_KEY in .env.
        extractor = JevSymptomExtractor.__new__(JevSymptomExtractor)
        extractor.symptom_threshold = 0.5
        return extractor

    def test_triage_constants_follow_red_orange_yellow_blue_green_order(self) -> None:
        self.assertEqual(list(TRIAGE_PRIORITY_ORDER), EXPECTED_ORDER)
        self.assertEqual(list(TRIAGE_CRITERIA.keys()), EXPECTED_ORDER)
        self.assertEqual(list(TRIAGE_LABELS.keys()), EXPECTED_ORDER)
        self.assertEqual(
            TRIAGE_SEVERITY,
            {"RED": 0, "ORANGE": 1, "YELLOW": 2, "BLUE": 3, "GREEN": 4},
        )
        self.assertLess(TRIAGE_SEVERITY["BLUE"], TRIAGE_SEVERITY["GREEN"])

    def test_blue_is_mild_and_green_is_routine_in_criteria_and_labels(self) -> None:
        self.assertIn("Nhẹ", TRIAGE_LABELS["BLUE"])
        self.assertIn("Ít khẩn cấp", TRIAGE_LABELS["BLUE"])
        self.assertIn("Nhẹ", TRIAGE_CRITERIA["BLUE"])
        self.assertIn("Ít khẩn cấp", TRIAGE_CRITERIA["BLUE"])

        self.assertIn("Định kỳ", TRIAGE_LABELS["GREEN"])
        self.assertIn("Không khẩn cấp", TRIAGE_LABELS["GREEN"])
        self.assertIn("Định kỳ", TRIAGE_CRITERIA["GREEN"])
        self.assertIn("Không khẩn cấp", TRIAGE_CRITERIA["GREEN"])

    def test_jev_questions_pass_triage_choices_in_new_priority_order(self) -> None:
        extractor = self._make_extractor()
        pet_info = PetInfoInput(breed="Chó", gender="F", weight=6.0, age=2.0)
        catalog = [{"symptom_id": "SY001", "symptom_name": "Ngứa da", "describe": ""}]

        questions, _ = extractor._build_questions(pet_info, catalog, selected=set())
        triage_q = questions["triage"]

        self.assertEqual(list(triage_q["criteria"].keys()), EXPECTED_ORDER)
        self.assertIn("RED > ORANGE > YELLOW > BLUE > GREEN", triage_q["instructions"])
        self.assertIn("BLUE", triage_q["instructions"])
        self.assertIn("GREEN", triage_q["instructions"])

    def test_fallback_prompt_lists_blue_before_green_with_updated_meanings(self) -> None:
        prompt = JevSymptomExtractor._fallback_prompt(
            [{"symptom_id": "SY001", "symptom_name": "Hôi miệng", "describe": None}]
        )

        self.assertIn("RED > ORANGE > YELLOW > BLUE > GREEN", prompt)
        blue_pos = prompt.index("  BLUE: ")
        green_pos = prompt.index("  GREEN: ")
        self.assertLess(blue_pos, green_pos)
        self.assertIn("  BLUE: Nhẹ / Ít khẩn cấp", prompt)
        self.assertIn("  GREEN: Định kỳ / Không khẩn cấp", prompt)

    def test_triage_reasoning_uses_updated_labels_for_blue_and_green(self) -> None:
        names = {"SY001": "Hôi miệng"}

        blue_reasoning = JevSymptomExtractor._triage_reasoning(
            "BLUE", 0.78, [{"symptom": "SY001", "intensity": 1}], names
        )
        self.assertIn("Xanh dương - Nhẹ", blue_reasoning)
        self.assertNotIn("(BLUE)", blue_reasoning)
        self.assertIn("xác suất 78%", blue_reasoning)
        self.assertIn("Hôi miệng (mức nhẹ)", blue_reasoning)

        green_reasoning = JevSymptomExtractor._triage_reasoning("GREEN", 0.91, [], names)
        self.assertIn("Xanh lá - Định kỳ", green_reasoning)
        self.assertNotIn("(GREEN)", green_reasoning)
        self.assertIn("xác suất 91%", green_reasoning)

    def test_symptom_name_with_severity_gets_no_duplicate_label(self) -> None:
        names = {"SY010": "Yếu sức / Suy nhược nặng", "SY011": "Ngứa da dữ dội"}
        reasoning = JevSymptomExtractor._triage_reasoning(
            "RED",
            1.0,
            [{"symptom": "SY010", "intensity": 3}, {"symptom": "SY011", "intensity": 1}],
            names,
        )
        self.assertIn("Yếu sức / Suy nhược nặng", reasoning)
        self.assertNotIn("(nặng)", reasoning)
        self.assertNotIn("dữ dội (", reasoning)

    async def test_jev_extract_returns_blue_mild_and_green_routine_properly(self) -> None:
        extractor = self._make_extractor()
        pet_info = PetInfoInput(breed="Chó", gender="M", weight=8.0, age=3.0)
        catalog = [{"symptom_id": "SY001", "symptom_name": "Cao răng", "describe": ""}]
        names = {"SY001": "Cao răng"}

        extractor._decide = AsyncMock(
            return_value={
                "breed": {"choice": "BR001"},
                "gender": {"choice": "M"},
                "weight": {"choice": "W02"},
                "triage": {"choice": "BLUE", "probabilities": {"BLUE": 0.82}},
                "symptom_0": {"probabilities": {"0": 0.1, "1": 0.7, "2": 0.15, "3": 0.05}},
            }
        )
        blue_compiled = await extractor._jev_extract(pet_info, "case", catalog, set(), names)
        self.assertEqual(blue_compiled.triage_result.color_code, "BLUE")
        self.assertIn("Xanh dương - Nhẹ", blue_compiled.triage_result.reasoning)

        extractor._decide = AsyncMock(
            return_value={
                "breed": {"choice": "BR001"},
                "gender": {"choice": "M"},
                "weight": {"choice": "W02"},
                "triage": {"choice": "GREEN", "probabilities": {"GREEN": 0.94}},
                "symptom_0": {"probabilities": {"0": 0.95, "1": 0.03, "2": 0.01, "3": 0.01}},
            }
        )
        green_compiled = await extractor._jev_extract(pet_info, "case", catalog, set(), names)
        self.assertEqual(green_compiled.triage_result.color_code, "GREEN")
        self.assertIn("Xanh lá - Định kỳ", green_compiled.triage_result.reasoning)

    def test_compile_llm_answer_accepts_blue_and_green_and_rejects_unknown_color(self) -> None:
        extractor = self._make_extractor()
        pet_info = PetInfoInput(breed="Mèo", gender="F", weight=4.0, age=2.0)
        catalog = [{"symptom_id": "SY001", "symptom_name": "Hôi miệng", "describe": ""}]
        names = {"SY001": "Hôi miệng"}

        blue_out = extractor._compile_llm_answer(
            {"breed": "BR002", "gender": "F", "weight": "W02", "color_code": "blue", "symptoms": []},
            pet_info,
            catalog,
            set(),
            names,
        )
        self.assertEqual(blue_out.triage_result.color_code, "BLUE")
        self.assertIn("Xanh dương - Nhẹ", blue_out.triage_result.reasoning)

        green_out = extractor._compile_llm_answer(
            {"breed": "BR002", "gender": "F", "weight": "W02", "color_code": "GREEN", "symptoms": []},
            pet_info,
            catalog,
            set(),
            names,
        )
        self.assertEqual(green_out.triage_result.color_code, "GREEN")
        self.assertIn("Xanh lá - Định kỳ", green_out.triage_result.reasoning)

        with self.assertRaises(ValueError):
            extractor._compile_llm_answer(
                {"breed": "BR002", "gender": "F", "weight": "W02", "color_code": "PURPLE"},
                pet_info,
                catalog,
                set(),
                names,
            )

    def test_triage_result_schema_enum_order_and_validation(self) -> None:
        schema = TriageResult.model_json_schema()
        self.assertEqual(schema["properties"]["color_code"]["enum"], EXPECTED_ORDER)

        normalized = TriageResult(color_code=" blue ", reasoning="Triệu chứng nhẹ")
        self.assertEqual(normalized.color_code, "BLUE")

        with self.assertRaises(ValidationError):
            TriageResult(color_code="INVALID", reasoning="bad")

    async def test_meta_endpoint_returns_triage_colors_in_new_priority_order(self) -> None:
        meta = await get_meta()
        self.assertEqual(
            meta["triage_colors"],
            [
                {"code": "RED", "label": "Nguy kịch"},
                {"code": "ORANGE", "label": "Rất khẩn cấp"},
                {"code": "YELLOW", "label": "Khẩn cấp"},
                {"code": "BLUE", "label": "Nhẹ / Ít khẩn cấp"},
                {"code": "GREEN", "label": "Định kỳ / Không khẩn cấp"},
            ],
        )

    def test_data_contract_jsonc_files_list_blue_before_green(self) -> None:
        for filename in ("data-02.jsonc", "data-03.jsonc"):
            content = (REPO_ROOT / filename).read_text(encoding="utf-8")
            self.assertIn("RED, ORANGE, YELLOW, BLUE, GREEN", content, filename)
            self.assertNotIn("RED, ORANGE, YELLOW, GREEN, BLUE", content, filename)


if __name__ == "__main__":
    unittest.main()
