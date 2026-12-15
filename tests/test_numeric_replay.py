import unittest

from src.inference.numeric_replay import Evidence, is_numeric_disagreement, select_numeric


class NumericReplayTests(unittest.TestCase):
    def test_controls_diverge_while_preserving_original_text(self):
        question = "How many districts does Assam have?"
        candidates = ["31 districts", "32 districts", "32 districts", "33 districts"]
        passages = [
            Evidence("How many districts are in Assam?", "33 districts", "same"),
            Evidence("How many districts are in Bihar?", "31 districts, up from 31 in 1990", "other"),
        ]
        placebo = [Evidence("How many districts are in Kerala?", "32 districts", "swapped")]
        result = select_numeric(question, "en", candidates, candidates[0], passages, placebo)
        self.assertEqual(result["mbr"].answer, candidates[0])
        self.assertEqual(result["vote"].answer, candidates[1])
        self.assertEqual(result["frequency"].answer, candidates[0])
        self.assertEqual(result["grounded"].answer, candidates[-1])
        self.assertEqual(result["grounded"].source_ids, ("same",))
        self.assertEqual(result["placebo"].answer, candidates[1])

    def test_wrong_unit_number_is_neither_candidate_value_nor_evidence(self):
        question = "How many districts are in Assam?"
        self.assertFalse(is_numeric_disagreement(question, "en", ["31 districts", "32 villages"], "31 districts"))
        result = select_numeric(question, "en", ["31 districts", "32 districts"], "31 districts", [
            Evidence("How many districts does Assam have?", "32 million districts", "scaled"),
            Evidence("How many districts does Assam have?", "32%, or 31 to 32 districts", "range"),
        ])
        self.assertEqual(result["grounded"].reason, "no_bound_evidence")

    def test_multilingual_years_and_dates(self):
        examples = [
            ("en", "When was Delhi University founded?", "Delhi University was established in which year?",
             "1921", "1 May 1922"),
            ("bn", "ঢাকা বিশ্ববিদ্যালয় কত সালে প্রতিষ্ঠিত হয়?", "ঢাকা বিশ্ববিদ্যালয় কোন সালে প্রতিষ্ঠা হয়?",
             "১৯২০ সালে", "১৯২১ সালে"),
            ("as", "অসম চুক্তি কোন চনত স্বাক্ষৰিত হৈছিল?", "অসম চুক্তি কিমান চনত স্বাক্ষৰিত হৈছিল?",
             "১৯৮৪ চনত", "১৯৮৫ চনত"),
            ("hi", "दिल्ली विश्वविद्यालय किस वर्ष स्थापित हुआ?", "दिल्ली विश्वविद्यालय की स्थापना कब हुई?",
             "१९२१ में", "१९२२ में"),
        ]
        for language, question, source_question, baseline, candidate in examples:
            with self.subTest(language=language):
                result = select_numeric(question, language, [baseline, candidate], baseline, [
                    Evidence(source_question, candidate, "same"),
                ])
                self.assertEqual(result["grounded"].answer, candidate)

    def test_conflicting_evidence_requires_abstention(self):
        question = "When was Delhi University founded?"
        evidence = [Evidence(question, "1922", "one"), Evidence(question, "1923", "two")]
        result = select_numeric(question, "en", ["1921", "1922"], "1921", evidence)
        self.assertEqual(result["grounded"].answer, "1921")
        self.assertEqual(result["grounded"].reason, "conflicting_or_unusable_evidence")

    def test_wrong_relation_cannot_ground_year(self):
        question = "When was Delhi University founded?"
        result = select_numeric(question, "en", ["1921", "1922"], "1921", [
            Evidence("When was Delhi University opened?", "1922", "wrong"),
            Evidence(question, "Delhi University was established. Its library opened in 1922.", "unbound"),
        ])
        self.assertEqual(result["grounded"].reason, "no_bound_evidence")


if __name__ == "__main__":
    unittest.main()
