"""Text-only regression cases for the post-training dataset formats."""

import importlib.util
from pathlib import Path
import unittest


MODULE = Path(__file__).resolve().parents[1] / "src/data/preference_data.py"
spec = importlib.util.spec_from_file_location("preference_data", MODULE)
preference_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preference_data)
extract_preference_pair = preference_data.extract_preference_pair
extract_prompt = preference_data.extract_prompt


class PreferenceDataTests(unittest.TestCase):
    def test_hh_preserves_multiple_turns_and_response_paragraphs(self):
        prompt = "Human: Can you help?\n\nAssistant: Yes.\n\nHuman: Explain in two paragraphs."
        chosen = "First paragraph.\n\nSecond paragraph with accents: été."
        rejected = "Other first paragraph.\n\nOther second paragraph."
        row = {"chosen": f"\n\n{prompt}\n\nAssistant: {chosen}",
               "rejected": f"\n\n{prompt}\n\nAssistant: {rejected}"}
        self.assertEqual(extract_preference_pair(row), (prompt, chosen, rejected))
        self.assertEqual(extract_prompt(row), prompt)

    def test_hh_rejects_different_prompts_and_missing_assistant_turns(self):
        with self.assertRaisesRegex(ValueError, "same prompt"):
            extract_preference_pair({"chosen": "Human: A\n\nAssistant: Yes",
                                     "rejected": "Human: B\n\nAssistant: No"})
        with self.assertRaisesRegex(ValueError, "explicit prompt"):
            extract_preference_pair({"chosen": "answer", "rejected": "other answer"})
        with self.assertRaises(ValueError):
            extract_prompt({"chosen": "Human: Only a question"})

    def test_explicit_question_wins_over_hh_guessing_for_orca_shape(self):
        row = {"system": "A source instruction", "question": "What is two plus two?",
               "chosen": "Four.\n\nThat is 2 + 2.", "rejected": "Five."}
        self.assertEqual(extract_preference_pair(row),
                         (row["question"], row["chosen"], row["rejected"]))
        self.assertEqual(extract_prompt(row), row["question"])

    def test_explicit_prompt_has_priority_and_response_role_prefix_is_removed(self):
        row = {"prompt": "The selected question", "question": "A different field",
               "chosen": " Assistant: First.\n\nSecond.", "rejected": "Assistant: Wrong."}
        self.assertEqual(extract_preference_pair(row),
                         ("The selected question", "First.\n\nSecond.", "Wrong."))
        self.assertEqual(extract_prompt(row), "The selected question")

    def test_instruction_keeps_its_input_and_text_is_not_silently_cropped(self):
        self.assertEqual(extract_prompt({"instruction": "Summarize", "input": "This text"}),
                         "Summarize\n\nThis text")
        self.assertEqual(extract_prompt({"instruction": "Question", "input": ""}), "Question")
        with self.assertRaises(ValueError):
            extract_prompt({"instruction": "Question", "input": []})
        text = "An entire prompt. " * 30
        self.assertEqual(extract_prompt({"text": text}), text.strip())

    def test_bad_types_and_empty_strings_fail_without_fabricated_examples(self):
        for field in ("prompt", "chosen", "rejected"):
            for value in (None, "", "  ", [], [{"role": "assistant", "content": "answer"}], 7, {}):
                row = {"prompt": "Question", "chosen": "Answer", "rejected": "Alternative"}
                row[field] = value
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    extract_preference_pair(row)
        for row in ({}, {"unknown": "not a documented prompt"}, {"prompt": []},
                    {"question": " "}, {"text": None}, [], None):
            with self.subTest(row=row), self.assertRaises(ValueError):
                extract_prompt(row)
        with self.assertRaises(ValueError):
            extract_prompt({"prompt": "", "question": "Do not hide the bad prompt"})
        with self.assertRaises(ValueError):
            extract_preference_pair({"prompt": "Q", "chosen": "Assistant:", "rejected": "B"})


if __name__ == "__main__":
    unittest.main()
