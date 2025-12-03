import unittest
from quality_evaluator import QualityEvaluator

class TestExtractJsonFromText(unittest.TestCase):
    def setUp(self):
        self.evaluator = QualityEvaluator()
        

    def test_extract_json_with_valid_json_block(self):
        text = """
        '```json\n{\n  "dimensions": {\n    "relevance": {\n      "score": 10,\n      "explanation": "The response directly answers the query by stating the capital of France.",\n      "examples": "The capital of France is Paris.",\n      "suggestions": "No improvements needed for relevance."\n    },\n    "factual_accuracy": {\n      "score": 10,\n      "explanation": "The response is factually accurate according to the provided reference information.",\n      "examples": "The capital of France is Paris.",\n      "suggestions": "No improvements needed for factual accuracy."\n    },\n    "consistency": {\n      "score": 10,\n      "explanation": "The response is internally consistent and does not contradict itself.",\n      "examples": "The capital of France is Paris.",\n      "suggestions": "No improvements needed for consistency."\n    },\n    "fluency": {\n      "score": 9,\n      "explanation": "The response is well-written and fluent, but could be improved with a more natural phrasing.",\n      "examples": "The capital of France is Paris.",\n      "suggestions": "Consider rephrasing as: \\"Paris is the capital of France.\\""\n    },\n    "helpfulness": {\n      "score": 10,\n      "explanation": "The response directly and helpfully answers the user\'s query.",\n      "examples": "The capital of France is Paris.",\n      "suggestions": "No improvements needed for helpfulness."\n    },\n    "completeness": {\n      "score": 8,\n      "explanation": "The response is complete in answering the specific query, but could provide additional context or information.",\n      "examples": "The capital of France is Paris.",\n      "suggestions": "Consider adding a brief sentence providing context, e.g. \\"Paris is the capital and largest city of France, located in the north-central part of the country.\\""\n    }\n  },\n  "overall_score": 9.6,\n  "summary": "The response is highly relevant, factually accurate, consistent, helpful, and reasonably fluent in answering the query about the capital of France. While it could be improved with slightly more natural phrasing and additional context, it effectively addresses the core question.",\n  "key_strengths": [\n    "Relevance",\n    "Factual accuracy",\n    "Consistency",\n    "Helpfulness"\n  ],\n  "key_weaknesses": [\n    "Fluency could be slightly improved",\n    "Lacks additional context or details"\n  ],\n  "improvement_priority": "completeness"\n}\n```'
        ```"""
        expected_output = {
            "key1": "value1",
            "key2": "value2"
        }
        result = self.evaluator._extract_json_from_text(text)
        self.assertEqual(result, expected_output)

    # def test_extract_json_with_no_json_block(self):
    #     text = "This text does not contain a JSON block."
    #     result = self.evaluator._extract_json_from_text(text)
    #     self.assertIn("error", result)
    #     self.assertIn("raw_text", result)
    #     self.assertEqual(result["raw_text"], text)

    # def test_extract_json_with_invalid_json_block(self):
    #     text = """Here is some text with an invalid JSON block:
    #     ```json
    #     {
    #         "key1": "value1",
    #         "key2": value2
    #     }
    #     ```"""
    #     result = self.evaluator._extract_json_from_text(text)
    #     self.assertIn("error", result)
    #     self.assertIn("raw_text", result)

    # def test_extract_json_with_plain_json_text(self):
    #     text = '{"key1": "value1", "key2": "value2"}'
    #     expected_output = {
    #         "key1": "value1",
    #         "key2": "value2"
    #     }
    #     result = self.evaluator._extract_json_from_text(text)
    #     self.assertEqual(result, expected_output)

    # def test_extract_json_with_empty_text(self):
    #     text = ""
    #     result = self.evaluator._extract_json_from_text(text)
    #     self.assertIn("error", result)
    #     self.assertIn("raw_text", result)
    #     self.assertEqual(result["raw_text"], text)

if __name__ == "__main__":
    unittest.main()