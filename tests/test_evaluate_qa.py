import unittest
from learnbox.evaluate_qa import compare


class EvaluationTest(unittest.TestCase):
    def test_comparison_uses_same_question_and_context(self):
        calls = []
        def generate(question, contexts, **kwargs):
            calls.append((question, contexts, kwargs))
            return {"answer": str(kwargs['adapter_dir'])}
        rows = [{"question": "질문", "contexts": [{"content": "근거"}], "reference": "답"}]
        result = compare(rows, generate, 'base', 'adapter')
        self.assertEqual(calls[0][:2], calls[1][:2])
        self.assertIsNone(calls[0][2]['adapter_dir'])
        self.assertEqual(calls[1][2]['adapter_dir'], 'adapter')
        self.assertEqual(result[0]['reference'], '답')

    def test_missing_context_rejected(self):
        with self.assertRaises(ValueError):
            compare([{"question": "질문", "contexts": []}], None, 'base', 'adapter')
