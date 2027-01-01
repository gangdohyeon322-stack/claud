import json
import tempfile
import unittest
from pathlib import Path

from learnbox.dataset import build_corpus


class DB:
    def __init__(self, rows):
        self.rows = rows

    def iter_chunks(self):
        return iter(self.rows)


class SplitTest(unittest.TestCase):
    def test_same_document_and_duplicate_stay_together(self):
        rows = [dict(doc_id=i, content=c * 60, title=str(i), url=str(i))
                for i, c in [(1, 'a'), (1, 'b'), (2, 'a'), (3, 'c')]]
        with tempfile.TemporaryDirectory() as tmp:
            result = build_corpus(DB(rows), Path(tmp), holdout=0.5)
            out = Path(result['dir'])
            def read(name):
                return [json.loads(s) for s in (out / name).read_text().splitlines()]
            train, evaluation = read('train.jsonl'), read('eval.jsonl')
            self.assertTrue(train and evaluation)
            for key in ('title', 'text'):
                self.assertFalse({r[key] for r in train} & {r[key] for r in evaluation})

    def test_single_document_has_no_independent_evaluation(self):
        rows = [dict(doc_id=1, content='a' * 60, title='one', url='one')]
        with tempfile.TemporaryDirectory() as tmp:
            result = build_corpus(DB(rows), Path(tmp))
            self.assertEqual((result['train'], result['eval']), (1, 0))
            self.assertFalse(result['eval_independent'])
