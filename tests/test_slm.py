"""자체 언어 모델(SLM): 자체 BPE, 정제·중복 제거·95/4/1 분할, 구조·파라미터 수, 학습·이어서·생성, 앱 작업."""
import importlib.util
import json
import random
import shutil
import tempfile
import unittest
from pathlib import Path

from learnbox import bpe, slm

HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("numpy") is not None

WORDS = "대한민국 인공지능 학습 자료 오늘은 날씨 서울 사람 컴퓨터 언어 모델 데이터 검색 문장 한국어 Python 2027".split()


def corpus(n=300, seed=0):
    r = random.Random(seed)
    return [" ".join(r.choice(WORDS) for _ in range(r.randint(20, 100))) + "." for _ in range(n)]


class TestBPE(unittest.TestCase):
    def test_roundtrip_and_specials(self):
        tok = bpe.train(corpus(50), 400)
        self.assertLessEqual(tok.get_vocab_size(), 400)
        self.assertGreater(tok.get_vocab_size(), bpe.FIRST_MERGE)
        for s in ["대한민국의 인공지능은 발전한다.", "Hello 123456 🙂\n\n  새 낱말 ㅋㅋ", ""]:
            self.assertEqual(tok.decode(tok.encode(s)), s)
        self.assertEqual(tok.token_to_id("<eos>"), 3)
        self.assertLess(len(tok.encode("대한민국 인공지능")), len("대한민국 인공지능".encode("utf-8")))

    def test_save_load(self):
        tok = bpe.train(corpus(30), 350)
        d = Path(tempfile.mkdtemp())
        try:
            tok.save(d / "t.json")
            tok2 = bpe.BPETokenizer.from_file(d / "t.json")
            s = "오늘은 서울 날씨 데이터"
            self.assertEqual(tok.encode(s), tok2.encode(s))
        finally:
            shutil.rmtree(d)

    def test_vocab_too_small(self):
        with self.assertRaises(ValueError):
            bpe.train(["a"], 100)


class TestDataPrep(unittest.TestCase):
    def test_clean_dedupe(self):
        docs, st = slm.clean_and_dedupe(["가나다라마바사 아자차카타파하 " * 3, "가나다라마바사   아자차카타파하 " * 3,
                                         "짧음", "\x00제어\r\n문자   제거 테스트 문장입니다 길게 써야 함"])
        self.assertEqual(st["duplicates"], 1)
        self.assertEqual(st["short"], 1)
        self.assertEqual(len(docs), 2)
        self.assertNotIn("\x00", docs[1])

    def test_sections_split_long_docs(self):
        text = "\n".join(["문단 " * 50] * 400)   # 약 100,000자
        parts = slm.sections(text, 20_000)
        self.assertGreater(len(parts), 3)
        self.assertTrue(all(len(p) <= 20_000 for p in parts))

    def test_split_ratio(self):
        docs = [f"문서 {i}" for i in range(1000)]
        tr, va, te = slm.split_docs(docs)
        self.assertEqual((len(tr), len(va), len(te)), (950, 40, 10))
        self.assertEqual(len(set(tr) | set(va) | set(te)), 1000)
        tr2, va2, te2 = slm.split_docs(docs)
        self.assertEqual(va, va2)


class TestArch(unittest.TestCase):
    def test_default_matches_plan(self):
        a = slm.resolve_arch()
        self.assertEqual((a["n_layer"], a["d_model"], a["n_head"], a["n_kv_head"], a["seq_len"], a["vocab_size"]),
                         (6, 256, 4, 2, 512, 8192))
        self.assertEqual(a["preset"], "slm-5m")
        p = slm.count_params(a)
        self.assertTrue(5_000_000 <= p <= 10_000_000, p)
        self.assertTrue(8_000_000 <= slm.count_params(slm.PRESETS["slm-10m"]) <= 11_000_000)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            slm.resolve_arch("slm-5m", {"n_kv_head": 3})
        with self.assertRaises(ValueError):
            slm.resolve_arch("huge")
        self.assertEqual(slm.resolve_arch("slm-5m", {"n_layer": 4})["preset"], "custom")

    @unittest.skipUnless(HAS_TORCH, "torch 필요")
    def test_param_count_matches_torch(self):
        for name in slm.PRESETS:
            m = slm.build_model(slm.PRESETS[name])
            self.assertEqual(sum(p.numel() for p in m.parameters()), slm.count_params(slm.PRESETS[name]))


@unittest.skipUnless(HAS_TORCH, "torch 필요")
class TestTrain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.data = slm.prepare(corpus(300) + corpus(40), cls.tmp / "ds", vocab_size=500)
        cls.arch = slm.resolve_arch("slm-5m", {"d_model": 64, "n_layer": 2, "n_head": 4, "n_kv_head": 2,
                                               "seq_len": 64, "vocab_size": 500})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_prepare_meta(self):
        d = self.data
        self.assertEqual(d["cleaning"]["duplicates"], 40)
        self.assertEqual(sum(d["docs"].values()), 300)
        self.assertGreater(d["tokens"]["train"], d["tokens"]["val"] > 0)
        self.assertTrue((Path(d["dir"]) / "tokenizer.json").is_file())
        self.assertGreater(d["chars_per_token"], 1.0)

    def test_train_eval_generate(self):
        out = self.tmp / "m1"
        info = slm.train(self.data["dir"], out, self.arch, epochs=1, batch_size=8, grad_accum=1, eval_batches=3)
        self.assertEqual(info["precision"], "fp32")
        self.assertLess(info["val_loss"], info["val_loss_before"])
        self.assertIsNotNone(info["test_loss"])
        self.assertLessEqual(info["arch"]["vocab_size"], 500)
        self.assertTrue((out / "model.pt").is_file() and (out / "tokenizer.json").is_file())
        self.assertEqual(len(info["samples"]), len(slm.SAMPLE_PROMPTS))
        self.assertIsInstance(slm.generate(out, "인공지능은", 10), str)

    def test_checkpoint_resume(self):
        ck = self.tmp / "ck"
        info = slm.train(self.data["dir"], self.tmp / "m2", self.arch, epochs=2, batch_size=8, grad_accum=1,
                         eval_batches=2, checkpoint_dir=ck, max_seconds=1e-9)
        self.assertTrue(info["stopped_early"])
        # 일찍 멈춘 경우에는 체크포인트가 남지 않을 수 있으니 직접 하나 만든다
        self.assertEqual(info["steps"], 1)

        class Stop(Exception):
            pass

        calls = {"n": 0}

        def cancel():
            calls["n"] += 1
            if calls["n"] > 5:
                raise Stop()

        with self.assertRaises(Stop):
            slm.train(self.data["dir"], self.tmp / "m3", self.arch, epochs=2, batch_size=8, grad_accum=1,
                      eval_batches=2, checkpoint_dir=ck, check_cancel=cancel)
        meta = slm.read_checkpoint_meta(ck)
        self.assertEqual(meta["step"], 5)
        info = slm.train(None, self.tmp / "m4", None, checkpoint_dir=ck, resume=True, eval_batches=2)
        self.assertEqual(info["steps"], info["total_steps"])
        self.assertFalse(ck.exists())   # 다 끝나면 지운다


@unittest.skipUnless(HAS_TORCH, "torch 필요")
class TestAppJob(unittest.TestCase):
    def setUp(self):
        from learnbox.app import App
        self.tmp = Path(tempfile.mkdtemp())
        self.app = App(self.tmp / "data")
        for i, t in enumerate(corpus(120)):
            self.app.db.add_document(f"file://doc{i}", f"문서 {i}", t, "file")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_plan_validation(self):
        with self.assertRaises(ValueError):
            self.app.plan_slm({"preset": "nope"})
        with self.assertRaises(ValueError):
            self.app.plan_slm({"epochs": 0})
        with self.assertRaises(ValueError):
            self.app.plan_slm({"resume_checkpoint": str(self.tmp / "none")})
        plan = self.app.plan_slm({})
        self.assertEqual(plan["arch"]["d_model"], 256)
        self.assertEqual(plan["lr"], 3e-4)

    def test_job_end_to_end(self):
        p = {"vocab_size": 512, "d_model": 64, "n_layer": 2, "n_head": 4, "n_kv_head": 2, "seq_len": 64,
             "batch_size": 8, "grad_accum": 1, "epochs": 1, "device": "cpu"}
        job = self.app.jobs.run_inline("train_slm", p)
        self.assertEqual(job["status"], "done", job.get("error"))
        res = job["result"] if isinstance(job["result"], dict) else json.loads(job["result"])
        models = [m for m in self.app.db.list_models() if m["kind"] == "slm"]
        self.assertEqual(len(models), 1)
        self.assertEqual(res["model_id"], models[0]["id"])
        ans = self.app.ask("인공지능 학습", engine="slm")
        self.assertEqual(ans["engine"], "slm")
        self.assertTrue(ans["answer"])


if __name__ == "__main__":
    unittest.main()
