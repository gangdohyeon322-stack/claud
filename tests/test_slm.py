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


@unittest.skipUnless(HAS_TORCH, "torch 필요")
class TestModelFeatures(unittest.TestCase):
    def small(self, **kw):
        a = {"d_model": 64, "n_layer": 2, "n_head": 4, "n_kv_head": 2, "seq_len": 32, "vocab_size": 300}
        a.update(kw)
        return slm.resolve_arch("slm-5m", a)

    def test_kv_cache_matches_full(self):
        import torch
        for window in (0, 8):
            m = slm.build_model(self.small(window=window)).eval()
            ids = torch.randint(0, 300, (1, 20))
            full = m(ids)[0]
            lg, _, cache = m(ids[:, :12])
            outs = [lg[0, -1]]
            for i in range(12, 20):
                o, _, cache = m(ids[:, i:i + 1], cache=cache, pos=i)
                outs.append(o[0, -1])
            for k in range(9):
                self.assertLess((full[0, 11 + k] - outs[k]).abs().max().item(), 1e-4)

    def test_qk_norm_params_and_old_arch(self):
        a = self.small()
        self.assertEqual(a["qk_norm"], 1)
        m = slm.build_model(a)
        self.assertEqual(sum(p.numel() for p in m.parameters()), slm.count_params(a))
        old = {k: a[k] for k in slm.ARCH_KEYS}          # 예전 모델(선택 키 없음)
        self.assertEqual(slm.full_arch(old)["qk_norm"], 0)
        slm.build_model(old)

    def test_auto_arch(self):
        for target in (1_000_000, 5_000_000, 20_000_000):
            a = slm.auto_arch(target)
            p = slm.count_params(a)
            self.assertTrue(target * 0.6 < p < target * 1.6, (target, p, a))
            slm.check_arch(a)

    def test_resize_vocab(self):
        import torch
        m = slm.build_model(self.small())
        w = m.emb.weight.detach().clone()
        m.resize_vocab(310)
        self.assertEqual(m.emb.weight.shape[0], 310)
        self.assertTrue(torch.equal(m.emb.weight[:300], w))
        self.assertIs(m.head.weight, m.emb.weight)


@unittest.skipUnless(HAS_TORCH, "torch 필요")
class TestGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.manual_seed(0)
        cls.tok = bpe.train(corpus(60), 400)
        a = slm.resolve_arch("slm-5m", {"d_model": 64, "n_layer": 2, "n_head": 4, "n_kv_head": 2, "seq_len": 64,
                                        "vocab_size": cls.tok.get_vocab_size()})
        cls.model = slm.build_model(a).eval()

    def gen(self, **kw):
        return slm.generate_text(self.model, self.tok, "인공지능은", slm.GenConfig(**kw))

    def test_greedy_deterministic(self):
        a, b = self.gen(temperature=0, max_new=20), self.gen(temperature=0, max_new=20)
        self.assertEqual(a["text"], b["text"])
        self.assertIn("tokens_per_sec", a["stats"])
        self.assertIn("first_token_sec", a["stats"])

    def test_seeded_sampling_options(self):
        for kw in ({"top_p": 0.5}, {"min_p": 0.2}, {"typical_p": 0.5}, {"frequency_penalty": 1.0},
                   {"presence_penalty": 1.0}, {"repetition_penalty": 2.0}, {"no_repeat_ngram": 2}):
            a = self.gen(seed=3, max_new=15, **kw)
            b = self.gen(seed=3, max_new=15, **kw)
            self.assertEqual(a["text"], b["text"], kw)

    def test_min_new_and_stop_string(self):
        r = self.gen(seed=1, max_new=30, min_new=30, repetition_penalty=1.0)
        self.assertGreaterEqual(r["stats"]["tokens"], 1)
        text = self.gen(seed=1, max_new=30)["text"]
        if len(text) > 3:
            stop = text[2:4]
            r = self.gen(seed=1, max_new=30, stop=[stop])
            self.assertNotIn(stop, r["text"])

    def test_beam_search(self):
        r = self.gen(num_beams=3, max_new=10)
        self.assertEqual(r["stats"]["finish_reason"], "beam")

    def test_stream_pieces_join(self):
        cfg = slm.GenConfig(seed=5, max_new=25)
        ids = self.tok.encode("오늘은")
        pieces, last = [], None
        for p, st in slm.generate_stream(self.model, self.tok, ids, cfg):
            if st.get("done"):
                last = st
            else:
                pieces.append(p)
        self.assertEqual("".join(pieces), last["text"])

    def test_repeat_detection(self):
        self.assertTrue(slm._repeating([1, 2, 3, 4, 5, 6] * 3))
        self.assertFalse(slm._repeating(list(range(30))))


@unittest.skipUnless(HAS_TORCH, "torch 필요")
class TestTrainingExtras(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.data = slm.prepare(corpus(300), cls.tmp / "ds", vocab_size=500)
        cls.arch = slm.resolve_arch("slm-5m", {"d_model": 64, "n_layer": 2, "n_head": 4, "n_kv_head": 2,
                                               "seq_len": 64, "vocab_size": 500})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_checkpoint_sha_and_corrupt_fallback(self):
        ck = self.tmp / "ck"
        calls = {"n": 0}

        class Stop(Exception):
            pass

        def cancel():
            calls["n"] += 1
            if calls["n"] > 6:
                raise Stop()

        with self.assertRaises(Stop):
            slm.train(self.data["dir"], self.tmp / "m", self.arch, epochs=2, batch_size=8, grad_accum=1,
                      eval_batches=2, checkpoint_dir=ck, checkpoint_steps=3, check_cancel=cancel)
        meta = slm.read_checkpoint_meta(ck)
        self.assertEqual(meta["step"], 6)
        self.assertEqual(meta["sha256"], slm.sha256_file(ck / "checkpoint.pt"))
        self.assertEqual(meta["prev"]["step"], 3)
        with open(ck / "checkpoint.pt", "r+b") as f:       # 손상시키기
            f.seek(100)
            f.write(b"\0" * 64)
        st, note = slm.load_checkpoint(ck)
        self.assertEqual(st["step"], 3)
        self.assertIn("손상", note)

    def test_best_weights_and_sha(self):
        out = self.tmp / "best"
        info = slm.train(self.data["dir"], out, self.arch, epochs=1, batch_size=8, grad_accum=1, eval_every=5,
                         eval_batches=2, early_stop_patience=100)
        self.assertIsNotNone(info["best_step"])
        self.assertEqual(info["sha256"]["model.pt"], slm.sha256_file(out / "model.pt"))
        self.assertFalse(info["init"]["external_weights"])
        self.assertGreater(info["tokens_per_sec"], 0)
        with open(out / "model.pt", "ab") as f:
            f.write(b"x")
        with self.assertRaises(ValueError):
            slm.load_weights(out)

    def test_continued_pretraining(self):
        a = slm.train(self.data["dir"], self.tmp / "p1", self.arch, epochs=0.5, batch_size=8, grad_accum=1,
                      eval_batches=2)
        data2 = slm.prepare(corpus(100, seed=9), self.tmp / "ds2", tokenizer_from=self.tmp / "p1")
        b = slm.train(data2["dir"], self.tmp / "p2", None, epochs=0.5, batch_size=8, grad_accum=1, eval_batches=2,
                      init_from=self.tmp / "p1")
        self.assertEqual(b["arch"], a["arch"])
        self.assertFalse(b["init"]["random_init"])

    def test_monitor(self):
        mon = slm.TrainMonitor(patience=2, max_bad=3)
        self.assertTrue(mon.check_loss(1.0))
        self.assertFalse(mon.check_loss(float("nan")))
        self.assertFalse(mon.check_loss(float("inf")))
        with self.assertRaises(RuntimeError):
            mon.check_loss(float("nan"))


@unittest.skipUnless(HAS_TORCH, "torch 필요")
class TestSFT(unittest.TestCase):
    def test_encode_dialog_masks_user(self):
        from learnbox import slm_chat
        tok = bpe.train(corpus(30), 350)
        ids, tgt = slm_chat.encode_dialog(tok, [{"role": "user", "content": "안녕"},
                                                {"role": "assistant", "content": "반가워요"}], system="도우미")
        self.assertEqual(len(ids), len(tgt))
        learned = tok.decode([t for t in tgt if t != -100])
        self.assertEqual(learned, "반가워요")
        self.assertEqual(tgt[-1], tok.token_to_id("<|end|>"))
        gen_ids, _ = slm_chat.encode_dialog(tok, [{"role": "user", "content": "안녕"}], for_generation=True)
        self.assertEqual(gen_ids[-1], tok.token_to_id("<|assistant|>"))

    def test_fit_history(self):
        from learnbox import slm_chat
        tok = bpe.train(corpus(30), 350)
        msgs = []
        for i in range(20):
            msgs += [{"role": "user", "content": f"질문 {i} " * 5}, {"role": "assistant", "content": f"답 {i} " * 5}]
        msgs.append({"role": "user", "content": "마지막"})
        kept = slm_chat.fit_history(tok, msgs, None, 60)
        self.assertEqual(kept[-1]["content"], "마지막")
        self.assertLess(len(kept), len(msgs))

    def test_quality_filter_and_doc_dialogs(self):
        from learnbox import slm_chat
        rows, st = slm_chat.quality_filter([
            {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "좋아요"}]},
            {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "좋아요"}]},
            {"messages": [{"role": "user", "content": "b"}, {"role": "assistant", "content": ""}]},
            {"messages": [{"role": "user", "content": "같음"}, {"role": "assistant", "content": "같음"}]}])
        self.assertEqual((len(rows), st["duplicate"], st["empty"], st["echo"]), (1, 1, 1, 1))
        d = slm_chat.doc_dialogs([{"title": "광합성", "text": "광합성은 식물이 빛 에너지를 이용해 양분을 만드는 과정이다. " * 4}])
        self.assertEqual(len(d), 1)
        self.assertIn("광합성", d[0]["messages"][0]["content"])

    def test_app_sft_and_chat(self):
        from learnbox.app import App
        tmp = Path(tempfile.mkdtemp())
        try:
            app = App(tmp / "data")
            r = random.Random(1)
            for i, t in enumerate(corpus(150)):
                app.db.add_document(f"file://d{i}", r.choice(WORDS) + f" {i}", t, "file")
            p = {"vocab_size": 512, "d_model": 64, "n_layer": 2, "n_head": 4, "n_kv_head": 2, "seq_len": 128,
                 "batch_size": 8, "grad_accum": 1, "epochs": 1, "device": "cpu"}
            job = app.jobs.run_inline("train_slm", p)
            self.assertEqual(job["status"], "done", job.get("message"))
            job = app.jobs.run_inline("train_slm_sft", {"epochs": 1, "batch_size": 4, "grad_accum": 1,
                                                        "device": "cpu", "replay_ratio": 0.5, "train_layers": 1})
            self.assertEqual(job["status"], "done", job.get("message"))
            res = job["result"]
            self.assertEqual(res["stage"], "sft")
            self.assertGreater(res["dialogs"]["train"], 0)
            self.assertGreater(res["replay_ratio"], 0)
            ans = app.chat([{"role": "user", "content": "안녕하세요"}], "slm", None, None, {"temperature": 0})
            self.assertEqual(ans["engine"], "slm")
            self.assertIsInstance(ans["answer"], str)
            self.assertEqual(ans["sources"], [])
            from learnbox import slm_chat
            _, model, tok, msgs, system, cfg = app.slm_chat_prepare([{"role": "user", "content": "안녕"}])
            last = [st for _, st in slm_chat.chat_stream(model, tok, msgs, system, cfg)][-1]
            self.assertTrue(last["done"])
            with self.assertRaises(ValueError):
                app.plan_slm_sft({"replay_ratio": 2})
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestTasks(unittest.TestCase):
    def test_tasks_verified_and_particles(self):
        from learnbox import slm_tasks
        ts = slm_tasks.make_tasks(60, 2)
        self.assertTrue(all(slm_tasks.check(t, slm_tasks.format_answer(t)) for t in ts))
        self.assertFalse(any("은는" in t["question"] or "하은는" in t["question"] for t in ts))
        self.assertEqual(slm_tasks.extract_answer("풀이\n답: 42개"), "42")
        self.assertEqual(slm_tasks.extract_answer("답: 지영"), "지영")
        r = random.Random(0)
        for t in ts[:20]:
            self.assertFalse(slm_tasks.check(t, slm_tasks.wrong_answer(t, r)))

    def test_reason_helpers(self):
        from learnbox import slm_reason
        self.assertEqual(slm_reason._expr_answer("(3 + 4) * 2 는 얼마야?"), "14")
        self.assertIsNone(slm_reason._expr_answer("__import__('os') 는 얼마야?"))
        self.assertIsNone(slm_reason._expr_answer("2 ** 99999 는 얼마야?"))
        self.assertEqual(slm_reason.difficulty("안녕")["mode"], "instant")
        self.assertNotEqual(slm_reason.difficulty("왜 그런지 단계별로 설명하고 12 * 7 + 3 을 계산해서 비교해 줘")["mode"],
                            "instant")


@unittest.skipUnless(HAS_TORCH, "torch 필요")
class TestPhase2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from learnbox.app import App
        cls.tmp = Path(tempfile.mkdtemp())
        cls.app = App(cls.tmp / "data")
        r = random.Random(1)
        for i, t in enumerate(corpus(150)):
            cls.app.db.add_document(f"file://d{i}", r.choice(WORDS) + f" {i}", t, "file")
        j = cls.app.jobs.run_inline("train_slm", {"vocab_size": 512, "d_model": 64, "n_layer": 2, "n_head": 4,
                                                  "n_kv_head": 2, "seq_len": 128, "batch_size": 8, "grad_accum": 1,
                                                  "epochs": 1, "device": "cpu"})
        assert j["status"] == "done", j["message"]
        j = cls.app.jobs.run_inline("train_slm_sft", {"epochs": 1, "batch_size": 8, "grad_accum": 1, "device": "cpu",
                                                      "synth_count": 100, "docs_limit": 50})
        assert j["status"] == "done", j["message"]
        cls.sft = j["result"]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_sft_used_synthetic(self):
        self.assertGreater(self.sft["data"]["sources"].get("synthetic", 0), 0)

    def test_reasoning_modes(self):
        msgs = [{"role": "user", "content": "(3 + 4) * 2 는 얼마야?"}]
        r = self.app.chat(msgs, "slm", None, None, {"reasoning": "medium", "show_reasoning": True, "seed": 1,
                                                   "max_new": 20})
        self.assertEqual(r["reasoning"]["mode"], "medium")
        self.assertTrue(1 <= r["stats"]["candidates"] <= 4)
        self.assertTrue(r["reasoning"]["candidates"])
        self.assertIn("14", r["answer"])         # 자체 검증(계산) 결과가 붙거나 맞는 후보가 뽑힘
        r = self.app.chat(msgs, "slm", None, None, {"reasoning": "auto", "max_new": 10})
        self.assertIn(r["reasoning"]["mode"], ("instant", "low", "medium", "high"))
        with self.assertRaises(ValueError):
            self.app.chat(msgs, "slm", None, None, {"reasoning": "huge"})

    def test_dpo_rlvr_eval_export(self):
        j = self.app.jobs.run_inline("train_slm_dpo", {"pairs": 40, "batch_size": 4, "device": "cpu"})
        self.assertEqual(j["status"], "done", j["message"])
        self.assertEqual(j["result"]["stage"], "dpo")
        self.assertIn("pref_acc_after", j["result"])
        j = self.app.jobs.run_inline("train_slm_rlvr", {"steps": 2, "tasks_per_step": 2, "samples": 2,
                                                        "max_new": 8, "device": "cpu"})
        self.assertEqual(j["status"], "done", j["message"])
        self.assertEqual(j["result"]["stage"], "rlvr")
        mid = j["result"]["model_id"]
        j = self.app.jobs.run_inline("slm_eval", {"model_id": mid, "n_tasks": 6})
        self.assertEqual(j["status"], "done", j["message"])
        ev = j["result"]
        self.assertTrue("test_loss" in ev or "val_loss" in ev)
        for k in ("math_acc", "logic_acc", "hangul_ratio", "pii_found", "memorization_rate",
                  "tokens_per_sec", "identity"):
            self.assertIn(k, ev)
        self.assertTrue(any(e["model_id"] == mid for e in self.app.slm_evals()))
        j = self.app.jobs.run_inline("slm_export", {"model_id": mid, "formats": ["fp16", "q8", "q4", "card",
                                                                                 "standalone", "onnx"]})
        self.assertEqual(j["status"], "done", j["message"])
        res = j["result"]
        self.assertTrue(Path(res["zip"]).is_file())
        self.assertIn("MODEL_CARD.md", res["files"])
        self.assertIn("standalone/run.py", res["files"])
        if res.get("loss_fp32") is not None:
            self.assertLess(abs(res["loss_q8"] - res["loss_fp32"]), 0.2)

    def test_quantize_roundtrip(self):
        import torch
        from learnbox import slm_export
        sd = {"a.weight": torch.randn(64, 128), "emb.weight": torch.randn(300, 64), "n.weight": torch.ones(64)}
        for bits, tol in ((8, 0.05), (4, 0.6)):
            back = slm_export.dequantize_state(slm_export.quantize_state(sd, bits))
            self.assertLess((back["a.weight"] - sd["a.weight"]).abs().max().item(), tol)
            self.assertIs(back["head.weight"], back["emb.weight"])

    def test_int8_inference(self):
        from learnbox import slm_export
        mid = [m for m in self.app.db.list_models() if m["kind"] == "slm"][0]
        model, tok = slm_export.load_int8(mid["path"])
        r = slm.generate_text(model, tok, "오늘은", slm.GenConfig(max_new=5, seed=0))
        self.assertIsInstance(r["text"], str)


class TestQuality(unittest.TestCase):
    def test_quality_and_near_dup(self):
        from learnbox import slm_quality as q
        r = random.Random(0)
        docs = [" ".join(r.choice(WORDS) for _ in range(200)) for _ in range(100)]
        docs.append(docs[3].replace("서울", "부산", 2))
        docs.append("1. 서론\n2. 본론\n3. 결론\n4. 부록\n5. 참고\n6. 색인\n7. 끝\n8. 표")
        docs.append("12 34 56 78 90 11 22 " * 20)
        kept, st = q.filter_docs(docs)
        self.assertEqual(st["near_duplicates"], 1)
        self.assertEqual(st["low_quality"], 2)
        self.assertEqual(len(kept), 100)
        self.assertEqual(q.language("안녕하세요 반갑습니다"), "ko")
        self.assertEqual(q.language("hello world"), "en")
        self.assertEqual(slm.clean_text("a\u200bb\ufeffc"), "abc")


@unittest.skipUnless(HAS_TORCH, "torch 필요")
class TestSpeed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.tmp = Path(tempfile.mkdtemp())
        cls.data = slm.prepare(corpus(300), cls.tmp / "ds", vocab_size=500)
        cls.arch = slm.resolve_arch("slm-5m", {"d_model": 64, "n_layer": 2, "n_head": 4, "n_kv_head": 2,
                                               "seq_len": 128, "vocab_size": 500})
        cls.big = slm.train(cls.data["dir"], cls.tmp / "big", cls.arch, epochs=1, batch_size=8, grad_accum=1,
                            eval_batches=2, lr_search=True, ctx_schedule=True)
        small = slm.resolve_arch("slm-5m", {"d_model": 64, "n_layer": 1, "n_head": 4, "n_kv_head": 2,
                                            "seq_len": 128, "vocab_size": 500})
        slm.train(cls.data["dir"], cls.tmp / "small", small, epochs=1, batch_size=8, grad_accum=1, eval_batches=2)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_lr_search_and_schedule(self):
        self.assertTrue(self.big["ctx_schedule"])
        self.assertIn(self.big["lr"], (3e-4, 6e-4, 1e-3, 2e-3))
        self.assertTrue(any("학습률 자동 탐색" in n for n in self.big["notes"]))

    def test_speculative_matches_greedy(self):
        big, tok = slm.load(self.tmp / "big")
        small, _ = slm.load(self.tmp / "small")
        for kw in ({}, {"repetition_penalty": 1.3, "frequency_penalty": 0.5}, {"no_repeat_ngram": 3, "min_new": 10}):
            cfg = slm.GenConfig(temperature=0, max_new=60, **kw)
            a = slm.generate_text(big, tok, "오늘은", cfg)
            b = slm.generate_text(big, tok, "오늘은", slm.GenConfig(temperature=0, max_new=60, **kw), draft=small)
            self.assertEqual(a["text"], b["text"], kw)
            self.assertTrue(b["stats"]["speculative"])
        r = slm.generate_text(big, tok, "오늘은", slm.GenConfig(max_new=40, seed=2), draft=small)
        self.assertTrue(0 <= r["stats"]["accept_rate"] <= 1)

    def test_int8_and_presets(self):
        m, tok = slm.load(self.tmp / "big", int8=True)
        self.assertIsInstance(slm.generate_text(m, tok, "오늘은", slm.GenConfig(max_new=5, seed=0))["text"], str)
        self.assertIs(slm.load(self.tmp / "big", int8=True)[0], m)          # 캐시
        self.assertEqual(slm.GenConfig(preset="factual").temperature, 0.3)
        self.assertEqual(slm.GenConfig(preset="factual", temperature=0.5).temperature, 0.5)
        with self.assertRaises(ValueError):
            slm.GenConfig(preset="nope")

    def test_oom_fallback(self):
        from unittest import mock
        from learnbox import accel
        calls = {"n": 0}
        real = slm._batch

        def flaky(data, B, T, gen, torch, dev):
            calls["n"] += 1
            if calls["n"] == 2 and B > 1:            # 1번째는 학습 전 평가, 2번째가 첫 학습 단계
                raise RuntimeError("CUDA out of memory (test)")
            return real(data, B, T, gen, torch, dev)

        with mock.patch.object(slm, "_batch", flaky), mock.patch.object(accel, "is_oom", lambda e: "out of memory" in str(e)):
            info = slm.train(self.data["dir"], self.tmp / "oom", self.arch, epochs=0.3, batch_size=8, grad_accum=1,
                             eval_batches=1, ctx_schedule=False)
        self.assertTrue(any("배치를 4" in n for n in info["notes"]), info["notes"])
        self.assertEqual(info["batch_size"], 4)
