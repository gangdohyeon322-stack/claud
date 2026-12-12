import tempfile
import unittest

from learnbox import autolearn
from learnbox.app import App
from learnbox.config import Config, cpu_thread_limit, cpu_threads_value


class Stub:
    def __init__(self, cfg):
        self.cfg = cfg


class CpuThreadsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = Config(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_is_unlimited(self):
        self.assertEqual(self.cfg["cpu_threads"], 0)
        self.assertIsNone(cpu_thread_limit(self.cfg))
        self.assertIsNone(App._threads(Stub(self.cfg), {}))

    def test_value_check(self):
        self.assertEqual(cpu_threads_value(""), 0)
        self.assertEqual(cpu_threads_value("4"), 4)
        self.assertEqual(cpu_threads_value(2.0), 2)
        for bad in (-1, "abc", 5000, True):
            with self.assertRaises(ValueError):
                cpu_threads_value(bad)

    def test_limit_caps_and_fills_request(self):
        self.cfg.update({"cpu_threads": 4})
        self.assertEqual(cpu_thread_limit(self.cfg), 4)
        s = Stub(self.cfg)
        self.assertEqual(App._threads(s, {}), 4)                 # 자동 → 제한값
        self.assertEqual(App._threads(s, {"threads": 2}), 2)     # 더 작으면 그대로
        self.assertEqual(App._threads(s, {"threads": 16}), 4)    # 더 크면 줄임

    def test_autolearn_threads(self):
        self.assertIsNone(autolearn._threads({}, self.cfg))
        self.assertEqual(autolearn._threads({"threads": 3}), 3)
        self.cfg.update({"cpu_threads": 2})
        self.assertEqual(autolearn._threads({}, self.cfg), 2)
        self.assertEqual(autolearn._threads({"threads": 8}, self.cfg), 2)
        self.assertEqual(autolearn._threads({"threads": 1}, self.cfg), 1)

    def test_broken_config_value_is_ignored(self):
        self.cfg.data["cpu_threads"] = "x"
        self.assertIsNone(cpu_thread_limit(self.cfg))


if __name__ == "__main__":
    unittest.main()
