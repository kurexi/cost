import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import mix_suites
import nonspending
from real_receipts import write_suite
from suite import load_suite


class MixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp()
        cls.a, cls.b = os.path.join(cls.root, "train-a"), os.path.join(cls.root, "train-b")
        for folder, seed in ((cls.a, 91), (cls.b, 92)):
            cases, users, _ = nonspending.build(seed, 1, 6, 0.5)
            write_suite(folder, os.path.basename(folder), cases, users, {})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root)

    def test_draws_the_counts_asked_and_only_their_users(self):
        cases, users, taken = mix_suites.mix([(self.a, 10), (self.b, None)], 1)
        self.assertEqual((taken[self.a]["cases"], taken[self.b]["cases"]), (10, 42))
        self.assertEqual(len(cases), 52)
        self.assertEqual({u["id"] for u in users}, {c["user"] for c in cases})
        self.assertEqual(mix_suites.mix([(self.a, 10), (self.b, None)], 1), (cases, users, taken))
        self.assertNotEqual(mix_suites.mix([(self.a, 10), (self.b, None)], 2)[0], cases)

    def test_excluded_contents_are_left_out(self):
        excluded = {c["content"] for c in load_suite(self.a)[1][:5]}
        cases, _, taken = mix_suites.mix([(self.a, None)], 1, excluded)
        self.assertEqual(taken[self.a]["cases"], 37)
        self.assertFalse({c["content"] for c in cases} & excluded)

    def test_refuses_too_many_cases_and_a_user_in_two_parts(self):
        with self.assertRaises(SystemExit):
            mix_suites.mix([(self.a, 43)], 1)
        with self.assertRaises(SystemExit):
            mix_suites.mix([(self.a, None), (self.a, None)], 1)
        with self.assertRaises(SystemExit):
            mix_suites.parse_part("train-a:some")


if __name__ == "__main__":
    unittest.main()
