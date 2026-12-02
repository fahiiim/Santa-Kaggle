"""SPDX-License-Identifier: Apache-2.0
Synthetic adversarial validation tests. No competition records embedded.
"""
import json
import random
import subprocess
import unittest
from pathlib import Path
from run_solver import replay, work

class SolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary = str(Path('solver_tests').resolve())
        subprocess.run(['g++', '-std=c++17', '-O2', 'solver_v2.cpp', '-o', cls.binary], check=True)

    def test_invalid_programs(self):
        row = dict(starting_values='[3]', targets='[1]', registers='48', value_limit='9')
        bad = [[['+', 0, 1, 2]], [['/', 0, 0, True]], [['-', 0, 0, 1]],
               [['*', 0, 0, 1], ['+', 1, 0, 1]], [['/', 0, 0, 1], ['/', 1, 0, 2]], []]
        for program in bad:
            with self.assertRaises(AssertionError):
                replay(row, program)

    def test_boundary_and_random(self):
        rng = random.Random(7617)
        examples = [([1], [1], 1), ([3], [1, 2, 5, 8], 9),
                    ([17, 1], [1, 17], 17), ([3, 5], [10**18, 10**18-1], 10**18)]
        for _ in range(20):
            limit = rng.randint(9, 200)
            examples.append(([rng.randint(1, limit)], sorted(rng.sample(range(1, limit+1), 5)), limit))
        for i, (starts, targets, limit) in enumerate(examples):
            row = dict(id='synthetic_'+str(i), starting_values=json.dumps(starts),
                       targets=json.dumps(targets), registers='48', value_limit=str(limit))
            pid, raw, n = work((row, self.binary, ['2', '48', '.18', '0', '100', '4'], None))
            self.assertEqual(replay(row, json.loads(raw)), n)
            post = work((row, self.binary, ['2', '48', '.18', '0', '0', '4', '1'], raw))
            self.assertLessEqual(post[2], n)

if __name__ == '__main__':
    unittest.main()
