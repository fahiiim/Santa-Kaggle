"""Validation script to test WindowSolver on sample puzzles."""

import sys
from pathlib import Path

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.parser import load_puzzles, load_submission
from src.vm import ElfVM
from solvers.window_solver import WindowSolver
from solvers.baseline_solver import BaselineSolver


def run_test():
    puzzles_path = Path(__file__).parent / "data" / "puzzles.csv"
    sample_path = Path(__file__).parent / "data" / "sample_submission.csv"

    puzzles = load_puzzles(puzzles_path)
    sample = load_submission(sample_path)

    test_ids = list(puzzles.keys())[:5]
    print(f"Testing WindowSolver on first {len(test_ids)} puzzles...\n")

    solver = WindowSolver(window_bits=5)
    total_sample_steps = 0
    total_window_steps = 0

    for pid in test_ids:
        p = puzzles[pid]
        sample_len = len(sample[pid])
        total_sample_steps += sample_len

        prog = solver.solve(p)
        total_window_steps += len(prog)

        # Validate with VM
        vm = ElfVM(p.registers, p.value_limit)
        res = vm.run_program(p.starting_values, prog, set(p.targets))

        assert res["success"], f"Validation failed on {pid}: missing {len(res['missing_targets'])} targets"
        print(
            f"Puzzle {pid}: Sample = {sample_len} steps | "
            f"WindowSolver = {len(prog)} steps | "
            f"Saved {sample_len - len(prog)} steps ({((sample_len - len(prog)) / sample_len) * 100:.1f}%) [PASSED]"
        )

    print("\n" + "=" * 50)
    print(f"Total Sample Steps: {total_sample_steps:,}")
    print(f"Total Window Steps: {total_window_steps:,}")
    print(f"Total Steps Saved:  {total_sample_steps - total_window_steps:,} ({((total_sample_steps - total_window_steps) / total_sample_steps) * 100:.1f}%)")
    print("ALL TESTS PASSED WITH 100% VALIDITY!")
    print("=" * 50)


if __name__ == "__main__":
    run_test()
