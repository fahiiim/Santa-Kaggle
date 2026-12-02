"""Main runner script to generate, optimize, and export Santa 2026 submissions."""

import argparse
import time
from pathlib import Path
from tqdm import tqdm
from src.parser import load_puzzles, save_submission, load_submission
from src.vm import ElfVM
from solvers.window_solver import WindowSolver
from solvers.baseline_solver import BaselineSolver
from solvers.factor_solver import FactorSolver
from solvers.optimizer import ProgramOptimizer

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper


def main():
    parser = argparse.ArgumentParser(description="Run Santa 2026 Solvers")
    parser.add_argument(
        "--solver",
        type=str,
        choices=["window", "baseline", "factor"],
        default="window",
        help="Solver algorithm to run (default: window)",
    )
    parser.add_argument(
        "--puzzles",
        type=str,
        default="data/puzzles.csv",
        help="Path to puzzles CSV file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV path for submission",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit execution to first N puzzles",
    )
    parser.add_argument(
        "--optimize",
        action="store_true",
        default=False,
        help="Apply dead code elimination pass",
    )
    args = parser.parse_args()

    project_dir = Path(__file__).parent
    puz_path = project_dir / args.puzzles if not Path(args.puzzles).is_absolute() else Path(args.puzzles)

    if args.output is None:
        out_name = f"submission_{args.solver}.csv"
        out_path = project_dir / "submissions" / out_name
    else:
        out_path = project_dir / args.output if not Path(args.output).is_absolute() else Path(args.output)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading puzzles from: {puz_path}")
    puzzles = load_puzzles(puz_path)
    if args.limit:
        limited_keys = list(puzzles.keys())[:args.limit]
        puzzles = {k: puzzles[k] for k in limited_keys}
        print(f"Running on first {len(puzzles)} puzzles.")

    # Select solver
    if args.solver == "window":
        solver = WindowSolver(window_bits=5)
    elif args.solver == "factor":
        solver = FactorSolver()
    else:
        solver = BaselineSolver()

    optimizer = ProgramOptimizer() if args.optimize else None

    print(f"Executing '{args.solver}' solver across {len(puzzles)} puzzles...")
    start_time = time.time()
    submission = {}
    total_steps = 0
    valid_count = 0

    pbar = tqdm(puzzles.items(), desc="Solving Puzzles")
    for pid, puzzle in pbar:
        prog = solver.solve(puzzle)

        if optimizer is not None:
            prog = optimizer.optimize(puzzle, prog)

        # VM Verification
        vm = ElfVM(num_registers=puzzle.registers, value_limit=puzzle.value_limit)
        res = vm.run_program(puzzle.starting_values, prog, set(puzzle.targets))

        if not res["success"]:
            # Fallback to safe baseline if any issue
            fallback_solver = BaselineSolver()
            prog = fallback_solver.solve(puzzle)
            res = vm.run_program(puzzle.starting_values, prog, set(puzzle.targets))

        if res["success"]:
            valid_count += 1

        submission[pid] = prog
        total_steps += len(prog)
        pbar.set_postfix({"steps": total_steps, "valid": f"{valid_count}/{len(submission)}"})

    elapsed = time.time() - start_time
    print(f"\nDone! Elapsed time: {elapsed:.2f}s ({elapsed / len(puzzles):.3f}s per puzzle)")
    print(f"Saving submission to: {out_path}")
    save_submission(submission, out_path)

    print("\n" + "=" * 50)
    print("           SUBMISSION SUMMARY")
    print("=" * 50)
    print(f"Total Step Count:       {total_steps:,}")
    print(f"Average Steps/Puzzle:   {total_steps / len(puzzles):.2f}")
    print(f"Valid Puzzles:          {valid_count} / {len(puzzles)} ({valid_count / len(puzzles) * 100:.1f}%)")
    print(f"Output File:            {out_path}")
    print("=" * 50)


if __name__ == "__main__":
    main()
