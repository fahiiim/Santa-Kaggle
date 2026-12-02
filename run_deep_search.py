"""Deep Search Optimizer for Santa 2026 - The Elf Calculator.

Runs multi-configuration beam searches with:
- Variable beam widths (4, 6, 8, 12)
- Deep leaf dictionaries (72, 96, 128)
- Target sequence ordering exploration (cheapest-first, reversed, randomized)
- Full ElfVM verification before accepting any replacement.

Continuously updates the global best submission file.
"""

import argparse
import csv
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

from src.parser import load_puzzles, Puzzle
from src.vm import ElfVM


SOLVER_V2 = Path("research/datasets/arsen/source_bundle/solver_v2_static.exe")
TONY_SOLVER = Path("research/tony/tony_solver_static.exe")


def solve_puzzle_config(
    puzzle_id: str,
    puzzle: Puzzle,
    binary: Path,
    config: List[str],
) -> Optional[List[List]]:
    """Runs a C++ solver with a specific configuration and returns the parsed program."""
    starts = puzzle.starting_values
    targets = puzzle.targets
    limit = puzzle.value_limit

    payload = (
        f"{puzzle_id} {limit} {len(starts)} {len(targets)} "
        + " ".join(map(str, starts))
        + " "
        + " ".join(map(str, targets))
        + "\n"
    )

    try:
        res = subprocess.run(
            [str(binary), *config],
            input=payload,
            text=True,
            capture_output=True,
            timeout=180,
            check=True,
        )
        pid, raw = res.stdout.strip().split(" ", 1)
        if pid == puzzle_id:
            prog = json.loads(raw)
            # Verify with ElfVM
            vm = ElfVM(puzzle.registers, puzzle.value_limit)
            val_res = vm.run_program(puzzle.starting_values, prog, set(puzzle.targets))
            if val_res["success"]:
                return prog
    except Exception:
        pass
    return None


def optimize_single_puzzle(
    puzzle_id: str,
    puzzle: Puzzle,
    current_best_len: int,
    configs: List[Tuple[Path, List[str]]],
) -> Tuple[str, Optional[List[List]], int]:
    """Tests multiple configurations for a puzzle and returns the best if strictly better."""
    best_prog = None
    best_len = current_best_len

    for binary, cfg in configs:
        prog = solve_puzzle_config(puzzle_id, puzzle, binary, cfg)
        if prog is not None and len(prog) < best_len:
            best_len = len(prog)
            best_prog = prog

    return puzzle_id, best_prog, best_len


def main():
    parser = argparse.ArgumentParser(description="Deep Search Optimizer for Santa 2026")
    parser.add_argument(
        "--submission",
        type=str,
        default="submissions/submission_SOTA_best.csv",
        help="Input/output submission CSV path",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel workers",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=50,
        help="Number of hardest puzzles to process",
    )
    args = parser.parse_args()

    project_dir = Path(__file__).parent
    puzzles = load_puzzles(project_dir / "data" / "puzzles.csv")

    sub_path = project_dir / args.submission if not Path(args.submission).is_absolute() else Path(args.submission)
    current_sub = {}
    with open(sub_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            current_sub[r["id"]] = json.loads(r["program"])

    # Rank puzzles by current length descending (hardest first)
    ranked_puzzles = sorted(puzzles.keys(), key=lambda pid: len(current_sub[pid]), reverse=True)
    target_pids = ranked_puzzles[:args.count]

    print("=" * 60)
    print("      SANTA 2026 - DEEP SEARCH BATCH OPTIMIZER")
    print("=" * 60)
    print(f"Current Portfolio Score: {sum(len(p) for p in current_sub.values()):,}")
    print(f"Targeting Top {len(target_pids)} Long-Pole Puzzles")
    print(f"Hardest: {target_pids[0]} ({len(current_sub[target_pids[0]])} steps)")
    print(f"Lowest in batch: {target_pids[-1]} ({len(current_sub[target_pids[-1]])} steps)")
    print(f"Workers: {args.workers}")
    print("=" * 60)

    # Search exploration configurations:
    # (binary, config_args)
    # config for solver_v2: [width, leafmax, alpha, style, ordering, trials]
    # ordering: 100 = cheapest first, 1 = reverse, 42 = shuffle
    search_configs = [
        # 1. Cheapest target first with width=6, leaves=96
        (SOLVER_V2, ["6", "96", "0.18", "0", "100", "32"]),
        # 2. Cheapest target first with width=8, leaves=128
        (SOLVER_V2, ["8", "128", "0.18", "0", "100", "32"]),
        # 3. Style 1 palette with width=6, leaves=96
        (SOLVER_V2, ["6", "96", "0.18", "1", "100", "32"]),
        # 4. Reverse ordering with width=6, leaves=96
        (SOLVER_V2, ["6", "96", "0.18", "0", "1", "32"]),
        # 5. Shuffled ordering seed 42 with width=6, leaves=96
        (SOLVER_V2, ["6", "96", "0.18", "0", "42", "32"]),
    ]

    total_gain = 0
    improved_count = 0
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                optimize_single_puzzle,
                pid,
                puzzles[pid],
                len(current_sub[pid]),
                search_configs,
            ): pid
            for pid in target_pids
        }

        for i, future in enumerate(as_completed(futures), 1):
            pid, new_prog, new_len = future.result()
            old_len = len(current_sub[pid])
            diff = old_len - new_len
            if new_prog is not None and diff > 0:
                current_sub[pid] = new_prog
                total_gain += diff
                improved_count += 1
                print(f"[{i}/{len(target_pids)}] GAIN! {pid}: {old_len} -> {new_len} (-{diff} steps) | Running Total: {sum(len(p) for p in current_sub.values()):,}")

                # Save checkpoint immediately
                with open(sub_path, "w", encoding="utf-8", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["id", "program"])
                    for p_id in sorted(puzzles):
                        writer.writerow([p_id, json.dumps(current_sub[p_id], separators=(",", ":"))])
            else:
                print(f"[{i}/{len(target_pids)}] {pid}: {old_len} steps (no gain across 5 configs)")

    dt = time.time() - t0
    print("\n" + "=" * 60)
    print("         OPTIMIZATION BATCH FINISHED")
    print("=" * 60)
    print(f"Total instructions saved: {total_gain}")
    print(f"Puzzles improved:        {improved_count}")
    print(f"New Portfolio Score:     {sum(len(p) for p in current_sub.values()):,}")
    print(f"Elapsed Time:            {dt:.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
