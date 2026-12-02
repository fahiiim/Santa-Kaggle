"""Parallel Elf-Pair and Helper-Group Joint Rebuilder for Santa 2026.

Uses Asterios Panoras's native compiled elf_pair.exe with:
- Target-pair joint cuts (removes pairs of targets sharing expensive helpers)
- Helper-group joint cuts (drops 2-5 targets depending on an internal helper,
  and re-inserts each at its cheapest legal position via reverse beam search)
- Full ElfVM verification before accepting any replacement.
- Live checkpoint saving.
"""

import argparse
import csv
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

from src.parser import load_puzzles, Puzzle
from src.vm import ElfVM

ELF_PAIR_EXE = Path("research/datasets/asterios/elf_tools/elf_pair.exe")


def run_elf_pair(
    pid: str,
    seeds: List[int],
    targets: List[int],
    limit: int,
    prog: List[List],
    width: int = 4,
    attempts: int = 6,
    step: int = 1,
    pairs: int = 2,
    groups: int = 15,
) -> Tuple[str, Optional[List[List]], int, float]:
    """Runs elf_pair.exe on a single puzzle."""
    t0 = time.time()
    inp = [f"{len(seeds)} {len(targets)} {limit} {len(prog)}"]
    inp.append(" ".join(map(str, seeds)))
    inp.append(" ".join(map(str, targets)))
    for s in prog:
        inp.append(f"{s[0]} {s[1]} {s[2]} {s[3]}")
    payload = "\n".join(inp) + "\n"

    cmd = [
        str(ELF_PAIR_EXE),
        str(width),
        str(attempts),
        str(step),
        str(pairs),
        str(groups),
    ]

    try:
        res = subprocess.run(cmd, input=payload, text=True, capture_output=True, timeout=120)
        dt = time.time() - t0
        if res.returncode == 0 and res.stdout.strip():
            tokens = res.stdout.strip().split()
            n_out = int(tokens[0])
            if n_out < len(prog):
                # Parse reconstructed instructions
                new_prog = []
                idx = 1
                for _ in range(n_out):
                    op = tokens[idx]
                    a = int(tokens[idx + 1])
                    b = int(tokens[idx + 2])
                    d = int(tokens[idx + 3])
                    new_prog.append([op, a, b, d])
                    idx += 4

                # Full ElfVM verification
                vm = ElfVM(48, limit)
                val_res = vm.run_program(seeds, new_prog, set(targets))
                if val_res["success"]:
                    return pid, new_prog, n_out, dt
    except Exception:
        pass

    dt = time.time() - t0
    return pid, None, len(prog), dt


def main():
    parser = argparse.ArgumentParser(description="Parallel Elf-Pair Optimizer")
    parser.add_argument("--submission", type=str, default="submissions/submission_SOTA_best.csv")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--attempts", type=int, default=6)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--groups", type=int, default=15)
    args = parser.parse_args()

    project_dir = Path(__file__).parent
    puzzles = load_puzzles(project_dir / "data" / "puzzles.csv")

    sub_path = Path(args.submission)
    current_sub = {}
    with open(sub_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            current_sub[r["id"]] = json.loads(r["program"])

    initial_total = sum(len(p) for p in current_sub.values())

    # Sort hardest first
    ranked_pids = sorted(puzzles.keys(), key=lambda p_id: len(current_sub[p_id]), reverse=True)
    target_pids = ranked_pids[: args.count]

    print("=" * 60)
    print("      SANTA 2026 - PARALLEL ELF-PAIR JOINT REBUILDER")
    print("=" * 60)
    print(f"Current Portfolio Score: {initial_total:,}")
    print(f"Targeting Top {len(target_pids)} Hardest Puzzles")
    print(f"Hardest in batch: {target_pids[0]} ({len(current_sub[target_pids[0]])} steps)")
    print(f"Lowest in batch:  {target_pids[-1]} ({len(current_sub[target_pids[-1]])} steps)")
    print(f"Workers: {args.workers} | Width: {args.width} | Step: {args.step} | Groups: {args.groups}")
    print("=" * 60)

    total_gain = 0
    improved_count = 0
    t_start = time.time()

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                run_elf_pair,
                pid,
                puzzles[pid].starting_values,
                puzzles[pid].targets,
                puzzles[pid].value_limit,
                current_sub[pid],
                args.width,
                args.attempts,
                args.step,
                args.pairs,
                args.groups,
            ): pid
            for pid in target_pids
        }

        for i, future in enumerate(as_completed(futures), 1):
            pid, new_prog, new_len, dt = future.result()
            old_len = len(current_sub[pid])
            diff = old_len - new_len
            if new_prog is not None and diff > 0:
                current_sub[pid] = new_prog
                total_gain += diff
                improved_count += 1
                running_total = sum(len(p) for p in current_sub.values())
                print(f"[{i:2d}/{len(target_pids)}] GAIN! {pid}: {old_len} -> {new_len} (-{diff} steps, {dt:.1f}s) | Score: {running_total:,}", flush=True)

                # Save checkpoint immediately
                with open(sub_path, "w", encoding="utf-8", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["id", "program"])
                    for p_id in sorted(puzzles):
                        writer.writerow([p_id, json.dumps(current_sub[p_id], separators=(",", ":"))])
            else:
                print(f"[{i:2d}/{len(target_pids)}] {pid}: {old_len} steps (tied, {dt:.1f}s)", flush=True)

    dt_total = time.time() - t_start
    final_total = sum(len(p) for p in current_sub.values())
    print("\n" + "=" * 60)
    print("         OPTIMIZATION BATCH FINISHED")
    print("=" * 60)
    print(f"Total instructions saved: {total_gain}")
    print(f"Puzzles improved:        {improved_count}")
    print(f"New Portfolio Score:     {final_total:,} (initial: {initial_total:,})")
    print(f"Elapsed Time:            {dt_total:.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
