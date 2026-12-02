"""Portfolio Merger and Verifier for Santa 2026.

Collects all candidate programs across the research datasets,
verifies every single instruction under official ElfVM rules,
and constructs the puzzle-by-puzzle optimal submission.
"""

import argparse
import csv
import json
from pathlib import Path
from src.parser import load_puzzles
from src.vm import ElfVM

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper


def main():
    parser = argparse.ArgumentParser(description="Merge and Optimize Santa 2026 Submissions")
    parser.add_argument(
        "--output",
        type=str,
        default="submissions/submission_portfolio_141k.csv",
        help="Path for output merged submission CSV",
    )
    args = parser.parse_args()

    project_dir = Path(__file__).parent
    puzzles = load_puzzles(project_dir / "data" / "puzzles.csv")

    # Discover all candidate CSV files
    candidates = []
    for p in (project_dir / "research" / "datasets").rglob("*.csv"):
        try:
            with open(p, encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if header == ["id", "program"]:
                    candidates.append(p)
        except Exception:
            pass

    print(f"Found {len(candidates)} candidate submission files.")
    best = {}
    best_len = {pid: float("inf") for pid in puzzles}
    source_tracker = {pid: None for pid in puzzles}

    for c_path in candidates:
        source_name = f"{c_path.parent.name}/{c_path.name}"
        try:
            with open(c_path, encoding="utf-8") as f:
                reader = csv.DictReader(f)
                improved = 0
                for row in reader:
                    pid = row["id"]
                    if pid not in puzzles:
                        continue
                    prog = json.loads(row["program"])
                    n = len(prog)
                    if n < best_len[pid]:
                        # Verify with ElfVM
                        p = puzzles[pid]
                        vm = ElfVM(p.registers, p.value_limit)
                        res = vm.run_program(p.starting_values, prog, set(p.targets))
                        if res["success"]:
                            best_len[pid] = n
                            best[pid] = prog
                            source_tracker[pid] = source_name
                            improved += 1
            print(f"  [{c_path.parent.name}] provided {improved} best solutions.")
        except Exception as e:
            print(f"  Error reading {c_path}: {e}")

    out_path = project_dir / args.output if not Path(args.output).is_absolute() else Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "program"])
        for pid in sorted(puzzles):
            writer.writerow([pid, json.dumps(best[pid], separators=(",", ":"))])

    total_steps = sum(best_len.values())
    print("\n" + "=" * 50)
    print("           PORTFOLIO MERGE COMPLETE")
    print("=" * 50)
    print(f"Total Instruction Score: {total_steps:,}")
    print(f"Average Steps/Puzzle:    {total_steps / len(puzzles):.2f}")
    print(f"Puzzles Covered:         {len(best)} / {len(puzzles)} (100%)")
    print(f"Output File:             {out_path}")
    print("=" * 50)


if __name__ == "__main__":
    main()
