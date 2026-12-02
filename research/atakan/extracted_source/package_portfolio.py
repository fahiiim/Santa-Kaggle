"""Package tested programs with a row-by-row provenance and score audit."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from santa_optimality import (
    check_cell, exact_small, read_programs, read_puzzles, write_improved_submission,
)


UPSTREAM = "https://www.kaggle.com/datasets/konbu17/santa-2026-elf-calculator-programs/versions/"
UPSTREAM_NOTEBOOK = "https://www.kaggle.com/code/konbu17/santa-2026-wider-dictionary-portfolio-163k"
SEEDS = {
    9: (143381, "d8ff067880d1aa40e79ea8b2b3014d8f1d460a1bbbc9bdb990f27a6df48f0396"),
    10: (143161, "222d5634db425f7a0b1025ef42162c1043b7634679f13205bb5ff9485d426fb6"),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_programs(path, puzzles):
    cells = read_programs(path, puzzles)
    if cells.keys() != puzzles.keys():
        raise ValueError(f"{path}: incomplete competition IDs")
    return {key: check_cell(puzzle, cells[key])[0] for key, puzzle in puzzles.items()}


def pass_name(raw):
    if not raw.startswith("window_"):
        return raw
    setting = int(raw.removeprefix("window_"))
    if setting <= -6000:
        return "shared_helper_graph_rewrite"
    if setting <= -4000:
        return "equal_cost_graph_perturbation"
    if setting <= -2000:
        return "graph_rewrite_two_helpers"
    if setting <= -1000:
        return "graph_rewrite_one_helper"
    if setting < 0:
        return "register_reschedule"
    if setting == 0:
        return "helper_elision"
    return "live_register_fragment"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--seed-version", type=int, choices=SEEDS, default=9)
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = Path("data/puzzles.csv")
    puzzles = read_puzzles(data)
    if puzzles.keys() != {f"scored_{i:04d}" for i in range(1, 1001)}:
        raise ValueError("Required all official puzzle IDs")

    seed = checked_programs(args.seed, puzzles)
    expected_score, expected_hash = SEEDS[args.seed_version]
    if digest(args.seed) != expected_hash or sum(map(len, seed.values())) != expected_score:
        raise ValueError(f"Expected the verified v{args.seed_version} seed")
    upstream = f"{UPSTREAM}{args.seed_version}"
    best = seed.copy()
    inherited = f"konbu17_v{args.seed_version}"
    origin = {key: inherited for key in puzzles}
    method = {key: "upstream" for key in puzzles}
    proofs = {}
    manifest_candidates = []
    for path in args.candidate:
        metadata = json.loads((path.parent / "verification.json").read_text(encoding="utf-8"))
        recorded_puzzles = metadata.get("puzzles_sha256", metadata.get("official_puzzles_sha256"))
        if metadata["submission_sha256"] != digest(path) or recorded_puzzles != digest(data):
            raise ValueError(f"{path}: verification metadata mismatch")
        all_programs = checked_programs(path, puzzles)
        if sum(map(len, all_programs.values())) != metadata.get("total", metadata.get("steps")):
            raise ValueError(f"{path}: independently replayed score mismatch")
        manifest_candidates.append({"name": path.parent.name, "sha256": digest(path), "audit": {
            key: value for key, value in metadata.items() if key != "selected_candidates"
        }})
        comparison = "provenance.csv" if "dataset" in metadata else "improvements.csv"
        with (path.parent / comparison).open(encoding="utf-8", newline="") as handle:
            improvements = {row["id"]: row for row in csv.DictReader(handle)}
        for key, program in all_programs.items():
            if len(program) < len(best[key]):
                best[key] = program
                info = improvements[key]
                origin[key] = info.get("origin", path.parent.name)
                recorded = info.get("last_pass", info.get("method", "upstream"))
                if path.parent.name.startswith("anchored-") and recorded.startswith("window_"):
                    variant = int(recorded.removeprefix("window_"))
                    if variant >= 300:
                        method[key] = "anchored_expression_pairs"
                    elif variant >= 200:
                        method[key] = "joint_target_factorization"
                    elif variant >= 100:
                        method[key] = "anchored_partial_rebuild"
                    else:
                        method[key] = "anchored_beam"
                else:
                    method[key] = pass_name(recorded)

    # Regenerate and prove the small programs directly from the puzzle,
    # keeping their provenance distinct from inherited or rewritten rows.
    for key, puzzle in puzzles.items():
        if puzzle.limit > min(48, puzzle.registers):
            continue
        result = exact_small(puzzle, max_states=200000, seconds=5)
        if result.optimum is None or result.optimum > len(best[key]):
            continue
        best[key] = result.program
        origin[key] = "independent_exact_search"
        method[key] = "exact"
        proofs[key] = result.optimum

    base_score = sum(map(len, seed.values()))
    score = sum(map(len, best.values()))
    saved = base_score - score
    improved = [key for key in puzzles if len(best[key]) < len(seed[key])]
    if saved <= 0 or any(len(best[key]) > len(seed[key]) for key in puzzles):
        raise ValueError("Portfolio must improve the fixed baseline with no per-puzzle regressions")
    args.out.mkdir(parents=True, exist_ok=False)
    dest = args.out / "submission.csv"
    write_improved_submission(dest, best, puzzles)
    if checked_programs(dest, puzzles) != best:
        raise AssertionError("Saved CSV did not round-trip")
    with (args.out / "provenance.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "seed_steps", "steps", "saved_steps", "origin", "last_pass", "proved_optimum"])
        for key in sorted(puzzles):
            writer.writerow([key, len(seed[key]), len(best[key]), len(seed[key]) - len(best[key]),
                             origin[key], method[key], proofs.get(key)])
    meta = {
        "dataset": "Santa 2026 | Verified Graph Rewrites",
        "input_source": upstream,
        "input_notebook": UPSTREAM_NOTEBOOK,
        "input_license": "Apache-2.0",
        "input_sha256": digest(args.seed),
        "official_puzzles_sha256": digest(data),
        "submission_sha256": digest(dest),
        "puzzles": len(puzzles),
        "validated": len(best),
        "seed_steps": base_score,
        "steps": score,
        "saved_steps": saved,
        "improved_puzzles": len(improved),
        "regressed_puzzles": 0,
        "independently_solved_and_proved": len(proofs),
        "inherited_unchanged_rows": sum(source == inherited for source in origin.values()),
        "published_score": None,
        "selected_candidates": manifest_candidates,
    }
    (args.out / "verification.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    notes = f"""# Santa 2026 | Verified Graph Rewrites

All **1,000** programs were replayed locally against the official Santa 2026 rules.
The portfolio uses **{score:,}** instructions, saving **{saved:,}** instructions across
**{len(improved)}** puzzles against the **{base_score:,}**-instruction v{args.seed_version} seed.
All other puzzle lengths are at most the seed length. The verifier proved
optimality and regenerated programs independently on **{len(proofs)}** small puzzles.

- `submission.csv` contains the complete program portfolio.
- `provenance.csv` identifies the origin, verified savings and any proof per ID.
- `verification.json` records hashes, checked source revisions and experiment scores.

The optimizer finds alternative arithmetic recipes by counting which nodes are
still required by the targets. It reschedules the shortened graph under the
48-register constraint and separately tests short fragments against the live
register values. It retains a program only after full replay verifies target
coverage, operation legality and a lower instruction count.

## Credits and license

The starting programs come from [konbu17's dataset]({upstream}) under Apache 2.0.
Version {args.seed_version} is the comparison reference. Earlier versions were also evaluated.
The [source notebook]({UPSTREAM_NOTEBOOK}) credits Tony Li and the other authors
whose open work contributed to that portfolio. The origin column marks unchanged
upstream rows, locally rewritten rows and independently synthesized rows.
The anchored search adapts [Tony Li's arithmetic beam solver](https://www.kaggle.com/code/tonylica/elf-calculator-with-register-reuse)
from konbu17's public notebook revision 371088332. It adds modular remainder
lookups and searches with values retained from the incumbent's dependency graph.
This dataset contains solutions and verification metadata. Kaggle provides the
official puzzle inputs on its [Data page](https://www.kaggle.com/competitions/santa-2026/data).
"""
    (args.out / "README.md").write_text(notes, encoding="utf-8")
    notice = (
        "Santa 2026 | Verified Graph Rewrites\n"
        "Derived in part from Santa 2026 Elf Calculator Programs by konbu17, "
        "licensed under Apache 2.0. See the upstream notebook for all credited contributors.\n"
        f"Upstream dataset: {upstream}\n"
        f"Upstream notebook: {UPSTREAM_NOTEBOOK}\n"
        "Arithmetic beam search by Tony Li, as published in konbu17's notebook revision 371088332.\n"
        "Modifications: alternative arithmetic recipes, live register rewrites, "
        "and independently solved small cases. Row assignments are in provenance.csv.\n"
    )
    (args.out / "NOTICE.txt").write_text(notice, encoding="utf-8")
    print(json.dumps({key: value for key, value in meta.items() if key != "selected_candidates"}))


if __name__ == "__main__":
    main()
