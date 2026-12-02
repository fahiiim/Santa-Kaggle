# Santa 2026: dictionary beam + greedy targets + graph simplification

Original deterministic arithmetic synthesis, released under Apache-2.0.
Code version: `7c92de5aeab411435f6bbf8ff003f5366a2394d2c1a0cdc97f3c499049d3d581`. Exact file hashes are in `release_manifest.json`.

## Verified results

- Prior dictionary baseline: 188858 instructions on 1000 puzzles.
- Acyclic graph simplification + scheduling: 185329, Kaggle submission 58528438 COMPLETE.
- Final per-puzzle portfolio: **167510** instructions, all 1000 valid.
- Kaggle submission **58532379**, COMPLETE, public score **167510**.
- All 200 practice puzzles: **34007** instructions, fully replayed.
- Practice family totals: `{"independent": 11498, "mixed": 10061, "multiplicative": 4823, "shared": 7568, "tiny": 57}`.

The local total equals Kaggle's returned total. There is no hidden-label training or
statistical holdout: targets are public synthesis specifications, not leaked labels.
The optimization heuristic is not a proof of minimality. Every candidate is checked
for positive integer results, exact division, limits, register definition/overwrites,
target coverage, instruction count, cell byte size and complete unique puzzle IDs.
Practice-family comparisons assess algorithm behavior; they do not estimate a hidden
leaderboard. The supplied competition validator additionally verified the final CSV.

## Method

Build dictionaries of expressions reachable in 0–2 operations from starting values,
small constants, previous targets and recent intermediate values. Backward beam search
uses quotient/remainder decompositions, with multiplication and signed offsets. The
new configuration uses beam width 3, leaf budget 128, heuristic weight .18 and greedy
estimated-cheapest-target-first order. A value DAG is allocated to 48 real registers.
Acyclic one-operation alternatives are accepted only when they reduce reachable nodes;
32 fixed-seed target schedules reduce rebuilding. Each puzzle keeps the shortest valid
program among baseline, baseline graph postprocessing and greedy generation. No public
program portfolios, cached answers, learned weights or external data are used.

## Exact reproduction

Requirements: Linux, Python 3.11.12 (standard library), g++ 13.3.0, C++17, four CPUs.
No GPU is needed: irregular bounded-integer search and hashing are CPU tasks.
Allow roughly 1–2 hours for scored generation on four CPUs; hardware affects runtime,
not results. Use Python without `-O` because replay uses assertions.

1. Accept the rules at https://www.kaggle.com/competitions/santa-2026 .
2. Obtain `puzzles.csv` and `practice_puzzles.csv` through the competition's data page.
3. Enter the `source_bundle` directory in the downloaded dataset (Kaggle expands
   the uploaded ZIP automatically). If using the local ZIP instead, extract it
   into a clean directory. Run from the directory containing `reproduce.py`:

```bash
python test_solver.py
python reproduce.py --puzzles /path/to/practice_puzzles.csv --outdir practice --workers 4
python reproduce.py --puzzles /path/to/puzzles.csv --outdir scored --workers 4
```

The final file is `scored/submission.csv`; `scored/submission.report.json` records the
input candidate hashes, selections and exact count. Intermediate candidates remain
preserved. All runs are deterministic (scheduling seed 20261118).
The notebook embeds the same source, runs synthetic tests by default and offers an
opt-in full reproduction cell. Its synthetic execution is not represented as a scored
competition run. Clear target-bearing outputs before public sharing.

## Provenance, rights and release safety

Every archive path is explicitly listed in `release_manifest.json`. The base source
is our own previously published Apache-2.0 code. Extensions and runners are original
work on this account. `SOURCES.md` gives conceptual attribution and upstream URLs;
no unverified-license third-party source has been copied. The repository and paper
references do not grant rights to their data and are not redistributed here.

Official competition input identifier: `santa-2026`. The competition inputs are not
included. Competition rule B4b requires restricting input access to participants;
therefore this release excludes input rows, labels, target-bearing program CSVs,
private logs, Kaggle responses, credentials and personal information. Only source,
documentation, license and aggregate validation results are published.
