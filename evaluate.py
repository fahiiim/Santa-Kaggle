"""Evaluation CLI for Santa 2026 submissions."""

import argparse
from pathlib import Path
from src.parser import load_puzzles, load_submission
from src.scorer import score_submission

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper


def main():
    parser = argparse.ArgumentParser(description="Evaluate Santa 2026 Submission")
    parser.add_argument(
        "--submission",
        type=str,
        default="data/sample_submission.csv",
        help="Path to submission CSV file",
    )
    parser.add_argument(
        "--puzzles",
        type=str,
        default="data/puzzles.csv",
        help="Path to puzzles CSV file",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N puzzles",
    )
    args = parser.parse_args()

    project_dir = Path(__file__).parent
    sub_path = project_dir / args.submission if not Path(args.submission).is_absolute() else Path(args.submission)
    puz_path = project_dir / args.puzzles if not Path(args.puzzles).is_absolute() else Path(args.puzzles)

    print(f"Loading puzzles from: {puz_path}")
    puzzles = load_puzzles(puz_path)
    if args.limit:
        limited_keys = list(puzzles.keys())[:args.limit]
        puzzles = {k: puzzles[k] for k in limited_keys}
        print(f"Limited evaluation to {len(puzzles)} puzzles.")

    print(f"Loading submission from: {sub_path}")
    submission = load_submission(sub_path)

    print("Scoring submission...")
    results = score_submission(puzzles, submission, show_progress=True)

    print("\n" + "=" * 50)
    print("           EVALUATION RESULTS")
    print("=" * 50)
    print(f"Submission Valid:       {'PASSED [OK]' if results['valid'] else 'FAILED [X]'}")
    print(f"Total Step Count:       {results['total_score']:,}")
    print(f"Puzzles Evaluated:      {results['num_puzzles']:,}")
    print(f"Average Steps/Puzzle:   {results['avg_steps_per_puzzle']:.2f}")
    print("=" * 50)

    # Report errors if any
    if not results["valid"]:
        print("\nFailures:")
        fail_count = 0
        for pid, detail in results["details"].items():
            if not detail["valid"]:
                print(f"  - {pid}: Error: {detail.get('error')}, Missing: {detail.get('missing_count')} targets")
                fail_count += 1
                if fail_count >= 10:
                    print("  ... and more")
                    break


if __name__ == "__main__":
    main()
