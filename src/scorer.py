"""Scoring and verification engine for Santa 2026 submissions."""

from typing import Dict, List, Union, Tuple, Any
from pathlib import Path
from tqdm import tqdm
from .vm import ElfVM
from .parser import Puzzle, load_puzzles, load_submission


def score_submission(
    puzzles: Dict[str, Puzzle],
    submission: Dict[str, List[List[Union[str, int]]]],
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Verify all programs in submission against puzzles and compute the score.

    Args:
        puzzles: Dict of puzzle_id -> Puzzle
        submission: Dict of puzzle_id -> instruction list
        show_progress: Whether to show progress bar

    Returns:
        Summary dictionary with total score (step count), validity, and stats.
    """
    total_steps = 0
    all_valid = True
    results = {}
    pbar = tqdm(puzzles.items(), desc="Evaluating Submission", disable=not show_progress)

    for pid, puzzle in pbar:
        if pid not in submission:
            results[pid] = {
                "valid": False,
                "steps": 0,
                "error": "Missing puzzle from submission"
            }
            all_valid = False
            continue

        program = submission[pid]
        vm = ElfVM(num_registers=puzzle.registers, value_limit=puzzle.value_limit)
        sim_res = vm.run_program(
            starting_values=puzzle.starting_values,
            program=program,
            targets=set(puzzle.targets),
        )

        steps = len(program)
        total_steps += steps
        is_ok = sim_res["success"]

        if not is_ok:
            all_valid = False

        results[pid] = {
            "valid": is_ok,
            "steps": steps,
            "error": sim_res.get("error"),
            "missing_count": len(sim_res.get("missing_targets", set())),
            "hit_count": len(sim_res.get("hit_targets", set())),
            "total_targets": len(puzzle.targets)
        }

        if show_progress:
            pbar.set_postfix({"total_steps": total_steps, "valid": all_valid})

    return {
        "valid": all_valid,
        "total_score": total_steps,
        "num_puzzles": len(puzzles),
        "avg_steps_per_puzzle": total_steps / len(puzzles) if puzzles else 0,
        "details": results
    }
