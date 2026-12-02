"""Data parsing and submission utilities for Santa 2026."""

import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Set, Union, Dict, Any, Optional
import pandas as pd


@dataclass
class Puzzle:
    id: str
    starting_values: List[int]
    targets: List[int]
    value_limit: int
    registers: int
    family: Optional[str] = None
    design_tier: Optional[str] = None
    lower_bound: Optional[int] = None


def load_puzzles(csv_path: Union[str, Path]) -> Dict[str, Puzzle]:
    """Load puzzles from CSV file into a dictionary of Puzzle objects.

    Args:
        csv_path: Path to puzzles.csv or practice_puzzles.csv

    Returns:
        Dictionary mapping puzzle_id -> Puzzle instance.
    """
    df = pd.read_csv(csv_path)
    puzzles = {}

    for _, row in df.iterrows():
        pid = str(row['id'])
        s_vals = ast.literal_eval(row['starting_values']) if isinstance(row['starting_values'], str) else row['starting_values']
        t_vals = ast.literal_eval(row['targets']) if isinstance(row['targets'], str) else row['targets']
        v_lim = int(row['value_limit'])
        n_regs = int(row['registers'])

        family = row.get('family', None)
        tier = row.get('design_tier', None)
        lb = int(row['lower_bound']) if ('lower_bound' in row and pd.notna(row['lower_bound'])) else None

        puzzles[pid] = Puzzle(
            id=pid,
            starting_values=s_vals,
            targets=t_vals,
            value_limit=v_lim,
            registers=n_regs,
            family=family,
            design_tier=tier,
            lower_bound=lb,
        )

    return puzzles


def load_submission(csv_path: Union[str, Path]) -> Dict[str, List[List[Union[str, int]]]]:
    """Load submission file into a dictionary mapping puzzle_id -> program.

    Args:
        csv_path: Path to submission.csv

    Returns:
        Dictionary mapping puzzle_id -> instruction list.
    """
    df = pd.read_csv(csv_path)
    submission = {}
    for _, row in df.iterrows():
        pid = str(row['id'])
        prog = json.loads(row['program']) if isinstance(row['program'], str) else row['program']
        submission[pid] = prog
    return submission


def save_submission(
    submission: Dict[str, List[List[Union[str, int]]]],
    output_path: Union[str, Path],
) -> None:
    """Save submission dictionary to Kaggle-compliant CSV file.

    Args:
        submission: Dict of puzzle_id -> instruction list.
        output_path: Destination CSV path.
    """
    rows = []
    for pid, prog in submission.items():
        rows.append({
            'id': pid,
            'program': json.dumps(prog, separators=(',', ':'))
        })
    df = pd.DataFrame(rows)
    # Ensure correct column ordering
    df = df[['id', 'program']]
    df.to_csv(output_path, index=False)
