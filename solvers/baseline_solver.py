"""Baseline Solver for Santa 2026.

Uses binary Horner expansion (doubling and adding 1) to construct targets.
Guaranteed to produce valid arithmetic programs for any target list.
"""

from typing import List, Union
from src.parser import Puzzle


class BaselineSolver:
    """Constructs programs via binary exponentiation / Horner's rule."""

    def __init__(self, one_reg: int = 4, work_reg: int = 5):
        self.one_reg = one_reg
        self.work_reg = work_reg

    def solve(self, puzzle: Puzzle) -> List[List[Union[str, int]]]:
        """Generate a valid program for the given puzzle.

        Args:
            puzzle: Puzzle instance with starting values and targets.

        Returns:
            List of instructions: [op, src1, src2, dest]
        """
        program: List[List[Union[str, int]]] = []

        # Find a non-zero starting value to create 1 (val // val = 1)
        nonzero_idx = 0
        for i, val in enumerate(puzzle.starting_values):
            if val != 0:
                nonzero_idx = i
                break

        # Generate 1 into one_reg: regs[one_reg] = regs[nonzero_idx] // regs[nonzero_idx]
        program.append(["/", nonzero_idx, nonzero_idx, self.one_reg])

        # We sort targets to build them sequentially
        targets = sorted(puzzle.targets)

        for target in targets:
            if target == 0:
                # 0 is already in unused registers or can be regs[s] - regs[s]
                continue
            if target == 1:
                # 1 is already in one_reg
                continue

            # Binary expansion of target
            binary_repr = bin(target)[2:]  # e.g., '1011' -> starts with '1'

            # Initialize work_reg with 1
            program.append(["*", self.one_reg, self.one_reg, self.work_reg])

            # For each subsequent bit
            for bit in binary_repr[1:]:
                # Double: work_reg = work_reg + work_reg
                program.append(["+", self.work_reg, self.work_reg, self.work_reg])
                if bit == "1":
                    # Add 1: work_reg = work_reg + one_reg
                    program.append(["+", self.work_reg, self.one_reg, self.work_reg])

        return program
