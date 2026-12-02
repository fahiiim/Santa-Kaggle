"""Windowed Addition Chain & Divisor Solver for Santa 2026.

Uses sliding-window exponentiation with an immutable precomputed odd-number table (1, 3, 5, ..., 31)
to achieve massive step count compression over binary doubling.
"""

from typing import List, Set, Tuple, Union, Dict
from src.parser import Puzzle
from .baseline_solver import BaselineSolver


class WindowSolver:
    """Sliding-window addition chain solver with immutable precomputed table."""

    def __init__(self, window_bits: int = 5):
        self.window_bits = window_bits

    def solve(self, puzzle: Puzzle) -> List[List[Union[str, int]]]:
        """Generate an optimized arithmetic program using sliding window chains."""
        val_limit = puzzle.value_limit

        # If value limit is too small to build a window table, use safe baseline
        if val_limit < 32:
            fallback = BaselineSolver()
            return fallback.solve(puzzle)

        program: List[List[Union[str, int]]] = []
        num_regs = puzzle.registers
        regs = [0] * num_regs

        # 1. Load starting values into r0, r1, ...
        num_start = len(puzzle.starting_values)
        for i, val in enumerate(puzzle.starting_values):
            if i < num_regs:
                regs[i] = val

        # Find non-zero starting value to create 1
        s_nonzero = 0
        for i, val in enumerate(puzzle.starting_values):
            if val != 0:
                s_nonzero = i
                break

        def emit(op: str, s1: int, s2: int, dest: int) -> int:
            v1, v2 = regs[s1], regs[s2]
            if op == '+':
                v = v1 + v2
            elif op == '-':
                v = v1 - v2
            elif op == '*':
                v = v1 * v2
            elif op == '/':
                v = v1 // v2
            else:
                raise ValueError(f"Unknown op: {op}")

            if v < 0 or v > val_limit:
                raise ValueError(f"Value limit exceeded: {v}")

            program.append([op, s1, s2, dest])
            regs[dest] = v
            return v

        # 2. Build immutable table of odd constants: 1, 3, 5, ..., max_odd
        odd_regs: Dict[int, int] = {}
        r_cursor = num_start

        # r_one = 1
        r_one = r_cursor
        emit('/', s_nonzero, s_nonzero, r_one)
        odd_regs[1] = r_one
        r_cursor += 1

        # r_two = 2
        r_two = r_cursor
        emit('+', r_one, r_one, r_two)
        r_cursor += 1

        # Precompute odds up to max_odd
        max_odd = min((1 << self.window_bits) - 1, val_limit)
        prev_odd_reg = r_one
        for odd in range(3, max_odd + 1, 2):
            if r_cursor >= num_regs - 5 or odd > val_limit:
                break
            curr_odd_reg = r_cursor
            emit('+', prev_odd_reg, r_two, curr_odd_reg)
            odd_regs[odd] = curr_odd_reg
            prev_odd_reg = curr_odd_reg
            r_cursor += 1

        # Dedicated accumulator register (never overlaps with constants)
        scratch_acc = r_cursor

        def synthesize_window(target: int, dest_reg: int) -> None:
            """Synthesize target into dest_reg using sliding-window addition chain."""
            if target in odd_regs:
                src_reg = odd_regs[target]
                emit('*', src_reg, r_one, dest_reg)
                return

            bits = bin(target)[2:]
            L = len(bits)

            # Find first window chunk starting at index 0
            w_len = min(self.window_bits, L)
            chunk = bits[:w_len]
            while len(chunk) > 1 and chunk[-1] == '0':
                chunk = chunk[:-1]

            val = int(chunk, 2)
            if val in odd_regs:
                src_reg = odd_regs[val]
                emit('*', src_reg, r_one, dest_reg)
            else:
                # Fallback initial chunk
                emit('*', r_one, r_one, dest_reg)
                for b in chunk[1:]:
                    emit('+', dest_reg, dest_reg, dest_reg)
                    if b == '1':
                        emit('+', dest_reg, r_one, dest_reg)

            i = len(chunk)
            while i < L:
                if bits[i] == '0':
                    emit('+', dest_reg, dest_reg, dest_reg)
                    i += 1
                else:
                    w_len = min(self.window_bits, L - i)
                    chunk = bits[i:i + w_len]
                    while len(chunk) > 1 and chunk[-1] == '0':
                        chunk = chunk[:-1]

                    # Shift accumulator by len(chunk)
                    for _ in range(len(chunk)):
                        emit('+', dest_reg, dest_reg, dest_reg)

                    # Add odd window value
                    w_val = int(chunk, 2)
                    if w_val in odd_regs:
                        w_reg = odd_regs[w_val]
                        emit('+', dest_reg, w_reg, dest_reg)
                    else:
                        for b in chunk:
                            emit('+', dest_reg, r_one, dest_reg)

                    i += len(chunk)

        # 3. Process all targets
        sorted_targets = sorted(set(puzzle.targets))

        for target in sorted_targets:
            synthesize_window(target, scratch_acc)

        return program
