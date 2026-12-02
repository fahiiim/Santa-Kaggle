"""Factorization and Arithmetic Chain Solver for Santa 2026.

Leverages:
1. Pollard's Rho & Trial Division: ultra-fast integer factorization
2. Multiplicative decomposition: T = A * B (replaces 60 addition steps with factor synthesis)
3. Starting value integration: factors using starting values directly
4. Strict Register Tracking: maintains valid register mappings and bounds checks
"""

import math
from typing import List, Set, Tuple, Union, Dict, Optional
from src.parser import Puzzle


def pollard_rho(n: int) -> Optional[int]:
    """Pollard's rho algorithm to find a non-trivial factor of n in microseconds."""
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3

    for c in [1, 2, 3, 5]:
        x = 2
        y = 2
        d = 1
        steps = 0
        while d == 1 and steps < 2000:
            x = (x * x + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            d = math.gcd(abs(x - y), n)
            steps += 1
        if 1 < d < n:
            return d
    return None


class FactorSolver:
    """Solves puzzles by factorizing targets and chaining arithmetic instructions."""

    def __init__(self, one_reg: int = 4, first_scratch: int = 5):
        self.one_reg = one_reg
        self.first_scratch = first_scratch

    def _get_factor_pair(self, n: int) -> Optional[Tuple[int, int]]:
        """Find a factor pair (a, b) such that a * b = n with a and b > 1."""
        if n < 4:
            return None

        # Quick trial division for small primes
        limit = min(int(math.isqrt(n)), 5000)
        for d in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]:
            if n % d == 0:
                return (d, n // d)

        for d in range(49, limit + 1, 2):
            if n % d == 0:
                return (d, n // d)

        # Pollard's Rho for larger factors
        factor = pollard_rho(n)
        if factor is not None and 1 < factor < n:
            return (factor, n // factor)

        return None

    def solve(self, puzzle: Puzzle) -> List[List[Union[str, int]]]:
        """Generate an optimized arithmetic program for the given puzzle."""
        program: List[List[Union[str, int]]] = []
        num_regs = puzzle.registers
        val_limit = puzzle.value_limit

        reg_val = [0] * num_regs
        val_to_reg: Dict[int, int] = {}

        # Load starting values (registers 0 .. len(starting_values)-1 are protected)
        num_protected = len(puzzle.starting_values)
        for i, val in enumerate(puzzle.starting_values):
            if i < num_regs:
                reg_val[i] = val
                val_to_reg[val] = i

        # Identify non-zero starting value to create 1
        s_nonzero = 0
        for i, val in enumerate(puzzle.starting_values):
            if val != 0:
                s_nonzero = i
                break

        # Generate 1 into one_reg (one_reg is also protected)
        one_reg = max(num_protected, self.one_reg)
        program.append(["/", s_nonzero, s_nonzero, one_reg])
        reg_val[one_reg] = 1
        val_to_reg[1] = one_reg

        first_scratch = one_reg + 1
        current_scratch = first_scratch

        def emit(op: str, s1: int, s2: int, dest: int) -> int:
            """Emit an instruction, simulate it, and update register tracking."""
            v1 = reg_val[s1]
            v2 = reg_val[s2]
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

            # Evict old value from val_to_reg if present
            old_val = reg_val[dest]
            if old_val in val_to_reg and val_to_reg[old_val] == dest:
                del val_to_reg[old_val]

            reg_val[dest] = v
            val_to_reg[v] = dest
            return v

        def alloc_scratch() -> int:
            """Allocate next scratch register in round-robin order."""
            nonlocal current_scratch
            r = current_scratch
            current_scratch += 1
            if current_scratch >= num_regs:
                current_scratch = first_scratch
            return r

        def synthesize(target: int) -> int:
            """Ensure target is present in a register, synthesizing if needed."""
            if target in val_to_reg and reg_val[val_to_reg[target]] == target:
                return val_to_reg[target]

            if target == 1:
                return one_reg

            # Check if target can be factored into a * b
            factors = self._get_factor_pair(target)
            if factors is not None:
                fa, fb = factors
                if fa * fb <= val_limit:
                    try:
                        ra = synthesize(fa)
                        rb = synthesize(fb)
                        rd = alloc_scratch()
                        emit("*", ra, rb, rd)
                        return rd
                    except Exception:
                        pass

            # Fallback to Horner doubling / adding 1
            bits = bin(target)[2:]
            rd = alloc_scratch()
            emit("*", one_reg, one_reg, rd)  # rd = 1

            for bit in bits[1:]:
                emit("+", rd, rd, rd)
                if bit == "1":
                    emit("+", rd, one_reg, rd)

            return rd

        # Targets to fulfill
        remaining_targets = set(puzzle.targets)
        for t in list(remaining_targets):
            if t in val_to_reg:
                remaining_targets.remove(t)

        sorted_targets = sorted(remaining_targets)

        for target in sorted_targets:
            if target in val_to_reg and reg_val[val_to_reg[target]] == target:
                continue

            # Check if target is a multiple of any existing register
            handled = False
            for exist_val in list(val_to_reg.keys()):
                if exist_val > 1 and target % exist_val == 0:
                    quotient = target // exist_val
                    exist_reg = val_to_reg[exist_val]
                    if reg_val[exist_reg] == exist_val and quotient > 0:
                        try:
                            q_reg = synthesize(quotient)
                            exist_reg = val_to_reg[exist_val]  # re-check reg
                            t_reg = alloc_scratch()
                            emit("*", exist_reg, q_reg, t_reg)
                            handled = True
                            break
                        except Exception:
                            pass

            if handled:
                continue

            # Standard synthesis
            try:
                synthesize(target)
            except Exception:
                # Absolute fallback: simple Horner into fresh register
                bits = bin(target)[2:]
                rd = alloc_scratch()
                emit("*", one_reg, one_reg, rd)
                for bit in bits[1:]:
                    emit("+", rd, rd, rd)
                    if bit == "1":
                        emit("+", rd, one_reg, rd)

        return program
