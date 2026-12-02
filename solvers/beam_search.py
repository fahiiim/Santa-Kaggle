"""Beam Search and Heuristic State Space Solver for Santa 2026.

Searches for short arithmetic paths using forward graph exploration
and heuristic distance to target values.
"""

import heapq
from typing import List, Set, Tuple, Union, Dict, Optional
from src.parser import Puzzle


class BeamSearchSolver:
    """Explores the shortest arithmetic paths using priority beam search."""

    def __init__(self, beam_width: int = 64, max_depth: int = 15):
        self.beam_width = beam_width
        self.max_depth = max_depth

    def find_shortest_chain(
        self,
        initial_values: List[int],
        target: int,
        val_limit: int,
    ) -> Optional[List[Tuple[str, int, int, int]]]:
        """Search for a short sequence of operations from initial_values to target.

        Returns list of (op, val1, val2, result) or None if not found within max_depth.
        """
        if target in initial_values:
            return []

        # State representation: (cost_estimate, depth, current_values_tuple, history)
        # We prioritize numbers close to target or factors of target
        def heuristic(values: Tuple[int, ...]) -> int:
            closest_dist = min(abs(target - v) for v in values)
            # Bonus if any value divides target
            div_bonus = 0
            for v in values:
                if v > 1 and target % v == 0:
                    div_bonus = max(div_bonus, 20)
            return closest_dist - div_bonus

        initial_tuple = tuple(sorted(set(initial_values)))
        heap = [(heuristic(initial_tuple), 0, initial_tuple, [])]
        visited = {initial_tuple}

        for _ in range(self.max_depth):
            next_level = []
            for h_val, depth, vals, hist in heap:
                if target in vals:
                    return hist

                val_list = list(vals)
                n = len(val_list)

                # Generate successors by combining pairs
                for i in range(n):
                    v1 = val_list[i]
                    for j in range(i, n):
                        v2 = val_list[j]

                        # Addition
                        v_add = v1 + v2
                        if 0 <= v_add <= val_limit and v_add not in vals:
                            new_vals = tuple(sorted(set(val_list + [v_add])))
                            if new_vals not in visited:
                                visited.add(new_vals)
                                next_level.append((
                                    heuristic(new_vals),
                                    depth + 1,
                                    new_vals,
                                    hist + [('+', v1, v2, v_add)]
                                ))

                        # Multiplication
                        if v1 > 1 and v2 > 1:
                            v_mul = v1 * v2
                            if 0 <= v_mul <= val_limit and v_mul not in vals:
                                new_vals = tuple(sorted(set(val_list + [v_mul])))
                                if new_vals not in visited:
                                    visited.add(new_vals)
                                    next_level.append((
                                        heuristic(new_vals),
                                        depth + 1,
                                        new_vals,
                                        hist + [('*', v1, v2, v_mul)]
                                    ))

                        # Subtraction
                        if v1 != v2:
                            v_sub = abs(v1 - v2)
                            if 0 <= v_sub <= val_limit and v_sub not in vals:
                                new_vals = tuple(sorted(set(val_list + [v_sub])))
                                if new_vals not in visited:
                                    visited.add(new_vals)
                                    s_big, s_sml = (v2, v1) if v2 > v1 else (v1, v2)
                                    next_level.append((
                                        heuristic(new_vals),
                                        depth + 1,
                                        new_vals,
                                        hist + [('-', s_big, s_sml, v_sub)]
                                    ))

                        # Division
                        if v2 > 1 and v1 % v2 == 0:
                            v_div = v1 // v2
                            if v_div not in vals:
                                new_vals = tuple(sorted(set(val_list + [v_div])))
                                if new_vals not in visited:
                                    visited.add(new_vals)
                                    next_level.append((
                                        heuristic(new_vals),
                                        depth + 1,
                                        new_vals,
                                        hist + [('/', v1, v2, v_div)]
                                    ))

            if not next_level:
                break

            # Keep top beam_width states
            next_level.sort(key=lambda x: x[0])
            heap = next_level[:self.beam_width]

            # Check if target hit in beam
            for _, _, vals, hist in heap:
                if target in vals:
                    return hist

        return None
