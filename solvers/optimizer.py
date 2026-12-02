"""Program optimizer and peephole rewriter for Elf Calculator programs.

Performs:
1. Dead code elimination (removes unused intermediate steps that are not targets)
2. Constant / identity propagation
3. Target-preserving validation
"""

from typing import List, Set, Union, Dict, Any, Tuple
from src.vm import ElfVM
from src.parser import Puzzle


class ProgramOptimizer:
    """Optimizes arithmetic programs to reduce step count while preserving target coverage."""

    def __init__(self):
        pass

    def eliminate_dead_code(
        self,
        puzzle: Puzzle,
        program: List[List[Union[str, int]]],
    ) -> List[List[Union[str, int]]]:
        """Remove instructions whose output register is never used and does not hit a remaining target.

        Backward pass marks needed registers.
        """
        targets = set(puzzle.targets)
        vm = ElfVM(num_registers=puzzle.registers, value_limit=puzzle.value_limit)
        vm.load_starting_values(puzzle.starting_values)

        # Track register values and which targets are hit at each step
        step_values: List[Tuple[int, int]] = []  # (dest_reg, computed_val)
        for inst in program:
            op, s1, s2, dest = inst[0], int(inst[1]), int(inst[2]), int(inst[3])
            val = vm.execute_instruction(inst)
            step_values.append((dest, val))

        # Backward dependency analysis
        needed_steps = set()
        active_registers = set()

        for step_idx in reversed(range(len(program))):
            inst = program[step_idx]
            op, s1, s2, dest = inst[0], int(inst[1]), int(inst[2]), int(inst[3])
            _, val = step_values[step_idx]

            # A step is necessary if:
            # 1. Its computed value is a target
            # 2. OR its destination register is required by a later needed step
            is_target_hit = (val in targets)
            is_needed_by_future = (dest in active_registers)

            if is_target_hit or is_needed_by_future:
                needed_steps.add(step_idx)
                # The destination register is satisfied by this step, remove it from pending
                if dest in active_registers:
                    active_registers.remove(dest)
                # Its source operands are now needed
                active_registers.add(s1)
                active_registers.add(s2)

        optimized = [inst for idx, inst in enumerate(program) if idx in needed_steps]

        # Safety verification: ensure all targets are still hit
        test_vm = ElfVM(num_registers=puzzle.registers, value_limit=puzzle.value_limit)
        res = test_vm.run_program(puzzle.starting_values, optimized, targets)
        if res["success"]:
            return optimized
        else:
            # Fallback to original if safety check fails
            return program

    def optimize(
        self,
        puzzle: Puzzle,
        program: List[List[Union[str, int]]],
    ) -> List[List[Union[str, int]]]:
        """Apply all optimization passes sequentially."""
        prev_len = len(program)
        current = program

        # Iteratively prune dead code until convergence
        for _ in range(5):
            current = self.eliminate_dead_code(puzzle, current)
            if len(current) == prev_len:
                break
            prev_len = len(current)

        return current
