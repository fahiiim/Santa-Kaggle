"""Elf Virtual Machine (VM) and Simulator for Santa 2026.

Simulates execution of arithmetic programs on a register-based virtual machine,
validates value limits, and tracks target hit status.
"""

from typing import List, Set, Tuple, Union, Dict, Any


class ElfVM:
    """Simulator for the Elf Calculator virtual machine."""

    def __init__(self, num_registers: int = 48, value_limit: int = 2**63 - 1):
        self.num_registers = num_registers
        self.value_limit = value_limit
        self.registers = [0] * num_registers

    def load_starting_values(self, starting_values: List[int]) -> None:
        """Reset registers and place initial values in the first registers."""
        self.registers = [0] * self.num_registers
        for i, val in enumerate(starting_values):
            if i < self.num_registers:
                self.registers[i] = val

    def execute_instruction(self, inst: List[Union[str, int]]) -> int:
        """Execute a single instruction [op, src1, src2, dest].

        Args:
            inst: 4-element list/tuple [op, src1, src2, dest]

        Returns:
            The newly computed value stored in registers[dest].

        Raises:
            ValueError: If operands, registers, or value limits are violated.
            ZeroDivisionError: If division by zero occurs.
        """
        op, s1, s2, dest = inst[0], int(inst[1]), int(inst[2]), int(inst[3])

        if not (0 <= s1 < self.num_registers and 0 <= s2 < self.num_registers and 0 <= dest < self.num_registers):
            raise ValueError(f"Register index out of range: {inst}")

        v1 = self.registers[s1]
        v2 = self.registers[s2]

        if op == '+':
            val = v1 + v2
        elif op == '-':
            val = v1 - v2
        elif op == '*':
            val = v1 * v2
        elif op == '/':
            if v2 == 0:
                raise ZeroDivisionError(f"Division by zero at instruction: {inst}")
            val = v1 // v2
        else:
            raise ValueError(f"Unknown operator '{op}' in instruction: {inst}")

        if val < 0 or val > self.value_limit:
            raise ValueError(f"Value {val} outside bounds [0, {self.value_limit}] at instruction: {inst}")

        self.registers[dest] = val
        return val

    def run_program(
        self,
        starting_values: List[int],
        program: List[List[Union[str, int]]],
        targets: Set[int],
    ) -> Dict[str, Any]:
        """Run an entire program and verify target coverage.

        Args:
            starting_values: Initial values loaded into r[0], r[1], ...
            program: Sequence of instructions.
            targets: Set of target integer values to hit.

        Returns:
            Dictionary containing:
                - success: bool (whether all targets were hit)
                - steps: int (number of instructions executed)
                - hit_targets: set of targets successfully hit
                - missing_targets: set of targets not yet reached
                - error: str or None
        """
        self.load_starting_values(starting_values)
        remaining = set(targets)
        hit_targets = set()

        # Check if any starting values directly match targets
        for val in self.registers:
            if val in remaining:
                hit_targets.add(val)
                remaining.remove(val)

        for step_idx, inst in enumerate(program):
            try:
                val = self.execute_instruction(inst)
                if val in remaining:
                    hit_targets.add(val)
                    remaining.remove(val)
            except Exception as e:
                return {
                    "success": False,
                    "steps": step_idx + 1,
                    "total_instructions": len(program),
                    "hit_targets": hit_targets,
                    "missing_targets": remaining,
                    "error": f"Step {step_idx}: {str(e)}",
                }

        return {
            "success": len(remaining) == 0,
            "steps": len(program),
            "total_instructions": len(program),
            "hit_targets": hit_targets,
            "missing_targets": remaining,
            "error": None,
        }
