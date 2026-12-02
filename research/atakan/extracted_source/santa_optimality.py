"""Independent evaluator and exact search for Santa 2026 small puzzles."""

import csv
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter


@dataclass(frozen=True)
class Puzzle:
    id: str
    start: tuple
    targets: tuple
    limit: int
    registers: int = 48
    family: str = ""


@dataclass(frozen=True)
class Replay:
    length: int
    first_complete: int
    target_steps: dict


def read_puzzles(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        puzzles = {}
        for row in rows:
            puzzle = Puzzle(
                row["id"], tuple(json.loads(row["starting_values"])),
                tuple(json.loads(row["targets"])), int(row["value_limit"]),
                int(row["registers"]), row.get("family", ""),
            )
            if puzzle.id in puzzles:
                raise ValueError(f"Duplicate puzzle ID in {path}: {puzzle.id}")
            puzzles[puzzle.id] = puzzle
        return puzzles


def read_programs(path, puzzle_ids):
    # Python's default CSV field limit equals the competition cell cap in
    # characters. Allow larger fields here to report the offending puzzle ID.
    csv.field_size_limit(max(csv.field_size_limit(), 8 * 1024 * 1024))
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.reader(handle, strict=True)
        if next(rows, None) != ["id", "program"]:
            raise ValueError(f"{path}: expected exactly the columns id,program")
        inputs = {}
        for row in rows:
            if len(row) != 2:
                raise ValueError(f"{path}, line {rows.line_num}: expected two fields")
            puzzle_id, cell = row
            if puzzle_id not in puzzle_ids or puzzle_id in inputs:
                raise ValueError(f"{path}: unknown or duplicate puzzle ID {puzzle_id!r}")
            inputs[puzzle_id] = cell
        return inputs


def replay(puzzle, program):
    if not isinstance(program, list) or len(program) > 4096:
        raise ValueError("Expected a JSON list with at most 4,096 instructions")
    registers = list(puzzle.start) + [None] * (puzzle.registers - len(puzzle.start))
    missing = set(puzzle.targets)
    reached = {value: 0 for value in puzzle.start if value in missing}
    missing.difference_update(reached)
    complete = None if missing else 0

    for step, instruction in enumerate(program, 1):
        if not isinstance(instruction, list) or len(instruction) != 4:
            raise ValueError(f"Step {step}: expected [operator, source, source, destination]")
        op, i, j, d = instruction
        if any(type(index) is not int or not 0 <= index < puzzle.registers for index in (i, j, d)):
            raise ValueError(f"Step {step}: register index out of range or not an integer")
        left, right = registers[i], registers[j]
        if left is None or right is None:
            raise ValueError(f"Step {step}: read from an undefined register")
        if op == "+":
            result = left + right
        elif op == "-":
            result = left - right
        elif op == "*":
            result = left * right
        elif op == "/":
            if left % right:
                raise ValueError(f"Step {step}: {left} / {right} is not exact")
            result = left // right
        else:
            raise ValueError(f"Step {step}: unknown operator {op!r}")
        if not 1 <= result <= puzzle.limit:
            raise ValueError(f"Step {step}: result {result} outside [1, {puzzle.limit}]")
        registers[d] = result
        if result in missing:
            missing.remove(result)
            reached[result] = step
            if not missing:
                complete = step

    if complete is None:
        raise ValueError(f"Missing {len(missing)} target(s), including {sorted(missing)[:4]}")
    return Replay(len(program), complete, reached)


def check_cell(puzzle, text):
    if len(text.encode("utf-8")) > 131072:
        raise ValueError("Program cell is larger than 128 KiB")
    program = json.loads(text)
    return program, replay(puzzle, program)


# %% Exact search


@dataclass(frozen=True)
class SearchResult:
    status: str
    lower: int
    program: list | None
    states: int = 0

    @property
    def optimum(self):
        return self.lower if self.status == "proved" else None


def _number_bits(mask):
    while mask:
        bit = mask & -mask
        yield bit, bit.bit_length()
        mask ^= bit


def _pair_operations(a, b):
    # Called with a >= b. For equal inputs, subtraction would produce zero.
    yield a + b, "+", a, b
    yield a * b, "*", a, b
    if a > b:
        yield a - b, "-", a, b
    if a % b == 0:
        yield a // b, "/", a, b


def _pair_masks(limit):
    table = [[0] * (limit + 1) for _ in range(limit + 1)]
    for a in range(1, limit + 1):
        for b in range(1, a + 1):
            for value, _, _, _ in _pair_operations(a, b):
                if value <= limit:
                    table[a][b] |= 1 << (value - 1)
    return table


def _compile(puzzle, goal, parent, root):
    edges = []
    while goal != root:
        before = parent[goal]
        edges.append((before, (goal ^ before).bit_length()))
        goal = before

    # Every live value needs one slot. Duplicate initial values can be overwritten.
    by_value = {}
    available = []
    for index, value in enumerate(puzzle.start):
        if value in by_value:
            available.append(index)
        else:
            by_value[value] = index
    available.extend(range(len(puzzle.start), puzzle.registers))
    slots = iter(available)
    program = []
    for before, value in reversed(edges):
        numbers = [number for _, number in _number_bits(before)]
        for a in numbers:
            recipe = next(
                ((op, left, right) for b in numbers if b <= a
                 for result, op, left, right in _pair_operations(a, b) if result == value),
                None,
            )
            if recipe is not None:
                op, left, right = recipe
                destination = next(slots)
                program.append([op, by_value[left], by_value[right], destination])
                by_value[value] = destination
                break
        else:
            raise AssertionError("Search edge has no arithmetic witness")
    return program


def exact_small(puzzle, reference=None, *, max_states=60_000, seconds=0.8):
    """Prove an optimum or return a valid lower bound and any known witness."""
    start, targets = set(puzzle.start), set(puzzle.targets)
    missing_count = len(targets - start)
    if not missing_count:
        return SearchResult("proved", 0, [])

    incumbent = None
    if reference is not None:
        prefix = replay(puzzle, reference).first_complete
        incumbent = reference[:prefix]
        if prefix == missing_count:
            return SearchResult("proved", prefix, incumbent)
    if puzzle.limit > puzzle.registers or puzzle.limit > 48:
        return SearchResult("outside exact range", missing_count, incumbent)

    root = sum(1 << (n - 1) for n in start)
    target_mask = sum(1 << (n - 1) for n in targets)
    pairs = _pair_masks(puzzle.limit)
    parent = {root: None}
    frontier = deque([(root, missing_count)])
    deadline = perf_counter() + seconds

    while frontier:
        mask, bound = frontier.popleft()
        if incumbent is not None and bound >= len(incumbent):
            return SearchResult("proved", len(incumbent), incumbent, len(parent))
        if mask & target_mask == target_mask:
            program = _compile(puzzle, mask, parent, root)
            assert replay(puzzle, program).length == bound
            return SearchResult("proved", bound, program, len(parent))
        if perf_counter() >= deadline:
            return SearchResult("time limit", bound, incumbent, len(parent))

        possible = 0
        numbers = [value for _, value in _number_bits(mask)]
        for i, a in enumerate(numbers):
            row = pairs[a]
            for b in numbers[:i + 1]:
                possible |= row[b]

        new_values = possible & ~mask
        reachable_targets = new_values & target_mask
        if reachable_targets:
            # This target must be produced eventually. Producing it now
            # preserves every live value and cannot increase the helper cost.
            new_values = reachable_targets & -reachable_targets
        for bit, _ in _number_bits(new_values):
            after = mask | bit
            if after in parent:
                continue
            is_target = bool(target_mask & bit)
            next_bound = bound if is_target else bound + 1
            if incumbent is not None and next_bound >= len(incumbent):
                continue
            if len(parent) >= max_states:
                return SearchResult("state limit", bound, incumbent, len(parent))
            parent[after] = mask
            entry = (after, next_bound)
            if is_target:
                frontier.appendleft(entry)
            else:
                frontier.append(entry)

    if incumbent is not None:
        return SearchResult("proved", len(incumbent), incumbent, len(parent))
    return SearchResult("unreachable", missing_count, None, len(parent))


# %% Audit


def audit(puzzles, inputs, *, max_states=60_000, seconds_per_puzzle=0.8, total_seconds=25):
    """Compare a CSV's programs with checked witnesses and certified optima."""
    valid_programs = {}
    rows = []
    search_used = 0.0
    # Spend the exact-search budget on the smallest domains first.
    for puzzle_id, puzzle in sorted(puzzles.items(), key=lambda item: (item[1].limit, item[0])):
        row = {
            "id": puzzle_id, "family": puzzle.family, "value_limit": puzzle.limit,
            "targets": len(set(puzzle.targets)), "given": None, "lower_bound": None,
            "best_known": None, "optimal": None, "exact_gap": None,
            "verified_saving": None, "trailing": None, "states": 0, "status": "", "error": "",
        }
        original = None
        try:
            if puzzle_id in inputs:
                original, info = check_cell(puzzle, inputs[puzzle_id])
                row["given"] = info.length
                row["trailing"] = info.length - info.first_complete
        except ValueError as error:
            row.update(status="invalid program", error=str(error))
            rows.append(row)
            continue

        budget = min(seconds_per_puzzle, max(0, total_seconds - search_used))
        t0 = perf_counter()
        result = exact_small(puzzle, original, max_states=max_states, seconds=budget)
        search_used += perf_counter() - t0
        status = "batch time limit" if budget == 0 and result.status == "time limit" else result.status
        row.update(lower_bound=result.lower, optimal=result.optimum, states=result.states, status=status)
        if result.program is not None:
            best = replay(puzzle, result.program).length
            if row["given"] is not None and best > row["given"]:
                raise AssertionError(f"Candidate worsened {puzzle_id}")
            row["best_known"] = best
            valid_programs[puzzle_id] = result.program
            if row["given"] is not None:
                row["verified_saving"] = row["given"] - best
                if result.optimum is not None:
                    row["exact_gap"] = row["given"] - result.optimum
        if original is None and result.program is None:
            row["error"] = "No input program was provided"
        rows.append(row)
    return rows, valid_programs


def write_improved_submission(path, programs, puzzles):
    if set(programs) != set(puzzles):
        raise ValueError("A scored submission must cover every puzzle ID")
    rows = []
    for puzzle_id, puzzle in puzzles.items():
        cell = json.dumps(programs[puzzle_id], separators=(",", ":"))
        check_cell(puzzle, cell)
        rows.append((puzzle_id, cell))
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "program"])
        writer.writerows(rows)
