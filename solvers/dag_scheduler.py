"""DAG Extraction and Bélády Multi-Trial Register Scheduler for Santa 2026.

Extracts the exact computation DAG from an existing valid Elf Calculator program,
and searches over goal sequence permutations using Bélády's optimal page replacement
liveness heuristics to eliminate register spill recomputations.
"""

import random
from typing import List, Tuple, Dict, Optional, Set
from src.vm import ElfVM
from src.parser import Puzzle


class Recipe:
    __slots__ = ('value', 'left', 'right', 'op', 'cost')

    def __init__(self, value: int, left: int = -1, right: int = -1, op: Optional[str] = None, cost: int = 0):
        self.value = value
        self.left = left
        self.right = right
        self.op = op
        self.cost = cost


class ComputationGraph:
    def __init__(self, limit: int):
        self.limit = limit
        self.nodes: List[Recipe] = []
        self.at: Dict[int, int] = {}
        self.seeds: List[int] = []
        self.goals: List[int] = []

    def add(self, v: int, a: int = -1, b: int = -1, op: Optional[str] = None) -> int:
        if v in self.at:
            return self.at[v]
        idx = len(self.nodes)
        cost = 0 if op is None else 1 + self.nodes[a].cost + self.nodes[b].cost
        self.nodes.append(Recipe(v, a, b, op, min(cost, 1000)))
        self.at[v] = idx
        return idx

    def make(self, op: str, a: int, b: int) -> int:
        va = self.nodes[a].value
        vb = self.nodes[b].value
        if op == '+':
            v = va + vb
        elif op == '-':
            v = va - vb
        elif op == '*':
            v = va * vb
        elif op == '/':
            if vb == 0 or va % vb != 0:
                raise ValueError("Exact division violated")
            v = va // vb
        else:
            raise ValueError(f"Unknown op {op}")
        return self.add(v, a, b, op)


def extract_graph_from_program(puzzle: Puzzle, program: List[List]) -> Tuple[ComputationGraph, List[int]]:
    """Replays program and builds the exact DAG and the sequence order in which targets were reached."""
    g = ComputationGraph(puzzle.value_limit)
    bank = [-1] * puzzle.registers
    for i, s in enumerate(puzzle.starting_values):
        idx = g.add(s)
        g.seeds.append(idx)
        bank[i] = idx

    target_set = set(puzzle.targets)
    reached_targets_order = []
    seen_targets = set()

    for op, a, b, d in program:
        idx = g.make(op, bank[a], bank[b])
        bank[d] = idx
        v = g.nodes[idx].value
        if v in target_set and v not in seen_targets:
            seen_targets.add(v)
            reached_targets_order.append(idx)

    # In case any targets were in starting values
    for s in puzzle.starting_values:
        if s in target_set and s not in seen_targets:
            seen_targets.add(s)
            reached_targets_order.append(g.at[s])

    g.goals = [g.at[t] for t in puzzle.targets]
    return g, reached_targets_order


def allocate_registers(g: ComputationGraph, goals: List[int], mode: int = 1) -> List[List]:
    """Schedules the DAG with Bélády-style register allocation."""
    n = len(g.nodes)
    ready = [False] * n
    for s in g.seeds:
        ready[s] = True

    schedule = []

    def dfs(v: int):
        if ready[v]:
            return
        ready[v] = True
        r = g.nodes[v]
        dfs(r.left)
        dfs(r.right)
        schedule.append(v)

    for t in goals:
        dfs(t)

    uses = [[] for _ in range(n)]
    for i in range(len(schedule) - 1, -1, -1):
        r = g.nodes[schedule[i]]
        uses[r.left].append(i)
        if r.right != r.left:
            uses[r.right].append(i)

    bank_alloc = [-1] * 48
    location = [-1] * n
    seed_mask = [False] * n
    for i, s in enumerate(g.seeds):
        bank_alloc[i] = s
        location[s] = i
        seed_mask[s] = True

    out = []
    now = 0

    def ensure(v: int, lock: int) -> int:
        if location[v] >= 0:
            return location[v]
        r = g.nodes[v]
        a = ensure(r.left, lock)
        b = ensure(r.right, lock | (1 << a))

        dest = -1
        highest = -1.0
        for k in range(48):
            if (lock >> k) & 1:
                continue
            old = bank_alloc[k]
            if old < 0:
                dest = k
                break
            if seed_mask[old]:
                continue
            dist = 1e12 if not uses[old] else 1.0 + max(0, uses[old][-1] - now)
            expense = (1.0 + min(20, g.nodes[old].cost)) ** 1.5 if mode else 1.0
            prio = dist / expense
            if prio > highest:
                highest = prio
                dest = k

        if dest < 0:
            raise RuntimeError("Register pressure overflow")

        if bank_alloc[dest] >= 0:
            location[bank_alloc[dest]] = -1
        bank_alloc[dest] = v
        location[v] = dest
        out.append([r.op, a, b, dest])
        return dest

    for v in schedule:
        r = g.nodes[v]
        uses[r.left].pop()
        if r.right != r.left:
            uses[r.right].pop()
        ensure(v, 0)
        now += 1

    return out


def optimize_puzzle_schedule(
    puzzle: Puzzle,
    current_program: List[List],
    trials: int = 32,
    seed: int = 2026,
) -> List[List]:
    """Runs multiple goal sequence permutations and returns the shortest valid program."""
    try:
        g, actual_order = extract_graph_from_program(puzzle, current_program)
    except Exception:
        return current_program

    best_prog = current_program
    best_len = len(current_program)
    rng = random.Random(seed)

    # 1. Try actual trace order first
    for m in (0, 1):
        try:
            cand = allocate_registers(g, actual_order, mode=m)
            if len(cand) < best_len:
                vm = ElfVM(puzzle.registers, puzzle.value_limit)
                res = vm.run_program(puzzle.starting_values, cand, set(puzzle.targets))
                if res["success"]:
                    best_len = len(cand)
                    best_prog = cand
        except Exception:
            pass

    # 2. Try random permutations
    order = list(actual_order)
    for trial in range(trials):
        if trial == 0:
            order.reverse()
        else:
            rng.shuffle(order)

        for m in (0, 1):
            try:
                cand = allocate_registers(g, order, mode=m)
                if len(cand) < best_len:
                    vm = ElfVM(puzzle.registers, puzzle.value_limit)
                    res = vm.run_program(puzzle.starting_values, cand, set(puzzle.targets))
                    if res["success"]:
                        best_len = len(cand)
                        best_prog = cand
            except Exception:
                pass

    return best_prog
