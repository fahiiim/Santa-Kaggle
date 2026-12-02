"""Pure-Python / Numba implementation of Tony Li's Signed Quotient/Remainder Beam Search.

Re-synthesizes Elf Calculator programs from scratch or optimizes individual targets
using backward multi-factor beam search and Bélády register allocation.
"""

import math
from typing import List, Dict, Tuple, Optional, Set


def apply_op(op: str, a: int, b: int) -> int:
    if op == '+':
        return a + b
    elif op == '-':
        return a - b
    elif op == '*':
        return a * b
    elif op == '/':
        return a // b
    raise ValueError(f"Unknown op {op}")


class Expr:
    __slots__ = ('v', 'a', 'b', 'op', 'cost')

    def __init__(self, v: int, a: int = -1, b: int = -1, op: str = '', cost: int = 0):
        self.v = v
        self.a = a
        self.b = b
        self.op = op
        self.cost = cost


class Dictionary:
    def __init__(self, limit: int):
        self.limit = limit
        self.e: List[Expr] = []
        self.val_to_id: Dict[int, int] = {}
        self.sorted_cost: Dict[int, List[Tuple[int, int]]] = {0: [], 1: [], 2: []}
        self.n0 = 0
        self.n1 = 0

    def add(self, v: int, a: int, b: int, op: str, cost: int):
        if 0 < v <= self.limit and v not in self.val_to_id:
            idx = len(self.e)
            self.e.append(Expr(v, a, b, op, cost))
            self.val_to_id[v] = idx

    def combine(self, i: int, j: int, cost: int):
        a = self.e[i].v
        b = self.e[j].v

        # +
        if a + b <= self.limit:
            self.add(a + b, i, j, '+', cost)

        # -
        if a != b:
            if a > b:
                self.add(a - b, i, j, '-', cost)
            else:
                self.add(b - a, j, i, '-', cost)

        # *
        if a <= self.limit // b:
            self.add(a * b, i, j, '*', cost)

        # /
        if a > b and a % b == 0:
            self.add(a // b, i, j, '/', cost)
        if b > a and b % a == 0:
            self.add(b // a, j, i, '/', cost)

    def build(self, leaves: List[int]):
        self.e.clear()
        self.val_to_id.clear()
        for c in self.sorted_cost:
            self.sorted_cost[c].clear()

        for v in leaves:
            self.add(v, -1, -1, '', 0)

        self.n0 = len(self.e)
        for i in range(self.n0):
            for j in range(i + 1):
                self.combine(i, j, 1)

        self.n1 = len(self.e)
        for i in range(self.n0, self.n1):
            for j in range(self.n0):
                self.combine(i, j, 2)

        for i, expr in enumerate(self.e):
            if expr.cost in self.sorted_cost:
                self.sorted_cost[expr.cost].append((expr.v, i))

        for c in self.sorted_cost:
            self.sorted_cost[c].sort()


class State:
    __slots__ = ('v', 'cost', 'parent', 'factor', 'atom', 'op', 'rank')

    def __init__(self, v: int, cost: int, parent: int, factor: int, atom: int, op: str, rank: float):
        self.v = v
        self.cost = cost
        self.parent = parent
        self.factor = factor
        self.atom = atom
        self.op = op
        self.rank = rank


class BeamSearch:
    def __init__(self, d: Dictionary, width: int = 8, alpha: float = 0.18):
        self.d = d
        self.width = width
        self.alpha = alpha
        self.best = 1000
        self.end = -1
        self.terminal = -1
        self.history: List[State] = []
        self.next: List[State] = []
        self.visited: Dict[int, int] = {}

    def expr_cost(self, id_: int) -> int:
        return 0 if id_ < 0 else 1 + self.d.e[id_].cost

    def offer(self, p: int, v: int, f: int, a: int, op: str):
        if v <= 0 or v > self.d.limit:
            return

        cost = self.history[p].cost + self.expr_cost(f) + self.expr_cost(a)
        if cost >= self.best:
            return

        if v in self.d.val_to_id:
            t = self.d.val_to_id[v]
            if cost + self.d.e[t].cost < self.best:
                self.best = cost + self.d.e[t].cost
                self.end = len(self.history)
                self.terminal = t
                self.history.append(State(v, cost, p, f, a, op, 0.0))
            return

        if cost + 3 >= self.best or v >= self.history[p].v:
            return

        rank = cost + self.alpha * math.log2(float(v))
        if len(self.next) == self.width and rank >= self.next[-1].rank:
            return

        if v in self.visited and self.visited[v] <= cost:
            return

        # Check existing in next
        for i, s in enumerate(self.next):
            if s.v == v:
                if s.cost <= cost:
                    return
                self.next.pop(i)
                break

        new_state = State(v, cost, p, f, a, op, rank)
        # Insert sorted by rank
        idx = 0
        while idx < len(self.next) and self.next[idx].rank < rank:
            idx += 1
        self.next.insert(idx, new_state)

        if len(self.next) > self.width:
            self.next.pop()

    def expand(self, p: int):
        v = self.history[p].v

        # Binary search in sorted cost arrays for nearby atoms
        for arr in self.d.sorted_cost.values():
            if not arr:
                continue
            # Simple linear scan around insertion point
            idx = 0
            while idx < len(arr) and arr[idx][0] < v:
                idx += 1

            for k in range(-4, 4):
                pos = idx + k
                if 0 <= pos < len(arr):
                    a, id_ = arr[pos]
                    diff = abs(v - a)
                    if diff > 0:
                        self.offer(p, diff, -1, id_, '+' if v > a else 'r')

        # Multi-factor search with prime/anchor factors
        for i in range(self.d.n1):
            a = self.d.e[i].v
            if a <= 1:
                continue

            diff = abs(v - a)
            if diff:
                if diff in self.d.val_to_id:
                    self.offer(p, diff, -1, i, '+' if v > a else 'r')

            if a + v <= self.d.limit:
                if (a + v) in self.d.val_to_id:
                    self.offer(p, a + v, -1, i, '-')

            if a >= v:
                continue

            q = v // a
            r = v % a
            if r == 0:
                self.offer(p, q, i, -1, '+')
                continue

            if r in self.d.val_to_id:
                self.offer(p, q, i, self.d.val_to_id[r], '+')

            if a - r <= self.d.limit - v:
                comp = a - r
                if comp in self.d.val_to_id:
                    self.offer(p, q + 1, i, self.d.val_to_id[comp], '-')

    def search(self, target: int):
        self.history = [State(target, 0, -1, -1, -1, '', 0.0)]
        if target in self.d.val_to_id:
            self.end = 0
            self.terminal = self.d.val_to_id[target]
            self.best = self.d.e[self.terminal].cost
            return

        front = [0]
        for depth in range(16):
            if not front:
                break
            self.next.clear()
            for p in front:
                if self.history[p].cost + 3 < self.best:
                    self.expand(p)

            front.clear()
            for s in self.next:
                if s.cost + 3 >= self.best:
                    continue
                self.visited[s.v] = s.cost
                front.append(len(self.history))
                self.history.append(s)



class PuzzleSolver:
    def __init__(self, puzzle, width: int = 8, leafmax: int = 64, cheapest_first: bool = True):
        self.limit = puzzle.value_limit
        self.starts = list(puzzle.starting_values)
        self.targets = list(puzzle.targets)
        self.registers = puzzle.registers
        self.width = width
        self.leafmax = leafmax
        self.cheapest_first = cheapest_first

        self.defs: Dict[int, Expr] = {}
        self.args: Dict[int, Tuple[int, int]] = {}
        self.order: List[int] = []
        self.palette: List[int] = []

    def make(self, op: str, a: int, b: int) -> int:
        v = apply_op(op, a, b)
        if v <= 0 or v > self.limit:
            raise ValueError(f"Value out of bounds: {v}")
        if v not in self.defs:
            self.defs[v] = Expr(v, -1, -1, op)
            self.args[v] = (a, b)
            self.order.append(v)
        return v

    def power(self, k: int) -> int:
        v = 1 << k
        if v in self.defs:
            return v
        if k == 1:
            return self.make('+', 1, 1)
        right = self.power(k - k // 2)
        left = self.power(k // 2)
        return self.make('*', left, right)

    def binary(self, v: int) -> int:
        if v in self.defs:
            return v
        if v == 1:
            return self.make('/', self.starts[0], self.starts[0])
        h = self.binary(v // 2)
        twice = self.make('+', h, h)
        return self.make('+', twice, 1) if (v % 2) else twice

    def setup(self):
        for v in self.starts:
            self.defs[v] = Expr(v)
        if 1 not in self.defs:
            self.make('/', self.starts[0], self.starts[0])

        self.palette = [1]
        for k in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 32, 40, 48):
            if (1 << k) <= self.limit:
                self.palette.append(self.power(k))

        for i in (3, 5, 7, 9, 11, 13, 15, 17, 19, 23, 31):
            if i <= self.limit:
                if i not in self.defs:
                    if i in (11, 13, 19, 23):
                        base = 16 if i == 23 else 8
                        self.make('+', i - base, base)
                    elif (i & (i + 1)) == 0 and i + 1 <= self.limit:
                        self.make('-', i + 1, 1)
                    else:
                        self.binary(i)
                self.palette.append(i)

    def materialize(self, d: Dictionary, expr_id: int) -> int:
        expr = d.e[expr_id]
        if expr.v in self.defs:
            return expr.v
        right = self.materialize(d, expr.b)
        left = self.materialize(d, expr.a)
        return self.make(expr.op, left, right)

    def solve(self):
        self.setup()
        d = Dictionary(self.limit)
        remaining = [t for t in self.targets if t not in self.defs]
        done = set()

        while remaining:
            # Build current leaves
            leaves = []
            used = set()

            def add_leaf(val):
                if val not in used:
                    used.add(val)
                    leaves.append(val)

            for v in self.palette:
                add_leaf(v)
            for v in self.starts:
                add_leaf(v)
            for v in reversed(list(done)):
                if len(leaves) >= self.leafmax * 3 // 4:
                    break
                add_leaf(v)
            for v in reversed(self.order):
                if len(leaves) >= self.leafmax:
                    break
                add_leaf(v)

            d.build(leaves)

            # Choose which target to solve next
            chosen_idx = 0
            best_search = None
            if self.cheapest_first and len(remaining) > 1:
                best_cost = 1000000
                for idx, t in enumerate(remaining):
                    s = BeamSearch(d, width=self.width)
                    s.search(t)
                    if s.best < best_cost:
                        best_cost = s.best
                        chosen_idx = idx
                        best_search = s
                        if best_cost <= 1:
                            break
            else:
                best_search = BeamSearch(d, width=self.width)
                best_search.search(remaining[0])

            target = remaining.pop(chosen_idx)
            if target not in self.defs:
                if best_search.end < 0:
                    self.binary(target)
                else:
                    v = self.materialize(d, best_search.terminal)
                    p = best_search.end
                    while best_search.history[p].parent >= 0:
                        st = best_search.history[p]
                        if st.factor >= 0:
                            v = self.make('*', v, self.materialize(d, st.factor))
                        if st.atom >= 0:
                            a = self.materialize(d, st.atom)
                            v = self.make('-', a, v) if st.op == 'r' else self.make(st.op, v, a)
                        p = st.parent

                    if v != target:
                        raise RuntimeError(f"Search reconstruction failed for target {target}")

            done.add(target)

    def compile(self) -> List[List]:
        placed = set(self.starts)
        sequence = []

        def visit(v: int):
            if v in placed:
                return
            placed.add(v)
            a, b = self.args[v]
            visit(a)
            visit(b)
            sequence.append(v)

        for t in self.targets:
            visit(t)

        uses: Dict[int, List[int]] = {}
        for i in range(len(sequence) - 1, -1, -1):
            v = sequence[i]
            a, b = self.args[v]
            uses.setdefault(a, []).append(i)
            if a != b:
                uses.setdefault(b, []).append(i)

        bank = [0] * 48
        seeds = set(self.starts)
        for i, s in enumerate(self.starts):
            bank[i] = s

        program = []
        now = 0

        def emit(v: int, locked: int) -> int:
            nonlocal now
            try:
                found = bank.index(v)
                return found
            except ValueError:
                pass

            a, b = self.args[v]
            ra = emit(a, locked)
            rb = emit(b, locked | (1 << ra))

            dest = -1
            latest = -1
            for k in range(48):
                if (locked >> k) & 1:
                    continue
                old = bank[k]
                if old in seeds:
                    continue
                if old == 0:
                    dest = k
                    break
                next_use = 1000000 if not uses.get(old) else uses[old][-1]
                if next_use > latest:
                    dest = k
                    latest = next_use

            if dest < 0:
                raise RuntimeError("Register allocation failed")

            bank[dest] = v
            op = self.defs[v].op
            program.append([op, ra, rb, dest])
            return dest

        for v in sequence:
            a, b = self.args[v]
            uses[a].pop()
            if a != b:
                uses[b].pop()
            emit(v, 0)
            now += 1

        return program
