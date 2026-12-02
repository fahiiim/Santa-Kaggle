# relink.py: hub/link rewrite post-optimizer (our own code).
# Takes a valid program, rebuilds each target from an earlier value P (hub or target) as
#   T = P*m +- r,  T = (P +- r)*m,  T = P +- r,  T = P*m,  T = (P*m +- r)/q
# when that is cheaper than the target's private ancestry. Constants m, r cost 0 (available),
# 1 (one op over available values) or 2 (two ops). Then re-allocates registers by liveness.
import sys, json, math
from validate import load_puzzles, check_program

OPS = '+-*/'

def apply(op, a, b):
    if op == '+': return a + b
    if op == '-': return a - b if a > b else None
    if op == '*': return a * b
    if op == '/': return a // b if b and a % b == 0 else None

class Prog:
    def __init__(self, p, prog):
        self.p = p
        self.nodes = []  # (op, ia, ib, val, pos)
        reg = {}
        for k, v in enumerate(p['start']):
            self.nodes.append((None, None, None, v, -1.0 + k * 1e-3)); reg[k] = k
        for n, (op, i, j, d) in enumerate(prog):
            a, b = reg[i], reg[j]
            v = apply(op, self.nodes[a][3], self.nodes[b][3])
            self.nodes.append((op, a, b, v, float(n)))
            reg[d] = len(self.nodes) - 1
        self.cleanup()

    def cleanup(self):
        # keep first producer of each target + ancestors; drop dead nodes; renumber in pos order
        N = self.nodes
        tg = set(self.p['targets'])
        order = sorted(range(len(N)), key=lambda k: N[k][4])
        first = {}
        for k in order:
            v = N[k][3]
            if v in tg and v not in first: first[v] = k
        keep = set(); stack = list(first.values())
        while stack:
            k = stack.pop()
            if k in keep: continue
            keep.add(k)
            if N[k][0] is not None: stack += [N[k][1], N[k][2]]
        keep |= {k for k in range(len(N)) if N[k][0] is None and N[k][4] < 0}
        order = [k for k in order if k in keep]
        rem = {k: i for i, k in enumerate(order)}
        self.nodes = [(N[k][0], rem.get(N[k][1]), rem.get(N[k][2]), N[k][3], N[k][4]) for k in order]
        self.tfirst = {}
        for k, nd in enumerate(self.nodes):
            if nd[3] in tg and nd[3] not in self.tfirst: self.tfirst[nd[3]] = k

    def size(self):
        return sum(1 for nd in self.nodes if nd[0] is not None)

    def owners(self):
        # for each node: set of target-first nodes whose ancestry includes it
        N = self.nodes; own = [set() for _ in N]
        for v, k in self.tfirst.items():
            stack = [k]; seen = set()
            while stack:
                x = stack.pop()
                if x in seen: continue
                seen.add(x); own[x].add(k)
                if N[x][0] is not None: stack += [N[x][1], N[x][2]]
        return own

    def emit(self):
        # linear scan register allocation; returns program or None
        N = self.nodes; R = self.p['regs']; lim = self.p['limit']
        last = {}
        for k, nd in enumerate(N):
            if nd[0] is not None:
                last[nd[1]] = k; last[nd[2]] = k
        reg_of = {}; free = []; occupied = {}
        ks = len(self.p['start'])
        for k in range(ks): reg_of[k] = k; occupied[k] = k
        free = list(range(R - 1, ks - 1, -1))
        prog = []
        for k, nd in enumerate(N):
            if nd[0] is None: continue
            a, b = nd[1], nd[2]
            ra, rb = reg_of[a], reg_of[b]
            # free regs whose value dies here (both sources read before write)
            for s in {a, b}:
                if last.get(s) == k and s in reg_of:
                    free.append(reg_of[s]); del occupied[reg_of[s]]
            # values never used later (start values with no use) are free too
            if not free:
                # evict a value with no future use
                cand = [r for r, x in occupied.items() if last.get(x, -1) < k]
                if not cand: return None
                r = cand[0]; del occupied[r]; free.append(r)
            d = free.pop()
            prog.append([nd[0], ra, rb, d])
            reg_of[k] = d; occupied[d] = k
            if last.get(k, -1) <= k:  # dead immediately (target only)
                del occupied[d]; free.append(d)
        return prog

def small_costs(avail_vals, cap):
    # cost-1 set: one op over available values (results <= cap)
    A = sorted(v for v in avail_vals if v <= cap)
    c1 = {}
    for i, a in enumerate(A):
        for b in A[i:]:
            for op, x, y in (('+', a, b), ('*', a, b), ('-', b, a), ('/', b, a)):
                v = apply(op, x, y)
                if v and v <= cap and v not in avail_vals and v not in c1: c1[v] = (op, x, y)
    return A, c1

def const_plan(x, avail, A, c1, maxc=2):
    """return list of (op, xval, yval, result) to make x, or None if cost > maxc"""
    if x in avail: return []
    if maxc < 1: return None
    if x in c1:
        op, a, b = c1[x]; return [(op, a, b, x)]
    if maxc < 2: return None
    for c in A:
        for op, y in (('+', x - c), ('-', x + c), ('*', x // c if c > 1 and x % c == 0 else 0), ('/', x * c)):
            # x = y op c  where y in c1
            if y and y > 0 and y in c1:
                o2, a, b = c1[y]
                if op == '-': return [(o2, a, b, y), ('-', y, c, x)]
                if op == '/': return [(o2, a, b, y), ('/', y, c, x)]
                return [(o2, a, b, y), (op, y, c, x)]
        if c > x and (c - x) in c1:
            o2, a, b = c1[c - x]; return [(o2, a, b, c - x), ('-', c, c - x, x)]
    return None

def options(T, P, lim):
    """candidate derivations of T from base P: list of (steps) where steps use symbolic consts.
    each step: (op, left, right) with 'P', 'X' (previous result) or int const."""
    out = []
    if P >= T:
        if P - T >= 1: out.append([('-', 'P', P - T)])
        for q in range(2, 65):
            if P % q == 0 and P // q != T:
                u = P // q
                if u > T: out.append([('/', 'P', q), ('-', 'X', u - T)])
                elif u < T: out.append([('/', 'P', q), ('+', 'X', T - u)])
            elif P % q == 0: out.append([('/', 'P', q)])
        return out
    m = T // P
    for mm in (m, m + 1):
        if mm < 1: continue
        r = T - mm * P
        if mm == 1:
            if r > 0: out.append([('+', 'P', r)])
            continue
        if mm * P > lim: continue
        if r == 0: out.append([('*', 'P', mm)])
        elif r > 0: out.append([('*', 'P', mm), ('+', 'X', r)])
        else: out.append([('*', 'P', mm), ('-', 'X', -r)])
        # (P + s) * mm
        if T % mm == 0:
            s = T // mm - P
            if s > 0: out.append([('+', 'P', s), ('*', 'X', mm)])
            elif s < 0: out.append([('-', 'P', -s), ('*', 'X', mm)])
    # (P*m +- r)/q for small q
    for q in (2, 3, 4, 5, 6, 7, 8):
        Tq = T * q
        if Tq > lim: break
        mq = Tq // P
        for mm in (mq, mq + 1):
            if mm < 2 or mm * P > lim: continue
            r = Tq - mm * P
            if r == 0: out.append([('*', 'P', mm), ('/', 'X', q)])
            elif abs(r) < (1 << 20):
                out.append([('*', 'P', mm), ('+' if r > 0 else '-', 'X', abs(r)), ('/', 'X', q)])
    return out

def private_sets(G):
    N = G.nodes
    tf = list(G.tfirst.values())
    def ancestors(k, block=None):
        seen = set(); stack = [k]
        while stack:
            x = stack.pop()
            if x in seen or x == block: continue
            seen.add(x)
            if N[x][0] is not None: stack += [N[x][1], N[x][2]]
        return seen
    res = {}
    for k in tf:
        other = set()
        for j in tf:
            if j != k: other |= ancestors(j, block=k)
        res[k] = {x for x in ancestors(k) if x not in other and N[x][0] is not None}
    return res

def improve(p, prog, cap=1 << 20, verbose=False, maxiter=200):
    G = Prog(p, prog)
    lim = p['limit']
    for it in range(maxiter):
        N = G.nodes
        privs = private_sets(G)
        best = None
        for T, k in sorted(G.tfirst.items(), key=lambda x: x[1]):
            if N[k][0] is None: continue
            priv = privs[k]; pc = len(priv)
            if pc <= 1: continue
            avail = {}
            for x in range(k):
                if x not in priv: avail.setdefault(N[x][3], x)
            A, c1 = small_costs(set(avail), cap)
            for P in [v for v in avail if v > 64]:
                for steps in options(T, P, lim):
                    miss = [r for op, l, r in steps if isinstance(r, int) and r not in avail]
                    need = pc - (best[0] if best else 0)   # cost must be < need
                    if len(steps) + len(set(miss)) >= need: continue
                    plan = []; ok = True; made = set(avail)
                    for op, l, r in steps:
                        if isinstance(r, int) and r not in made:
                            left = len({x for x in miss if x not in made and x != r})
                            room = need - 1 - len(steps) - len(plan) - left
                            cp = const_plan(r, made, A, c1, maxc=min(2, room))
                            if cp is None: ok = False; break
                            plan += cp; made |= {s[3] for s in cp}
                    if not ok: continue
                    cost = len(plan) + len(steps)
                    if cost < pc and (best is None or pc - cost > best[0]):
                        best = (pc - cost, T, k, P, steps, plan, priv)
        if not best: break
        gain, T, k, P, steps, plan, priv = best
        pos0 = N[k][4]; eps = 1e-4
        newn = list(N)
        val2node = {}
        for x in range(k):
            if x not in priv: val2node.setdefault(N[x][3], x)
        def add(op, av, bv, pos):
            a = val2node[av]; b = val2node[bv]
            v = apply(op, av, bv)
            assert v is not None and 0 < v <= lim, (op, av, bv)
            newn.append((op, a, b, v, pos)); val2node.setdefault(v, len(newn) - 1)
            return v
        prev = max([N[x][4] for x in range(len(N)) if N[x][4] < pos0] + [-2.0])
        eps = (pos0 - prev) / (len(plan) + len(steps) + 2)
        pos = prev
        for op, a, b, res in plan:
            pos += eps; add(op, a, b, pos)
        X = P
        for op, l, r in steps:
            pos += eps
            X = add(op, P if l == 'P' else X, r, pos)
        assert X == T
        nk = val2node[T]
        newn = [(op, (nk if a == k else a), (nk if b == k else b), v, ps) if op is not None else (op, a, b, v, ps)
                for (op, a, b, v, ps) in newn]
        newn[k] = ('ORPH', 0, 0, -1, 1e18)
        G.nodes = newn
        G.cleanup()
        if verbose: print('  gain', gain, 'T', T, 'from', P, steps, 'consts', plan)
    return G.emit()

