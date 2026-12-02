# relink2.py: stage 2 of the hub rewrite. Any node (target or hidden hub) whose dominated
# private ancestry costs more than a derivation from an earlier *linked* big value
# (|v - m*P| < 2^20, or v = (m*P +- r)/q) is rebuilt from it. Private sets come from the
# dominator tree of the reversed value DAG (root -> first producer of each target).
import sys, json
from relink import *

def dominator_private(G):
    N = G.nodes; n = len(N)
    users = [[] for _ in range(n)]
    for u, nd in enumerate(N):
        if nd[0] is not None:
            users[nd[1]].append(u)
            if nd[2] != nd[1]: users[nd[2]].append(u)
    tf = set(G.tfirst.values())
    ROOT = n
    idom = [None] * n; depth = [0] * (n + 1)
    def lca(a, b):
        while a != b:
            if depth[a] < depth[b]: a, b = b, a
            a = idom[a] if a != ROOT else ROOT
        return a
    for x in range(n - 1, -1, -1):   # users have larger index (nodes sorted by position)
        preds = list(users[x]) + ([ROOT] if x in tf else [])
        preds = [p for p in preds if p == ROOT or idom[p] is not None]
        if not preds: continue
        d = preds[0]
        for p in preds[1:]: d = lca(d, p)
        idom[x] = d; depth[x] = depth[d] + 1 if d != ROOT else 1
    priv = {}
    for x in range(n):
        if N[x][0] is None or idom[x] is None: continue
        y = x
        while y != ROOT and y is not None:
            priv.setdefault(y, set()).add(x)
            y = idom[y]
    return priv

def linked_bases(v, avail_big, lim):
    out = []
    for P in avail_big:
        if P == v: continue
        if P < v:
            m = v // P
            for mm in (m, m + 1):
                if mm >= 1 and abs(v - mm * P) < (1 << 20) and mm * P <= lim: out.append(P); break
            else:
                for q in (2, 3, 4, 5, 6, 7, 8):
                    if v * q > lim: break
                    mq = (v * q) // P
                    if mq >= 2 and min(abs(v * q - mq * P), abs(v * q - (mq + 1) * P)) < (1 << 20): out.append(P); break
        else:
            if P - v < (1 << 20) or any(P % q == 0 and abs(P // q - v) < (1 << 20) for q in range(2, 65)): out.append(P)
    return out

def improve2(p, prog, cap=1 << 20, maxiter=300, verbose=False):
    G = Prog(p, prog); lim = p['limit']
    for it in range(maxiter):
        N = G.nodes
        priv = dominator_private(G)
        best = None
        A_all, c1_all = small_costs({nd[3] for nd in N}, cap)
        class C1G(dict):
            # global one-op table filtered to operands available at this node
            def __init__(self, avail): self.av = avail
            def __contains__(self, x):
                e = c1_all.get(x)
                return e is not None and e[1] in self.av and e[2] in self.av and x not in self.av
            def __getitem__(self, x): return c1_all[x]
        for k in range(len(N)):
            if N[k][0] is None or k not in priv: continue
            pv = priv[k]; pc = len(pv)
            if pc <= 1: continue
            v = N[k][3]
            if v <= 64: continue
            avail = {}
            for x in range(k):
                if x not in pv: avail.setdefault(N[x][3], x)
            bigs = linked_bases(v, [a for a in avail if a > 64], lim)
            if not bigs: continue
            A, c1 = small_costs(set(avail), cap)
            for P in bigs:
                for steps in options(v, P, lim):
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
                        best = (pc - cost, v, k, P, steps, plan, pv)
        if not best: break
        gain, T, k, P, steps, plan, pv = best
        pos0 = N[k][4]
        newn = list(N); val2node = {}
        for x in range(k):
            if x not in pv: val2node.setdefault(N[x][3], x)
        def add(op, av, bv, pos):
            a = val2node[av]; b = val2node[bv]
            vv = apply(op, av, bv)
            assert vv is not None and 0 < vv <= lim
            newn.append((op, a, b, vv, pos)); val2node.setdefault(vv, len(newn) - 1)
            return vv
        prev = max([N[x][4] for x in range(len(N)) if N[x][4] < pos0] + [-2.0])
        eps = (pos0 - prev) / (len(plan) + len(steps) + 2)
        pos = prev
        for op, a, b, res in plan:
            pos += eps; add(op, a, b, pos)
        X = P
        for op, l, r in steps:
            pos += eps; X = add(op, P if l == 'P' else X, r, pos)
        assert X == T
        nk = val2node[T]
        newn = [(op, (nk if a == k else a), (nk if b == k else b), vv, ps) if op is not None else (op, a, b, vv, ps)
                for (op, a, b, vv, ps) in newn]
        newn[k] = ('ORPH', 0, 0, -1, 1e18)
        G.nodes = newn; G.cleanup()
        if verbose: print('  gain', gain, 'v', T, 'from', P, steps, 'consts', plan)
    return G.emit()

