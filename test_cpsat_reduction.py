import json
import subprocess
import time
import pandas as pd
from collections import defaultdict
from ortools.sat.python import cp_model

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

def trace_recipes(seeds, prog):
    regs = list(seeds) + [0] * (48 - len(seeds))
    first = {}
    routes = defaultdict(set)
    for op, a, b, d in prog:
        va, vb = regs[a], regs[b]
        if op == '+': v = va + vb
        elif op == '-': v = va - vb
        elif op == '*': v = va * vb
        elif op == '/': v = va // vb
        regs[d] = v
        if v in seeds or v in (va, vb): continue
        if op in ('+', '*') and vb < va: va, vb = vb, va
        recipe = (op, va, vb)
        routes[v].add(recipe)
        first.setdefault(v, recipe)
    return first, routes

def test_puzzle(pid):
    puzzles_df = pd.read_csv('data/puzzles.csv')
    p = puzzles_df[puzzles_df['id'] == pid].iloc[0]
    seeds = tuple(json.loads(p['starting_values']))
    goals = tuple(json.loads(p['targets']))
    limit = int(p['value_limit'])
    
    # Baseline
    sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
    prog_sota = json.loads(sota_df[sota_df['id'] == pid].iloc[0]['program'])
    cap = len(prog_sota)
    
    # Trace 1: SOTA
    _, routes = trace_recipes(seeds, prog_sota)
    all_routes = defaultdict(set)
    for v, rset in routes.items(): all_routes[v].update(rset)
    
    # Trace 2: Minpal
    exe_minpal = 'research/atakan/extracted_source/elf_congruence_minpal.exe'
    inp = f"{pid} {limit} {len(seeds)} {len(goals)}\n" + ' '.join(map(str, seeds)) + '\n' + ' '.join(map(str, goals)) + '\n'
    res = subprocess.run([exe_minpal, '12', '0.24', '48', '54', '20', '2', '1'], input=inp, text=True, capture_output=True)
    for l in res.stdout.strip().split('\n'):
        if l.startswith(pid):
            prog = json.loads(l[len(pid):].strip())
            _, r = trace_recipes(seeds, prog)
            for v, rset in r.items(): all_routes[v].update(rset)
            
    # Trace 3: Divisor / Shared Synthesis
    exe_synth = 'research/atakan/extracted_source/elf_shared_synthesis_minpal.exe'
    res = subprocess.run([exe_synth, '15', '5', '54', '2', '0', '0.18'], input=inp, text=True, capture_output=True)
    for l in res.stdout.strip().split('\n'):
        if l.startswith(pid):
            prog = json.loads(l[len(pid):].strip())
            _, r = trace_recipes(seeds, prog)
            for v, rset in r.items(): all_routes[v].update(rset)
            
    # Add cross-bridges
    all_known = sorted(all_routes.keys())
    seeds_set = set(seeds)
    bridges = 0
    for i in range(min(100, len(all_known))):
        for j in range(i, min(100, len(all_known))):
            a, b = all_known[i], all_known[j]
            for op in ['+', '-', '*']:
                if op == '+': v = a + b
                elif op == '-': v = b - a
                elif op == '*':
                    if a <= limit // b: v = a * b
                    else: continue
                if v in all_routes and v not in seeds_set:
                    all_routes[v].add((op, a, b))
                    bridges += 1
                    
    # CP-SAT
    model = cp_model.CpModel()
    live = {v: model.new_bool_var(f'live_{v}') for v in all_routes}
    definitions = {}
    parents = defaultdict(list)
    
    for v, recipes in all_routes.items():
        used = []
        for recipe in recipes:
            op, a, b = recipe
            if a == v or b == v: continue
            pick = model.new_bool_var(f'rec_{v}')
            definitions[v, recipe] = pick
            used.append(pick)
            for x in {a, b} - seeds_set:
                if x in live:
                    model.add_implication(pick, live[x])
                    parents[v, x].append(pick)
                else:
                    model.add(pick == 0)
        model.add(sum(used) == live[v])
        
    for (a, b), idx in list(parents.items()):
        if a < b and (b, a) in parents:
            model.add(sum(idx) + sum(parents[b, a]) <= 1)
            
    for g in goals:
        if g not in seeds_set and g in live:
            model.add(live[g] == 1)
            
    total = sum(live.values())
    model.minimize(total)
    
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 4
    solver.parameters.max_time_in_seconds = 5.0
    status = solver.solve(model)
    
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        obj = int(solver.objective_value)
        diff = obj - cap
        print(f"[{pid}] SOTA = {cap} | CP-SAT = {obj} ({diff:+d}) | status={solver.status_name(status)} | bridges={bridges}")
        return diff
    else:
        print(f"[{pid}] CP-SAT failed: {solver.status_name(status)}")
        return 0

if __name__ == '__main__':
    for pid in ['scored_0001', 'scored_0005', 'scored_0010', 'scored_0020', 'scored_0050']:
        test_puzzle(pid)
