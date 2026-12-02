import json
import pandas as pd
from ortools.sat.python import cp_model
from collections import defaultdict
from time import perf_counter

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles_df = pd.read_csv('data/puzzles.csv')
p = puzzles_df[puzzles_df['id'] == 'scored_0001'].iloc[0]
seeds = tuple(json.loads(p['starting_values']))
goals = tuple(json.loads(p['targets']))
limit = int(p['value_limit'])

sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
prog_sota = json.loads(sota_df[sota_df['id'] == 'scored_0001'].iloc[0]['program'])

with open('debug_minpal_0001.json', 'r') as f:
    prog_minpal = json.load(f)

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

first1, routes1 = trace_recipes(seeds, prog_sota)
first2, routes2 = trace_recipes(seeds, prog_minpal)

all_routes = defaultdict(set)
for v, rset in routes1.items(): all_routes[v].update(rset)
for v, rset in routes2.items(): all_routes[v].update(rset)

# Add bridges / cross-combinations between existing values
# If a value in SOTA can be reached from a value in Minpal or vice versa
enrich_count = 0
all_known = sorted(all_routes.keys())
seeds_set = set(seeds)
# Check 1-step arithmetic between live values
for i in range(min(120, len(all_known))):
    for j in range(i, min(120, len(all_known))):
        a, b = all_known[i], all_known[j]
        for op in ['+', '-', '*']:
            if op == '+': v = a + b
            elif op == '-': v = b - a
            elif op == '*':
                if a <= limit // b: v = a * b
                else: continue
            if v in all_routes and v not in seeds_set:
                all_routes[v].add((op, a, b))
                enrich_count += 1

print(f"Added {enrich_count} cross-graph bridge recipes!")

# Build CP-SAT model
seeds_set = frozenset(seeds)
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
                # Need an external node that isn't defined
                model.add(pick == 0)
    model.add(sum(used) == live[v])

# Prevent 2-cycles
for (a, b), idx in list(parents.items()):
    if a < b and (b, a) in parents:
        model.add(sum(idx) + sum(parents[b, a]) <= 1)

# All targets must be live
for g in goals:
    if g not in seeds_set and g in live:
        model.add(live[g] == 1)

cap = len(prog_sota)
total = sum(live.values())
# model.add(total < cap)
model.minimize(total)

solver = cp_model.CpSolver()
solver.parameters.num_search_workers = 8
solver.parameters.max_time_in_seconds = 10.0
print(f"Solving CP-SAT (cap = {cap} steps)...")
t0 = perf_counter()
status = solver.solve(model)
dt = perf_counter() - t0

print(f"Status: {solver.status_name(status)} in {dt:.2f}s")
if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
    obj = int(solver.objective_value)
    print(f"*** NEW BEST DAG FOUND! Objective = {obj} nodes (SOTA is {cap}) ***")
