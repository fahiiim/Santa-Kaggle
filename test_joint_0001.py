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

# Load Minpal prog
with open('debug_minpal_0001.json', 'r') as f:
    prog_minpal = json.load(f)

print(f"SOTA length: {len(prog_sota)}")
print(f"Minpal length: {len(prog_minpal)}")

# Trace both programs to extract all unique recipes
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
for v, rset in routes1.items():
    all_routes[v].update(rset)
for v, rset in routes2.items():
    all_routes[v].update(rset)

print(f"Total values with recipes: {len(all_routes)}")
total_recipe_count = sum(len(r) for r in all_routes.values())
print(f"Total candidate recipes across both: {total_recipe_count}")

# Check how many values have >= 2 alternative recipes
alts = {v: r for v, r in all_routes.items() if len(r) >= 2}
print(f"Values with >= 2 candidate recipes: {len(alts)}")
