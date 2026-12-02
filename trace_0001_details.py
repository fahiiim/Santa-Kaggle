import json
import pandas as pd
from src.vm import ElfVM

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles_df = pd.read_csv('data/puzzles.csv')
sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')

p = puzzles_df[puzzles_df['id'] == 'scored_0001'].iloc[0]
seeds = json.loads(p['starting_values'])
goals = set(json.loads(p['targets']))
limit = int(p['value_limit'])
prog = json.loads(sota_df[sota_df['id'] == 'scored_0001'].iloc[0]['program'])

print(f"Seeds: {seeds}")
print(f"Targets count: {len(goals)}, min target: {min(goals)}, max target: {max(goals)}")

regs = list(seeds) + [0] * (48 - len(seeds))
first_target_step = None
goals_hit = set()

for i, (op, a, b, d) in enumerate(prog):
    va = regs[a]
    vb = regs[b]
    if op == '+': v = va + vb
    elif op == '-': v = va - vb
    elif op == '*': v = va * vb
    elif op == '/': v = va // vb
    regs[d] = v
    if v in goals and v not in goals_hit:
        goals_hit.add(v)
        if first_target_step is None:
            first_target_step = i
            print(f"First target hit at step {i} (0-indexed, so step #{i+1}): {v}")

print(f"Total steps: {len(prog)}")
print(f"Total goals hit: {len(goals_hit)} / {len(goals)}")
print(f"Steps before first target: {first_target_step}")
