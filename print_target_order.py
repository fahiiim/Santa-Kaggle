import pandas as pd
import json

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
puzzles_df = pd.read_csv('data/puzzles.csv')

p = puzzles_df[puzzles_df['id'] == 'scored_0001'].iloc[0]
seeds = json.loads(p['starting_values'])
goals = set(json.loads(p['targets']))
prog = json.loads(sota_df[sota_df['id'] == 'scored_0001'].iloc[0]['program'])

regs = list(seeds) + [0] * (48 - len(seeds))
targets_in_order = []

for i, (op, a, b, d) in enumerate(prog):
    va, vb = regs[a], regs[b]
    if op == '+': v = va + vb
    elif op == '-': v = va - vb
    elif op == '*': v = va * vb
    elif op == '/': v = va // vb
    regs[d] = v
    if v in goals and v not in targets_in_order:
        targets_in_order.append((len(targets_in_order), i, v))

print(f"Prog 230 solved {len(targets_in_order)} targets in this order:")
for idx, step, v in targets_in_order:
    print(f"  #{idx:2d} (step {step:3d}): {v}")
