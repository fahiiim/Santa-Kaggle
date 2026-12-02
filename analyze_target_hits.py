import json
import pandas as pd

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles_df = pd.read_csv('data/puzzles.csv')
sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')

p = puzzles_df[puzzles_df['id'] == 'scored_0001'].iloc[0]
seeds = json.loads(p['starting_values'])
goals = set(json.loads(p['targets']))
prog = json.loads(sota_df[sota_df['id'] == 'scored_0001'].iloc[0]['program'])

regs = list(seeds) + [0] * (48 - len(seeds))
target_steps = []

for i, (op, a, b, d) in enumerate(prog):
    va = regs[a]
    vb = regs[b]
    if op == '+': v = va + vb
    elif op == '-': v = va - vb
    elif op == '*': v = va * vb
    elif op == '/': v = va // vb
    regs[d] = v
    if v in goals:
        target_steps.append((i, v, op, va, vb))

print(f"Total targets hit: {len(target_steps)}")
print(f"Target steps (first 10):")
for s_idx, v, op, va, vb in target_steps[:10]:
    print(f"  Step {s_idx:3d}: target {v} = {va} {op} {vb}")
