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

print("Step-by-step breakdown of first 25 instructions:")
for i, (op, a, b, d) in enumerate(prog[:25]):
    va = regs[a]
    vb = regs[b]
    if op == '+': v = va + vb
    elif op == '-': v = va - vb
    elif op == '*': v = va * vb
    elif op == '/': v = va // vb
    regs[d] = v
    is_target = " [TARGET!]" if v in goals else ""
    print(f"Step {i:2d}: {op} r{a}({va}) r{b}({vb}) -> r{d} = {v}{is_target}")
