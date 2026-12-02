import json
import pandas as pd

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles_df = pd.read_csv('data/puzzles.csv')
p_row = puzzles_df[puzzles_df['id'] == 'scored_0051'].iloc[0]
seeds = json.loads(p_row['starting_values'])
targets = set(json.loads(p_row['targets']))
limit = int(p_row['value_limit'])

sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
prog = json.loads(sota_df[sota_df['id'] == 'scored_0051'].iloc[0]['program'])

bank = list(seeds) + [None] * (48 - len(seeds))
print(f"Puzzle scored_0051: {len(prog)} steps | Seeds: {seeds} | Targets: {len(targets)}")

first_target_step = -1
for idx, (op, a, b, d) in enumerate(prog):
    va = bank[a]
    vb = bank[b]
    if op == '+': res = va + vb
    elif op == '-': res = va - vb
    elif op == '*': res = va * vb
    elif op == '/': res = va // vb
    bank[d] = res
    if res in targets and first_target_step == -1:
        first_target_step = idx
        print(f"First target hit at step {idx}: r{d} = {res}")

print(f"Instructions before first target: {first_target_step}")
print("First 25 instructions:")
bank = list(seeds) + [None] * (48 - len(seeds))
for idx in range(min(25, len(prog))):
    op, a, b, d = prog[idx]
    va = bank[a]
    vb = bank[b]
    if op == '+': res = va + vb
    elif op == '-': res = va - vb
    elif op == '*': res = va * vb
    elif op == '/': res = va // vb
    bank[d] = res
    print(f"  {idx:2d}: r{d} = r{a}({va}) {op} r{b}({vb}) = {res}")
