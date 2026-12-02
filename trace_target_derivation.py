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
prog = json.loads(sota_df[sota_df['id'] == 'scored_0001'].iloc[0]['program'])

regs = list(seeds) + [0] * (48 - len(seeds))
val_to_inst = {}

for i, (op, a, b, d) in enumerate(prog):
    va, vb = regs[a], regs[b]
    if op == '+': v = va + vb
    elif op == '-': v = va - vb
    elif op == '*': v = va * vb
    elif op == '/': v = va // vb
    regs[d] = v
    val_to_inst[v] = (i, op, va, vb)

def trace_val(val, depth=0):
    if depth > 5: return
    if val in val_to_inst:
        step, op, va, vb = val_to_inst[val]
        print("  " * depth + f"Step {step:2d}: {val} = {va} {op} {vb}")
        trace_val(va, depth + 1)
        trace_val(vb, depth + 1)
    elif val in seeds:
        print("  " * depth + f"Seed: {val}")
    else:
        print("  " * depth + f"Unknown: {val}")

print("Tracing 82450098841368:")
trace_val(82450098841368)
