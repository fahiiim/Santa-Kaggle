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
val_to_inst = {}
uses_of_val = {}

for i, (op, a, b, d) in enumerate(prog):
    va, vb = regs[a], regs[b]
    if op == '+': v = va + vb
    elif op == '-': v = va - vb
    elif op == '*': v = va * vb
    elif op == '/': v = va // vb
    regs[d] = v
    val_to_inst[v] = (i, op, va, vb)
    uses_of_val.setdefault(va, []).append((i, op, va, vb, v))
    uses_of_val.setdefault(vb, []).append((i, op, va, vb, v))

target_hubs = [1559, 5306, 3121, 3128128]
print("Tracing the key hubs in Prog 230:")
for h in target_hubs:
    if h in val_to_inst:
        step, op, va, vb = val_to_inst[h]
        print(f"\nHub {h}: created at Step {step:2d} via: {va} {op} {vb}")
        uses = uses_of_val.get(h, [])
        print(f"  Used in {len(uses)} operations:")
        for u_step, u_op, u_va, u_vb, u_v in uses[:5]:
            is_tgt = " [TARGET!]" if u_v in goals else ""
            print(f"    Step {u_step:2d}: {u_va} {u_op} {u_vb} -> {u_v}{is_tgt}")
