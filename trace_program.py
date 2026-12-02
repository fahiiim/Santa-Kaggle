import json
import pandas as pd

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles_df = pd.read_csv('data/puzzles.csv')
p_row = puzzles_df[puzzles_df['id'] == 'scored_0005'].iloc[0]
seeds = json.loads(p_row['starting_values'])
targets = set(json.loads(p_row['targets']))
limit = int(p_row['value_limit'])

sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
prog = json.loads(sota_df[sota_df['id'] == 'scored_0005'].iloc[0]['program'])

bank = list(seeds) + [None] * (48 - len(seeds))
print(f"Seeds: {seeds}")
print(f"Targets ({len(targets)}): {sorted(targets)}")
print("\nTrace:")

hit_targets = set()
for idx, (op, a, b, d) in enumerate(prog):
    va = bank[a]
    vb = bank[b]
    if op == '+': res = va + vb
    elif op == '-': res = va - vb
    elif op == '*': res = va * vb
    elif op == '/': res = va // vb
    bank[d] = res
    is_target = " [TARGET HIT!]" if res in targets and res not in hit_targets else ""
    if res in targets: hit_targets.add(res)
    print(f"{idx:2d}: r{d} = r{a}({va}) {op} r{b}({vb}) = {res}{is_target}")

print(f"\nTotal steps: {len(prog)}, Targets hit: {len(hit_targets)}/{len(targets)}")
