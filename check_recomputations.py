import json
import pandas as pd
from collections import Counter

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

df = pd.read_csv('submissions/submission_SOTA_best.csv')
puzzles_df = pd.read_csv('data/puzzles.csv')
pm = {r['id']: r for _, r in puzzles_df.iterrows()}

sample_ids = ['scored_0051', 'scored_0183', 'scored_0001', 'scored_0010', 'scored_0075']

for pid in sample_ids:
    p = pm[pid]
    seeds = json.loads(p['starting_values'])
    limit = int(p['value_limit'])
    prog = json.loads(df[df['id'] == pid].iloc[0]['program'])
    
    bank = list(seeds) + [None] * (48 - len(seeds))
    computed_values = []
    
    for op, a, b, d in prog:
        va, vb = bank[a], bank[b]
        if op == '+': res = va + vb
        elif op == '-': res = va - vb
        elif op == '*': res = va * vb
        elif op == '/': res = va // vb
        bank[d] = res
        computed_values.append(res)
        
    counts = Counter(computed_values)
    dups = {v: c for v, c in counts.items() if c > 1}
    n_dup_steps = sum(c - 1 for c in dups.values())
    
    print(f"Puzzle {pid}: {len(prog)} steps | {len(counts)} unique values | {n_dup_steps} recomputed steps ({n_dup_steps/len(prog)*100:.1f}%)")
    top_dups = sorted(dups.items(), key=lambda x: -x[1])[:5]
    for val, c in top_dups:
        print(f"   value {val} computed {c} times")
