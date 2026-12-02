import json
import pandas as pd

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

df = pd.read_csv('submissions/submission_SOTA_best.csv')
puzzles_df = pd.read_csv('data/puzzles.csv')
pm = {r['id']: r for _, r in puzzles_df.iterrows()}

sample_indices = [0, 4, 9, 49, 99, 199, 299]
for idx in sample_indices:
    row = df.iloc[idx]
    pid = row['id']
    prog = json.loads(row['program'])
    p = pm[pid]
    seeds = json.loads(p['starting_values'])
    targets = json.loads(p['targets'])
    print(f"==================================================")
    print(f"Puzzle: {pid} | Steps: {len(prog)} | Seeds: {seeds} | Targets: {len(targets)}")
    print(f"First 15 steps:")
    for s_idx, s in enumerate(prog[:15]):
        print(f"  {s_idx:2d}: {s[0]} r{s[1]} r{s[2]} -> r{s[3]}")
