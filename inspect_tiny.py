import json
import pandas as pd

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

df = pd.read_csv('submissions/submission_SOTA_best.csv')
puzzles_df = pd.read_csv('data/puzzles.csv')

tiny_puzzles = []
for _, row in puzzles_df.iterrows():
    pid = row['id']
    seeds = json.loads(row['starting_values'])
    targets = sorted(json.loads(row['targets']))
    limit = int(row['value_limit'])
    if len(targets) <= 4 and max(targets) < max(seeds) * 1000:
        prog = json.loads(df[df['id'] == pid].iloc[0]['program'])
        tiny_puzzles.append((pid, len(prog), seeds, targets))

print(f"Total {len(tiny_puzzles)} tiny puzzles:")
for pid, steps, seeds, targets in tiny_puzzles:
    print(f"{pid}: {steps} steps | seeds={seeds} -> targets={targets}")
