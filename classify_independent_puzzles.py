import pandas as pd
import json

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

df_sota = pd.read_csv('submissions/submission_SOTA_best.csv')
puzzles_df = pd.read_csv('data/puzzles.csv')

sota_lens = {r['id']: len(json.loads(r['program'])) for _, r in df_sota.iterrows()}
puzzles_map = {r['id']: r for _, r in puzzles_df.iterrows()}

# Sort all puzzles by length descending
sorted_puzzles = sorted(sota_lens.items(), key=lambda x: -x[1])

print(f"Total puzzles: {len(sorted_puzzles)}")
print(f"Total current steps: {sum(sota_lens.values())}")
print("\nTop 15 longest puzzles currently:")
for pid, length in sorted_puzzles[:15]:
    p = puzzles_map[pid]
    starts = json.loads(p['starting_values'])
    targets = json.loads(p['targets'])
    print(f"  {pid}: {length:3d} steps | {len(starts)} starts | {len(targets)} targets")

# Count how many puzzles have length >= 150, >= 100
gte_150 = [p for p, l in sorted_puzzles if l >= 150]
gte_100 = [p for p, l in sorted_puzzles if l >= 100]
print(f"\nPuzzles >= 150 steps: {len(gte_150)} puzzles ({sum(sota_lens[p] for p in gte_150)} steps)")
print(f"Puzzles >= 100 steps: {len(gte_100)} puzzles ({sum(sota_lens[p] for p in gte_100)} steps)")
