import json
import math
import pandas as pd

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles_df = pd.read_csv('data/puzzles.csv')
p = puzzles_df[puzzles_df['id'] == 'scored_0001'].iloc[0]
seeds = json.loads(p['starting_values'])
goals = sorted(json.loads(p['targets']))

print(f"Puzzle: scored_0001 | Seeds: {seeds}")
print(f"Number of targets: {len(goals)}")

# Check pairwise ratios, differences, GCDs
print("\nFirst 10 targets:")
for i, g in enumerate(goals[:10]):
    print(f"  T{i:2d}: {g}")

print("\nPairwise differences between consecutive sorted targets:")
diffs = [goals[i+1] - goals[i] for i in range(len(goals)-1)]
for i, d in enumerate(diffs[:10]):
    print(f"  T{i+1} - T{i} = {d}")

print("\nGCDs of differences:")
gcd_diffs = diffs[0]
for d in diffs[1:]:
    gcd_diffs = math.gcd(gcd_diffs, d)
print(f"  GCD of all consecutive differences = {gcd_diffs}")

# Check factorization of consecutive differences
print("\nFactoring consecutive differences:")
for i, d in enumerate(diffs[:10]):
    print(f"  diff {i}: {d}")
