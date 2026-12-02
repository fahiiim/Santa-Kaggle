import json
import pandas as pd
import math

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles_df = pd.read_csv('data/puzzles.csv')
p_row = puzzles_df[puzzles_df['id'] == 'scored_0051'].iloc[0]
targets = sorted(json.loads(p_row['targets']))

print("Target differences and ratios:")
close_pairs = []
for i in range(len(targets)):
    for j in range(i + 1, len(targets)):
        diff = targets[j] - targets[i]
        gcd = math.gcd(targets[i], targets[j])
        if gcd > 1000:
            print(f"  GCD({i},{j}) = {gcd}")
        if diff < 10**12:
            close_pairs.append((i, j, diff))

print(f"Found {len(close_pairs)} close pairs (< 10^12):")
for i, j, diff in close_pairs[:10]:
    print(f"  T[{j}] - T[{i}] = {diff} ({diff.bit_length()} bits)")
