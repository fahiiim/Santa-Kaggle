import json
import math
import pandas as pd
from collections import Counter

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles_df = pd.read_csv('data/puzzles.csv')
sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
sota_map = dict(zip(sota_df['id'], sota_df['program'].apply(lambda x: len(json.loads(x)))))

classified = []
for _, row in puzzles_df.iterrows():
    pid = row['id']
    seeds = json.loads(row['starting_values'])
    targets = sorted(json.loads(row['targets']))
    limit = int(row['value_limit'])
    steps = sota_map[pid]
    
    # Check tiny
    if len(targets) <= 4 and max(targets) < max(seeds) * 1000:
        fam = 'tiny'
    else:
        # Check pairwise differences and GCDs
        small_diffs = 0
        large_gcds = 0
        n_pairs = 0
        for i in range(len(targets)):
            for j in range(i + 1, min(len(targets), i + 6)):
                n_pairs += 1
                diff = targets[j] - targets[i]
                if diff < 1000000:
                    small_diffs += 1
                g = math.gcd(targets[i], targets[j])
                if g > 1000:
                    large_gcds += 1
                    
        ratio_diff = small_diffs / max(1, n_pairs)
        ratio_gcd = large_gcds / max(1, n_pairs)
        
        if ratio_diff > 0.2 and ratio_gcd > 0.1:
            fam = 'mixed'
        elif ratio_diff > 0.2:
            fam = 'shared'
        elif ratio_gcd > 0.15:
            fam = 'multiplicative'
        elif ratio_diff > 0.05 or ratio_gcd > 0.05:
            fam = 'mixed'
        else:
            fam = 'independent'
            
    classified.append({
        'id': pid,
        'family': fam,
        'targets': len(targets),
        'steps': steps
    })

cdf = pd.DataFrame(classified)
print("Scored puzzles classification breakdown:")
print(cdf['family'].value_counts())
print("\nAverage steps by family in our current best (141,085):")
print(cdf.groupby('family')['steps'].agg(['count', 'mean', 'min', 'max', 'sum']))
