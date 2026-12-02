import json
import math
import pandas as pd
from collections import defaultdict

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles_df = pd.read_csv('data/puzzles.csv')
p = puzzles_df[puzzles_df['id'] == 'scored_0001'].iloc[0]
seeds = json.loads(p['starting_values'])
goals = json.loads(p['targets'])

print(f"Seeds: {seeds}")
print(f"Number of targets: {len(goals)}")

# Prime factorization using simple trial division for small factors + Pollard Rho
def get_factors(n):
    factors = set()
    d = 2
    temp = n
    while d * d <= temp and d < 100000:
        if temp % d == 0:
            factors.add(d)
            while temp % d == 0:
                temp //= d
        d += 1
    if temp > 1:
        factors.add(temp)
    return factors

shifts = [0, 1, -1] + seeds + [-s for s in seeds]

# For each target and shift, find divisors
target_factors = defaultdict(list)

for t_idx, t in enumerate(goals):
    for s in shifts:
        shifted = t + s
        if shifted > 0:
            # Check GCD with all other targets shifted
            for other_idx in range(t_idx + 1, len(goals)):
                other_t = goals[other_idx]
                for other_s in shifts:
                    other_shifted = other_t + other_s
                    if other_shifted > 0:
                        g = math.gcd(shifted, other_shifted)
                        if g > 1000:
                            target_factors[g].append((t_idx, s, other_idx, other_s))

print(f"\nFound {len(target_factors)} pairwise GCDs > 1000!")
top_gcds = sorted(target_factors.items(), key=lambda x: -len(x[1]))[:15]
for g, pairs in top_gcds:
    covered_targets = set()
    for t1, _, t2, _ in pairs:
        covered_targets.add(t1)
        covered_targets.add(t2)
    print(f"GCD = {g:15d} | Covers {len(covered_targets):2d} targets | Number of pairs = {len(pairs)}")
