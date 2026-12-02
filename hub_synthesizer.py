import math
import json
import pandas as pd
from collections import defaultdict
from src.vm import ElfVM

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

def factor_number(n, limit=100000):
    """Find divisors of n using trial division."""
    divs = set()
    d = 1
    while d * d <= n and d <= limit:
        if n % d == 0:
            divs.add(d)
            if n // d <= limit:
                divs.add(n // d)
        d += 1
    return divs

def analyze_puzzle_hubs(pid, puzzles_df, sota_df):
    p = puzzles_df[puzzles_df['id'] == pid].iloc[0]
    seeds = json.loads(p['starting_values'])
    goals = json.loads(p['targets'])
    limit = int(p['value_limit'])
    
    sota_prog = json.loads(sota_df[sota_df['id'] == pid].iloc[0]['program'])
    sota_len = len(sota_prog)
    
    print(f"[{pid}] Targets: {len(goals)}, Seeds: {seeds}, Current SOTA: {sota_len} steps")
    
    # 1. Target-to-target direct relationships
    # Check if target_i can be reached from target_j + small offset
    seed_offsets = {0: 0}
    for s in seeds:
        seed_offsets[s] = 1
    # 1-step seed combinations
    for i in range(len(seeds)):
        for j in range(i, len(seeds)):
            a, b = seeds[i], seeds[j]
            seed_offsets[a + b] = 2
            if a > b: seed_offsets[a - b] = 2
            if a * b <= limit: seed_offsets[a * b] = 2
            if a % b == 0: seed_offsets[a // b] = 2
            
    # Also small integers 1..32
    for v in range(1, 33):
        seed_offsets[v] = 2
        
    t2t_edges = []
    sorted_goals = sorted(goals)
    for i in range(len(sorted_goals)):
        for j in range(i + 1, len(sorted_goals)):
            t_lo = sorted_goals[i]
            t_hi = sorted_goals[j]
            diff = t_hi - t_lo
            if diff in seed_offsets:
                cost = seed_offsets[diff]
                t2t_edges.append((t_lo, t_hi, '+', diff, cost))
            # Multiplication by small factor
            for f in range(2, 33):
                rem = t_hi - (t_lo * f)
                if rem in seed_offsets:
                    t2t_edges.append((t_lo, t_hi, f, rem, seed_offsets[rem] + 2))
                rem2 = (t_lo * f) - t_hi
                if rem2 in seed_offsets:
                    t2t_edges.append((t_lo, t_hi, -f, rem2, seed_offsets[rem2] + 2))
                    
    print(f"  Found {len(t2t_edges)} direct target-to-target 1/2-step edges!")
    if t2t_edges:
        print("  Sample edges:")
        for edge in t2t_edges[:5]:
            print(f"    {edge[0]} -> {edge[1]} via {edge[2]} (offset {edge[3]}, cost {edge[4]})")

puzzles_df = pd.read_csv('data/puzzles.csv')
sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')

for pid in ['scored_0001', 'scored_0010', 'scored_0051', 'scored_0100']:
    analyze_puzzle_hubs(pid, puzzles_df, sota_df)
