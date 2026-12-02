import json
import subprocess
import time
import pandas as pd
import math

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles_df = pd.read_csv('data/puzzles.csv')
sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
sota_map = dict(zip(sota_df['id'], sota_df['program'].apply(lambda x: len(json.loads(x)))))

# Find multiplicative puzzles (large pairwise GCDs)
mult_pids = []
for _, row in puzzles_df.iterrows():
    pid = row['id']
    targets = json.loads(row['targets'])
    large_gcds = 0
    for i in range(min(10, len(targets))):
        for j in range(i + 1, min(10, len(targets))):
            if math.gcd(targets[i], targets[j]) > 100000:
                large_gcds += 1
    if large_gcds >= 5:
        mult_pids.append((pid, sota_map[pid], large_gcds))

mult_pids.sort(key=lambda x: -x[2])
print(f"Found {len(mult_pids)} strong multiplicative puzzles. Top 5:")
for pid, curr_len, gcd_cnt in mult_pids[:5]:
    print(f"  {pid}: SOTA = {curr_len} steps, large GCD pairs = {gcd_cnt}")

syn_exe = 'research/atakan/extracted_source/elf_shared_synthesis.exe'

for pid, curr_len, _ in mult_pids[:3]:
    p_row = puzzles_df[puzzles_df['id'] == pid].iloc[0]
    seeds = json.loads(p_row['starting_values'])
    goals = json.loads(p_row['targets'])
    limit = int(p_row['value_limit'])
    
    inp = f"{pid} {limit} {len(seeds)} {len(goals)}\n"
    inp += ' '.join(map(str, seeds)) + '\n'
    inp += ' '.join(map(str, sorted(goals))) + '\n'
    
    print(f"\nTesting {pid} (Current SOTA: {curr_len})...")
    for hubs in [10, 16]:
        for width in [6, 10]:
            cmd = [syn_exe, str(hubs), str(width), '80', '3']
            t0 = time.time()
            proc = subprocess.run(cmd, input=inp, text=True, capture_output=True)
            dt = time.time() - t0
            lines = [l for l in proc.stdout.strip().split('\n') if l.startswith(pid)]
            if lines:
                prog = json.loads(lines[0][len(pid):].strip())
                diff = len(prog) - curr_len
                print(f"  hubs={hubs} w={width}: {len(prog)} steps ({diff:+d}) in {dt:.2f}s")
