import pandas as pd
import json
import subprocess
import time
from src.vm import ElfVM

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

df_sota = pd.read_csv('submissions/submission_SOTA_best.csv')
puzzles_df = pd.read_csv('data/puzzles.csv')

sota_map = {r['id']: json.loads(r['program']) for _, r in df_sota.iterrows()}
puzzles_map = {r['id']: r for _, r in puzzles_df.iterrows()}

# Select 20 hardest puzzles
sorted_pids = sorted(sota_map.keys(), key=lambda p: -len(sota_map[p]))[:20]

window_exe = 'research/atakan/extracted_source/elf_window.exe'

print(f"Testing rewrite_graph on top 20 hardest puzzles:")
total_saved = 0

for pid in sorted_pids:
    p = puzzles_map[pid]
    seeds = json.loads(p['starting_values'])
    goals = json.loads(p['targets'])
    limit = int(p['value_limit'])
    prog = sota_map[pid]
    curr_len = len(prog)
    
    inp = f"{pid} {limit} {len(seeds)} {len(goals)} {curr_len}\n"
    inp += ' '.join(map(str, seeds)) + '\n'
    inp += ' '.join(map(str, goals)) + '\n'
    for s in prog:
        inp += f"{s[0]} {s[1]} {s[2]} {s[3]}\n"
        
    # width = -4030: helpers = 4, passes = 10, trials = 30
    cmd = [window_exe, '-4030', '10']
    t0 = time.time()
    res = subprocess.run(cmd, input=inp, text=True, capture_output=True)
    dt = time.time() - t0
    
    tokens = res.stdout.strip().split()
    if len(tokens) >= 2:
        new_len = int(tokens[1])
        diff = curr_len - new_len
        if diff > 0:
            print(f"  *** GAIN on {pid}! {curr_len} -> {new_len} (-{diff} steps) in {dt:.2f}s ***")
            total_saved += diff
        else:
            print(f"  {pid}: {curr_len} -> {new_len} (+0) in {dt:.2f}s")
    else:
        print(f"  {pid}: failed in {dt:.2f}s | stderr: {res.stderr[:60]}")

print(f"\nTotal steps saved: {total_saved}")
