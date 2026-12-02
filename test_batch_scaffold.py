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

sorted_pids = sorted(sota_map.keys(), key=lambda p: -len(sota_map[p]))[:10]
scaffold_exe = 'research/atakan/extracted_source/elf_scaffold_exchange.exe'

print(f"Testing elf_scaffold_exchange on top 10 hardest puzzles:")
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
        
    # jobs=40 width=4 depth=4 leaves=88 passes=3 variant=2
    cmd = [scaffold_exe, '40', '4', '4', '88', '3', '2']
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
        print(f"  {pid}: failed in {dt:.2f}s | stderr: {res.stderr[:100]}")

print(f"\nTotal steps saved: {total_saved}")
