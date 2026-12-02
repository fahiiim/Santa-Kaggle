import json
import subprocess
import time
import pandas as pd

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles_df = pd.read_csv('data/puzzles.csv')
sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
sota_map = dict(zip(sota_df['id'], sota_df['program'].apply(lambda x: len(json.loads(x)))))
prog_map = dict(zip(sota_df['id'], sota_df['program'].apply(lambda x: json.loads(x))))

# Select top 10 hardest puzzles
hard_pids = sorted(sota_map.keys(), key=lambda k: sota_map[k], reverse=True)[:10]

print("Top 10 hardest puzzles to benchmark:")
for pid in hard_pids:
    print(f"  {pid}: {sota_map[pid]} steps")

elf_pair_exe = 'research/datasets/asterios/elf_tools/elf_pair.exe'
elf_suffix_exe = 'research/datasets/asterios/elf_tools/elf_suffix_ext.exe'
elf_scaffold_exe = 'research/atakan/extracted_source/elf_scaffold_exchange.exe'

for pid in hard_pids[:3]:
    p_row = puzzles_df[puzzles_df['id'] == pid].iloc[0]
    seeds = json.loads(p_row['starting_values'])
    goals = json.loads(p_row['targets'])
    limit = int(p_row['value_limit'])
    prog = prog_map[pid]
    curr_len = len(prog)
    
    print(f"\n==================== {pid} (Current: {curr_len} steps) ====================")
    
    # 1. Test elf_suffix_ext
    inp_suffix = f"{len(seeds)} {len(goals)} {limit} {curr_len}\n"
    inp_suffix += ' '.join(map(str, seeds)) + '\n'
    inp_suffix += ' '.join(map(str, goals)) + '\n'
    for s in prog:
        inp_suffix += f"{s[0]} {s[1]} {s[2]} {s[3]}\n"
        
    t0 = time.time()
    p_suff = subprocess.run([elf_suffix_exe, '3', '8', '2'], input=inp_suffix, text=True, capture_output=True)
    dt_suff = time.time() - t0
    l_suff = int(p_suff.stdout.strip().split()[0]) if p_suff.stdout.strip() else curr_len
    print(f"elf_suffix_ext: {curr_len} -> {l_suff} (diff: {l_suff - curr_len:+d}) in {dt_suff:.1f}s")
    
    # 2. Test elf_pair
    t0 = time.time()
    p_pair = subprocess.run([elf_pair_exe, '3', '6', '2', '2', '5'], input=inp_suffix, text=True, capture_output=True)
    dt_pair = time.time() - t0
    l_pair = int(p_pair.stdout.strip().split()[0]) if p_pair.stdout.strip() else curr_len
    print(f"elf_pair:       {curr_len} -> {l_pair} (diff: {l_pair - curr_len:+d}) in {dt_pair:.1f}s")
    
    # 3. Test elf_scaffold_exchange
    inp_scaff = f"{pid} {limit} {len(seeds)} {len(goals)} {curr_len}\n"
    inp_scaff += ' '.join(map(str, seeds)) + '\n'
    inp_scaff += ' '.join(map(str, goals)) + '\n'
    for s in prog:
        inp_scaff += f"{s[0]} {s[1]} {s[2]} {s[3]}\n"
        
    t0 = time.time()
    p_scaff = subprocess.run([elf_scaffold_exe, '18', '2', '4', '60', '1', '3'], input=inp_scaff, text=True, capture_output=True)
    dt_scaff = time.time() - t0
    lines = p_scaff.stdout.strip().split('\n')
    l_scaff = int(lines[0].split()[1]) if lines and len(lines[0].split()) > 1 else curr_len
    print(f"elf_scaffold:   {curr_len} -> {l_scaff} (diff: {l_scaff - curr_len:+d}) in {dt_scaff:.1f}s")
