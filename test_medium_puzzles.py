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

# Select puzzles in the 100-150 step bracket
med_pids = [pid for pid in sota_map if 100 <= sota_map[pid] <= 150]
print(f"Total puzzles in 100-150 bracket: {len(med_pids)}")

elf_suffix_exe = 'research/datasets/asterios/elf_tools/elf_suffix_ext.exe'
elf_pair_exe = 'research/datasets/asterios/elf_tools/elf_pair.exe'

gains = 0
tested = 0
for pid in med_pids[:15]:
    p_row = puzzles_df[puzzles_df['id'] == pid].iloc[0]
    seeds = json.loads(p_row['starting_values'])
    goals = json.loads(p_row['targets'])
    limit = int(p_row['value_limit'])
    prog = prog_map[pid]
    curr_len = len(prog)
    
    inp = f"{len(seeds)} {len(goals)} {limit} {curr_len}\n"
    inp += ' '.join(map(str, seeds)) + '\n'
    inp += ' '.join(map(str, goals)) + '\n'
    for s in prog:
        inp += f"{s[0]} {s[1]} {s[2]} {s[3]}\n"
        
    p_suff = subprocess.run([elf_suffix_exe, '4', '8', '2'], input=inp, text=True, capture_output=True)
    l_suff = int(p_suff.stdout.strip().split()[0]) if p_suff.stdout.strip() else curr_len
    
    diff = curr_len - l_suff
    if diff > 0:
        gains += diff
        print(f"[{pid}] GAIN: {curr_len} -> {l_suff} (-{diff} steps)")
    else:
        print(f"[{pid}] {curr_len} steps (tied)")
    tested += 1

print(f"Tested {tested} puzzles. Total gain: {gains}")
