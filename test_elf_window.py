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

test_pids = ['scored_0001', 'scored_0010', 'scored_0050', 'scored_0051', 'scored_0100', 'scored_0200', 'scored_0744']
window_exe = 'research/atakan/extracted_source/elf_window.exe'

for pid in test_pids:
    p_row = puzzles_df[puzzles_df['id'] == pid].iloc[0]
    seeds = json.loads(p_row['starting_values'])
    goals = json.loads(p_row['targets'])
    limit = int(p_row['value_limit'])
    prog = prog_map[pid]
    curr_len = len(prog)
    
    inp = f"{pid} {limit} {len(seeds)} {len(goals)} {curr_len}\n"
    inp += ' '.join(map(str, seeds)) + '\n'
    inp += ' '.join(map(str, goals)) + '\n'
    for s in prog:
        inp += f"{s[0]} {s[1]} {s[2]} {s[3]}\n"
        
    print(f"\n=== {pid} (Current: {curr_len}) ===")
    # Test elide_helpers (width=0, passes=8)
    p0 = subprocess.run([window_exe, '0', '8'], input=inp, text=True, capture_output=True)
    if p0.stdout.strip():
        tokens = p0.stdout.strip().split()
        if len(tokens) >= 2:
            l0 = int(tokens[1])
            print(f"  elide_helpers: {curr_len} -> {l0} ({l0 - curr_len:+d})")
            
    # Test sweep (width=2, passes=4)
    p1 = subprocess.run([window_exe, '2', '4'], input=inp, text=True, capture_output=True)
    if p1.stdout.strip():
        tokens = p1.stdout.strip().split()
        if len(tokens) >= 2:
            l1 = int(tokens[1])
            print(f"  sweep(w=2):    {curr_len} -> {l1} ({l1 - curr_len:+d})")
            
    # Test sweep (width=102, allow_three=True)
    p2 = subprocess.run([window_exe, '102', '4'], input=inp, text=True, capture_output=True)
    if p2.stdout.strip():
        tokens = p2.stdout.strip().split()
        if len(tokens) >= 2:
            l2 = int(tokens[1])
            print(f"  sweep(w=102):  {curr_len} -> {l2} ({l2 - curr_len:+d})")
            
    # Test reschedule (width=-2)
    p3 = subprocess.run([window_exe, '-2', '8'], input=inp, text=True, capture_output=True)
    if p3.stdout.strip():
        tokens = p3.stdout.strip().split()
        if len(tokens) >= 2:
            l3 = int(tokens[1])
            print(f"  reschedule:    {curr_len} -> {l3} ({l3 - curr_len:+d})")
