import json
import subprocess
import time
import pandas as pd
from src.vm import ElfVM
from src.parser import load_puzzles

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles = load_puzzles('data/puzzles.csv')
sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
sota_best = dict(zip(sota_df['id'], sota_df['program'].apply(lambda x: json.loads(x))))

donor_paths = [
    'research/datasets/hanif/submission.csv',
    'research/outputs/lightning/submission.csv',
    'research/outputs/roman/submission.csv',
    'research/outputs/avazaku/submission.csv',
    'research/datasets/konbu/submission.csv',
    'research/datasets/lucifer/xray_anchor_v2.csv',
    'research/datasets/thisray/submission.csv',
]

donors = {}
for dp in donor_paths:
    try:
        df = pd.read_csv(dp)
        donors[dp] = dict(zip(df['id'], df['program'].apply(lambda x: json.loads(x))))
    except Exception:
        pass

print(f"Loaded {len(donors)} donor sources.")

# Find puzzles where donor programs are within +3 steps of SOTA_best
cross_candidates = []
for pid in sorted(sota_best.keys()):
    curr_len = len(sota_best[pid])
    alts = []
    for dname, dtable in donors.items():
        if pid in dtable:
            prog = dtable[pid]
            dlen = len(prog)
            if 0 < dlen - curr_len <= 3 and prog != sota_best[pid]:
                alts.append((dname, prog))
    if alts:
        cross_candidates.append((pid, curr_len, alts))

print(f"Found {len(cross_candidates)} puzzles with near-best alternative traces!")

# Test on first 10 candidate puzzles
scaffold_exe = 'research/atakan/extracted_source/elf_scaffold_exchange.exe'
elf_pair_exe = 'research/datasets/asterios/elf_tools/elf_pair.exe'

total_gains = 0
for pid, curr_len, alts in cross_candidates[:10]:
    p = puzzles[pid]
    seeds = p.starting_values
    goals = p.targets
    limit = p.value_limit
    
    print(f"\n[{pid}] Current SOTA: {curr_len} steps, {len(alts)} alternative traces")
    
    # Try scaffold exchange on alternatives
    for dname, prog in alts[:3]:
        alen = len(prog)
        inp = f"{pid} {limit} {len(seeds)} {len(goals)} {alen}\n"
        inp += ' '.join(map(str, seeds)) + '\n'
        inp += ' '.join(map(str, goals)) + '\n'
        for s in prog:
            inp += f"{s[0]} {s[1]} {s[2]} {s[3]}\n"
            
        # jobs=28 width=4 depth=4 leaves=88 passes=2 variant=1
        proc = subprocess.run([scaffold_exe, '28', '4', '4', '88', '2', '1'], input=inp, text=True, capture_output=True)
        lines = proc.stdout.strip().split('\n')
        if lines and len(lines[0].split()) > 1:
            new_len = int(lines[0].split()[1])
            diff = curr_len - new_len
            if diff > 0:
                print(f"  *** GAIN from {dname}! {curr_len} -> {new_len} (-{diff} steps) ***")
                total_gains += diff
            else:
                print(f"  alt from {dname} ({alen}): -> {new_len} (diff vs SOTA: {new_len - curr_len:+d})")

print(f"\nDone test. Total gains: {total_gains}")
