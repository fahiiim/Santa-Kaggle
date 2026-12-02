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

# Filter puzzles where SOTA is <= 50 steps
small_puzzles = [(pid, sota_map[pid]) for pid in sota_map if sota_map[pid] <= 50]
small_puzzles.sort(key=lambda x: x[1])

print(f"Total small puzzles (<= 50 steps): {len(small_puzzles)}")
solver_exe = 'research/datasets/arsen/source_bundle/solver_v2_static.exe'

gains = 0
tested = 0
for pid, curr_len in small_puzzles[:25]:
    p_row = puzzles_df[puzzles_df['id'] == pid].iloc[0]
    seeds = json.loads(p_row['starting_values'])
    goals = json.loads(p_row['targets'])
    limit = int(p_row['value_limit'])
    
    inp = f"{pid} {limit} {len(seeds)} {len(goals)}\n"
    inp += ' '.join(map(str, seeds)) + '\n'
    inp += ' '.join(map(str, goals)) + '\n'
    
    best_len = curr_len
    best_style = None
    
    for st in [2, 3]:
        for ord_m in [0, 100]:
            cmd = [solver_exe, '6', '72', '0.18', str(st), str(ord_m), '16', '0']
            try:
                proc = subprocess.run(cmd, input=inp, text=True, capture_output=True, timeout=10)
                for line in proc.stdout.strip().split('\n'):
                    if line.startswith(pid):
                        prog = json.loads(line[len(pid):].strip())
                        if len(prog) < best_len:
                            best_len = len(prog)
                            best_style = (st, ord_m)
            except Exception:
                pass
                
    diff = curr_len - best_len
    if diff > 0:
        gains += diff
        print(f"[{pid}] GAIN: {curr_len} -> {best_len} (-{diff} steps) with style={best_style}")
    else:
        print(f"[{pid}] {curr_len} -> {best_len} (tied/longer)")
    tested += 1

print(f"Done testing {tested} puzzles. Total gain: {gains}")
