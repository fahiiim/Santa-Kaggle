import subprocess
import json
import time
import pandas as pd

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles_df = pd.read_csv('data/puzzles.csv')
sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
sota_map = dict(zip(sota_df['id'], sota_df['program'].apply(lambda x: len(json.loads(x)))))

test_ids = ['scored_0001', 'scored_0010', 'scored_0100', 'scored_0200']
tony_exe = 'solvers/tony_solver_opt.exe'

for pid in test_ids:
    p_row = puzzles_df[puzzles_df['id'] == pid].iloc[0]
    seeds = json.loads(p_row['starting_values'])
    goals = json.loads(p_row['targets'])
    limit = int(p_row['value_limit'])
    
    inp = f"{pid} {limit} {len(seeds)} {len(goals)}\n"
    inp += ' '.join(map(str, seeds)) + '\n'
    inp += ' '.join(map(str, goals)) + '\n'
    
    curr = sota_map[pid]
    print(f"=== {pid} (Current SOTA: {curr}) ===")
    for w in [3, 5, 8]:
        t0 = time.time()
        p = subprocess.run([tony_exe, str(w)], input=inp, text=True, capture_output=True)
        dt = time.time() - t0
        for l in p.stdout.strip().split('\n'):
            if l.startswith(pid):
                prog = json.loads(l[len(pid):].strip())
                diff = len(prog) - curr
                print(f"  w={w:2d}: {len(prog)} steps ({diff:+d}) in {dt:.2f}s")
