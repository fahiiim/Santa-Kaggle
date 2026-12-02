import subprocess
import json
import pandas as pd

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles_df = pd.read_csv('data/puzzles.csv')
sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
sota_map = dict(zip(sota_df['id'], sota_df['program'].apply(lambda x: len(json.loads(x)))))

test_ids = ['scored_0005']
solver_exe = 'research/datasets/arsen/source_bundle/solver_v2_static.exe'

for pid in test_ids:
    p_row = puzzles_df[puzzles_df['id'] == pid].iloc[0]
    limit = int(p_row['value_limit'])
    seeds = json.loads(p_row['starting_values'])
    goals = json.loads(p_row['targets'])
    
    input_text = f'{pid} {limit} {len(seeds)} {len(goals)}\n'
    input_text += ' '.join(map(str, seeds)) + '\n'
    input_text += ' '.join(map(str, goals)) + '\n'
    
    curr = sota_map[pid]
    print(f"\n==================== {pid} (Current SOTA: {curr}) ====================")
    
    # Try different widths and leafmax
    for width in [6, 10, 16]:
        for leafmax in [96, 128]:
            for style in [0, 2, 3]:
                for ord_mode in [0, 100]:
                    cmd = [solver_exe, str(width), str(leafmax), '0.18', str(style), str(ord_mode), '32', '0']
                    proc = subprocess.run(cmd, input=input_text, text=True, capture_output=True)
                    for line in proc.stdout.strip().split('\n'):
                        if line.startswith(pid):
                            prog = json.loads(line[len(pid):].strip())
                            diff = len(prog) - curr
                            if diff <= 0:
                                flag = " *** BEAT SOTA! ***" if diff < 0 else " = SOTA"
                                print(f"  w={width} l={leafmax} st={style} ord={ord_mode}: {len(prog)} ({diff:+d}){flag}")
                            elif diff <= 3:
                                print(f"  w={width} l={leafmax} st={style} ord={ord_mode}: {len(prog)} ({diff:+d})")
