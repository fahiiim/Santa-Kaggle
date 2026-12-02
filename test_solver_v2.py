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

test_ids = ['scored_0050', 'scored_0300']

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
    print(f"=== {pid} (Current SOTA: {curr}) ===")
    for style in [0, 2, 3]:
        for ord_mode in [0, 100]:
            # argv: width=6, leafmax=96, alpha=0.18, style, ordering, trials=16, trace=0
            cmd = [solver_exe, '6', '96', '0.18', str(style), str(ord_mode), '16', '0']
            proc = subprocess.run(cmd, input=input_text, text=True, capture_output=True)
            for line in proc.stdout.strip().split('\n'):
                if line.startswith(pid):
                    prog = json.loads(line[len(pid):].strip())
                    diff = len(prog) - curr
                    flag = " *** BEAT SOTA! ***" if diff < 0 else (" = SOTA" if diff == 0 else "")
                    print(f"  style={style} ord={ord_mode:3d}: {len(prog)} steps ({diff:+3d}){flag}")
