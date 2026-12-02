import subprocess
import json
import pandas as pd
import sys

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles_df = pd.read_csv('data/puzzles.csv')
sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
sota_map = dict(zip(sota_df['id'], sota_df['program'].apply(lambda x: len(json.loads(x)))))

test_ids = [
    'scored_0005', 'scored_0010', 'scored_0025', 'scored_0050',
    'scored_0075', 'scored_0100', 'scored_0150', 'scored_0200',
    'scored_0250', 'scored_0300'
]

tony_exe = 'research/tony/tony_solver.exe'
tony_min_exe = 'research/tony/tony_solver_min_palette.exe'

for pid in test_ids:
    p_row = puzzles_df[puzzles_df['id'] == pid].iloc[0]
    limit = int(p_row['value_limit'])
    seeds = json.loads(p_row['starting_values'])
    goals = json.loads(p_row['targets'])
    
    input_text = f'{pid} {limit} {len(seeds)} {len(goals)}\n'
    input_text += ' '.join(map(str, seeds)) + '\n'
    input_text += ' '.join(map(str, goals)) + '\n'
    
    curr = sota_map[pid]
    
    # Run tony_solver
    p1 = subprocess.run([tony_exe, '3'], input=input_text, text=True, capture_output=True)
    l1 = -1
    for line in p1.stdout.strip().split('\n'):
        if line.startswith(pid):
            l1 = len(json.loads(line[len(pid):].strip()))
            
    # Run tony_solver_min_palette
    p2 = subprocess.run([tony_min_exe, '3'], input=input_text, text=True, capture_output=True)
    l2 = -1
    for line in p2.stdout.strip().split('\n'):
        if line.startswith(pid):
            l2 = len(json.loads(line[len(pid):].strip()))
            
    print(f"{pid:12s} | SOTA: {curr:3d} | Tony default: {l1:3d} | Tony min_palette: {l2:3d} | diff(min, SOTA): {l2 - curr:+3d}")
