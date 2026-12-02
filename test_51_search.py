import subprocess
import json
import time
import pandas as pd

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles_df = pd.read_csv('data/puzzles.csv')
p_row = puzzles_df[puzzles_df['id'] == 'scored_0051'].iloc[0]
seeds = json.loads(p_row['starting_values'])
goals = json.loads(p_row['targets'])
limit = int(p_row['value_limit'])

inp = f"scored_0051 {limit} {len(seeds)} {len(goals)}\n"
inp += ' '.join(map(str, seeds)) + '\n'
inp += ' '.join(map(str, goals)) + '\n'

solver_exe = 'research/datasets/arsen/source_bundle/solver_v2_static.exe'

# Try a few configurations
configs = [
    (4, 72, 0.18, 0, 0, 16),
    (6, 96, 0.18, 0, 100, 32),
    (8, 96, 0.18, 0, 100, 32),
    (8, 128, 0.22, 0, 100, 32),
]

for w, l, a, s, o, t in configs:
    t0 = time.time()
    cmd = [solver_exe, str(w), str(l), str(a), str(s), str(o), str(t), '0']
    p = subprocess.run(cmd, input=inp, text=True, capture_output=True)
    dt = time.time() - t0
    for line in p.stdout.strip().split('\n'):
        if line.startswith('scored_0051'):
            prog = json.loads(line[11:].strip())
            print(f"w={w:2d} l={l:3d} a={a:.2f} s={s} o={o:3d} t={t:2d}: {len(prog)} steps in {dt:.2f}s")
