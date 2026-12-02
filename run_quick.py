import subprocess
import json
import pandas as pd

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles_df = pd.read_csv('data/puzzles.csv')
p_row = puzzles_df[puzzles_df['id'] == 'scored_0005'].iloc[0]
seeds = json.loads(p_row['starting_values'])
goals = json.loads(p_row['targets'])
limit = int(p_row['value_limit'])

inp = f"scored_0005 {limit} {len(seeds)} {len(goals)}\n"
inp += ' '.join(map(str, seeds)) + '\n'
inp += ' '.join(map(str, goals)) + '\n'

for w in [4, 6]:
    for st in [0, 2, 3]:
        p = subprocess.run(
            ['research/datasets/arsen/source_bundle/solver_v2_static.exe', str(w), '96', '0.18', str(st), '0', '16', '0'],
            input=inp, text=True, capture_output=True
        )
        for l in p.stdout.strip().split('\n'):
            if l.startswith('scored_0005'):
                prog = json.loads(l[11:].strip())
                print(f"w={w} st={st}: {len(prog)} steps")
