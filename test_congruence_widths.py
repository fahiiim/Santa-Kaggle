import pandas as pd
import json
import subprocess
import time
from src.vm import ElfVM

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles_df = pd.read_csv('data/puzzles.csv')
p = puzzles_df[puzzles_df['id'] == 'scored_0001'].iloc[0]
seeds = json.loads(p['starting_values'])
goals = json.loads(p['targets'])
limit = int(p['value_limit'])

inp = f"scored_0001 {limit} {len(seeds)} {len(goals)}\n" + ' '.join(map(str, seeds)) + '\n' + ' '.join(map(str, sorted(goals))) + '\n'
exe = 'research/atakan/extracted_source/elf_congruence_minpal.exe'

for w in [6, 12, 20, 32]:
    for alpha in [0.12, 0.18, 0.24]:
        cmd = [exe, str(w), str(alpha), '48', '54', '20', '2', '1']
        t0 = time.time()
        res = subprocess.run(cmd, input=inp, text=True, capture_output=True)
        dt = time.time() - t0
        lines = [l for l in res.stdout.strip().split('\n') if l.startswith('scored_0001')]
        if lines:
            prog = json.loads(lines[0][len('scored_0001'):].strip())
            print(f"w={w:2d} alpha={alpha:.2f}: len={len(prog)} in {dt:.2f}s")
