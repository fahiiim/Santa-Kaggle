import pandas as pd
import json
import subprocess
import time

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

syn_exe = 'research/atakan/extracted_source/elf_shared_synthesis.exe'

for mode in [0, 3, 6, 9, 12, 15]:
    cmd = [syn_exe, '16', '6', '80', '3', str(mode)]
    t0 = time.time()
    res = subprocess.run(cmd, input=inp, text=True, capture_output=True)
    dt = time.time() - t0
    lines = [l for l in res.stdout.strip().split('\n') if l.startswith('scored_0001')]
    if lines:
        prog = json.loads(lines[0][len('scored_0001'):].strip())
        print(f"mode={mode:2d}: len={len(prog)} in {dt:.2f}s | stderr: {res.stderr.strip()[:100]}")
    else:
        print(f"mode={mode:2d}: failed in {dt:.2f}s | stderr: {res.stderr.strip()[:100]}")
