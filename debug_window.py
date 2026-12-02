import json
import subprocess
import pandas as pd

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

df = pd.read_csv('submissions/submission_SOTA_best.csv')
p = pd.read_csv('data/puzzles.csv').iloc[0]
seeds = json.loads(p['starting_values'])
goals = json.loads(p['targets'])
limit = int(p['value_limit'])
prog = json.loads(df.iloc[0]['program'])
inp = f"{p['id']} {limit} {len(seeds)} {len(goals)} {len(prog)}\n"
inp += ' '.join(map(str, seeds)) + '\n'
inp += ' '.join(map(str, goals)) + '\n'
for s in prog:
    inp += f"{s[0]} {s[1]} {s[2]} {s[3]}\n"

cmd = ['research/atakan/extracted_source/elf_window.exe', '0', '8']
res = subprocess.run(cmd, input=inp, text=True, capture_output=True)
print('Retcode:', res.returncode)
print('Stdout len:', len(res.stdout), 'first 100 chars:', repr(res.stdout[:100]))
print('Stderr:', repr(res.stderr[:200]))
