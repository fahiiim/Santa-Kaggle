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

window_exe = 'research/atakan/extracted_source/elf_window.exe'

for width, passes in [(-6050, 8), (-4050, 8), (-2050, 8), (0, 8), (2, 4), (102, 4)]:
    cmd = [window_exe, str(width), str(passes)]
    res = subprocess.run(cmd, input=inp, text=True, capture_output=True)
    if res.stdout.strip():
        tokens = res.stdout.strip().split()
        if len(tokens) >= 2:
            new_len = int(tokens[1])
            print(f"width={width:6d} passes={passes}: {len(prog)} -> {new_len} ({new_len - len(prog):+d})")
    else:
        print(f"width={width:6d} passes={passes}: empty stdout. stderr: {res.stderr[:100]}")
