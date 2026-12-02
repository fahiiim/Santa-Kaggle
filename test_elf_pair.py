import subprocess
import json
import pandas as pd

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles_df = pd.read_csv('data/puzzles.csv')
sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')

pid = 'scored_0744'
p_row = puzzles_df[puzzles_df['id'] == pid].iloc[0]
s_row = sota_df[sota_df['id'] == pid].iloc[0]

seeds = json.loads(p_row['starting_values'])
goals = json.loads(p_row['targets'])
limit = int(p_row['value_limit'])
prog = json.loads(s_row['program'])

input_text = f"{len(seeds)} {len(goals)} {limit} {len(prog)}\n"
input_text += ' '.join(map(str, seeds)) + '\n'
input_text += ' '.join(map(str, goals)) + '\n'
for s in prog:
    input_text += f"{s[0]} {s[1]} {s[2]} {s[3]}\n"

exe = 'research/datasets/asterios/elf_tools/elf_pair.exe'
# width=4, attempts=8, step=1, pairs=2, groups=20
cmd = [exe, '4', '8', '1', '2', '20']
proc = subprocess.run(cmd, input=input_text, text=True, capture_output=True)

print("Return code:", proc.returncode)
print("Initial length:", len(prog))
if proc.stdout.strip():
    tokens = proc.stdout.strip().split()
    print("Output length:", tokens[0])
