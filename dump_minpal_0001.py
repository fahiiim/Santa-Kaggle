import json
import subprocess
import pandas as pd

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
res = subprocess.run([exe, '12', '0.24', '48', '54', '20', '2', '1'], input=inp, text=True, capture_output=True)
prog_minpal = json.loads(res.stdout.strip().split('\n')[0][len('scored_0001'):].strip())

with open('debug_minpal_0001.json', 'w') as f:
    json.dump(prog_minpal, f)

print(f"Saved Minpal prog of length {len(prog_minpal)}")
