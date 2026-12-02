import pandas as pd
import json
import subprocess
import random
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

sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
prog_sota = json.loads(sota_df[sota_df['id'] == 'scored_0001'].iloc[0]['program'])
curr_len = len(prog_sota)

exe = 'research/atakan/extracted_source/elf_congruence_minpal.exe'

print(f"Testing 15 random target order permutations on scored_0001 (SOTA = {curr_len}):")
random.seed(42)

for trial in range(15):
    shuffled_goals = list(goals)
    if trial > 0:
        random.shuffle(shuffled_goals)
    inp = f"scored_0001 {limit} {len(seeds)} {len(goals)}\n" + ' '.join(map(str, seeds)) + '\n' + ' '.join(map(str, shuffled_goals)) + '\n'
    
    # Run with w=12, alpha=0.24, order=0 (which preserves the shuffled order)
    cmd = [exe, '12', '0.24', '48', '54', '20', '0', '1']
    res = subprocess.run(cmd, input=inp, text=True, capture_output=True)
    lines = [l for l in res.stdout.strip().split('\n') if l.startswith('scored_0001')]
    if lines:
        prog = json.loads(lines[0][len('scored_0001'):].strip())
        print(f"  Trial {trial:2d}: {len(prog)} steps ({len(prog) - curr_len:+d})")
