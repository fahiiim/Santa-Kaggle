import pandas as pd
import json
import subprocess

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles_df = pd.read_csv('data/puzzles.csv')
p = puzzles_df[puzzles_df['id'] == 'scored_0001'].iloc[0]
seeds = json.loads(p['starting_values'])
goals = json.loads(p['targets'])
limit = int(p['value_limit'])
inp = f"scored_0001 {limit} {len(seeds)} {len(goals)}\n" + ' '.join(map(str, seeds)) + '\n' + ' '.join(map(str, goals)) + '\n'

exe = 'research/atakan/extracted_source/elf_congruence_minpal.exe'
res = subprocess.run([exe, '6', '0.18', '48', '54', '20', '0', '1'], input=inp, text=True, capture_output=True)
prog_300 = json.loads(res.stdout.strip().split('\n')[0][len('scored_0001'):].strip())

sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
prog_230 = json.loads(sota_df[sota_df['id'] == 'scored_0001'].iloc[0]['program'])

print(f"Prog 300 length: {len(prog_300)}")
print(f"Prog 230 length: {len(prog_230)}")

# Check register reuse and recomputations in prog_300 vs prog_230
def analyze(prog, name):
    regs = list(seeds) + [0] * (48 - len(seeds))
    created = set(seeds)
    recomputations = 0
    unique_vals = set(seeds)
    for op, a, b, d in prog:
        va, vb = regs[a], regs[b]
        if op == '+': v = va + vb
        elif op == '-': v = va - vb
        elif op == '*': v = va * vb
        elif op == '/': v = va // vb
        if v in unique_vals:
            recomputations += 1
        unique_vals.add(v)
        regs[d] = v
    print(f"{name}: Total steps = {len(prog)}, Unique values = {len(unique_vals) - len(seeds)}, Recomputations = {recomputations}")

analyze(prog_230, "Prog 230 (SOTA)")
analyze(prog_300, "Prog 300 (Minpal)")
