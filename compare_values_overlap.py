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

inp = f"scored_0001 {limit} {len(seeds)} {len(goals)}\n" + ' '.join(map(str, seeds)) + '\n' + ' '.join(map(str, sorted(goals))) + '\n'
exe = 'research/atakan/extracted_source/elf_congruence_minpal.exe'
res = subprocess.run([exe, '12', '0.24', '48', '54', '20', '2', '1'], input=inp, text=True, capture_output=True)
prog_minpal = json.loads(res.stdout.strip().split('\n')[0][len('scored_0001'):].strip())

sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
prog_sota = json.loads(sota_df[sota_df['id'] == 'scored_0001'].iloc[0]['program'])

def get_values(prog):
    regs = list(seeds) + [0] * (48 - len(seeds))
    vals = set(seeds)
    for op, a, b, d in prog:
        va, vb = regs[a], regs[b]
        if op == '+': v = va + vb
        elif op == '-': v = va - vb
        elif op == '*': v = va * vb
        elif op == '/': v = va // vb
        regs[d] = v
        vals.add(v)
    return vals

v_sota = get_values(prog_sota)
v_minpal = get_values(prog_minpal)

common = v_sota & v_minpal
only_sota = v_sota - v_minpal
only_minpal = v_minpal - v_sota

print(f"Prog SOTA unique values: {len(v_sota)}")
print(f"Prog Minpal unique values: {len(v_minpal)}")
print(f"Common values: {len(common)} (including {len(set(goals) & common)} targets)")
print(f"Values unique to SOTA: {len(only_sota)}")
print(f"Values unique to Minpal: {len(only_minpal)}")
