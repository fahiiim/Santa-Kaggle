import pandas as pd
import json
import subprocess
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

# Load the exact target order from Prog 230
sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
prog_230 = json.loads(sota_df[sota_df['id'] == 'scored_0001'].iloc[0]['program'])
regs = list(seeds) + [0] * (48 - len(seeds))
goals_set = set(goals)
order_230 = []
for i, (op, a, b, d) in enumerate(prog_230):
    va, vb = regs[a], regs[b]
    if op == '+': v = va + vb
    elif op == '-': v = va - vb
    elif op == '*': v = va * vb
    elif op == '/': v = va // vb
    regs[d] = v
    if v in goals_set and v not in order_230:
        order_230.append(v)

print(f"Loaded target order of {len(order_230)} targets.")
inp = f"scored_0001 {limit} {len(seeds)} {len(order_230)}\n" + ' '.join(map(str, seeds)) + '\n' + ' '.join(map(str, order_230)) + '\n'

exe = 'research/atakan/extracted_source/elf_congruence_minpal.exe'

for w in [3, 6, 10]:
    # TARGET_ORDER = 0 (use input order directly)
    cmd = [exe, str(w), '0.18', '48', '54', '20', '0', '1']
    res = subprocess.run(cmd, input=inp, text=True, capture_output=True)
    lines = [l for l in res.stdout.strip().split('\n') if l.startswith('scored_0001')]
    if lines:
        prog = json.loads(lines[0][len('scored_0001'):].strip())
        vm = ElfVM(value_limit=limit)
        result = vm.run_program(seeds, prog, set(goals))
        print(f"Width {w:2d} with Prog 230 target order: len={len(prog)} | Success: {result['success']}")
