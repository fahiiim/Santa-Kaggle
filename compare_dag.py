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
goals = set(json.loads(p['targets']))
limit = int(p['value_limit'])
inp = f"scored_0001 {limit} {len(seeds)} {len(goals)}\n" + ' '.join(map(str, seeds)) + '\n' + ' '.join(map(str, sorted(goals))) + '\n'

exe = 'research/atakan/extracted_source/elf_congruence_minpal.exe'
res = subprocess.run([exe, '6', '0.18', '48', '54', '20', '0', '1'], input=inp, text=True, capture_output=True)
prog_300 = json.loads(res.stdout.strip().split('\n')[0][len('scored_0001'):].strip())

sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
prog_230 = json.loads(sota_df[sota_df['id'] == 'scored_0001'].iloc[0]['program'])

def dag_stats(prog, name):
    regs = list(seeds) + [0] * (48 - len(seeds))
    val_at_step = []
    uses = {}
    for i, (op, a, b, d) in enumerate(prog):
        va, vb = regs[a], regs[b]
        if op == '+': v = va + vb
        elif op == '-': v = va - vb
        elif op == '*': v = va * vb
        elif op == '/': v = va // vb
        regs[d] = v
        val_at_step.append(v)
        uses[va] = uses.get(va, 0) + 1
        uses[vb] = uses.get(vb, 0) + 1
    # Check how many non-seed values were used >= 2 times
    shared = {v: c for v, c in uses.items() if v not in seeds and c >= 2}
    print(f"{name}:")
    print(f"  Total non-seed values: {len(val_at_step)}")
    print(f"  Values used >= 2 times (shared hubs): {len(shared)}")
    top_shared = sorted(shared.items(), key=lambda x: -x[1])[:8]
    print(f"  Top shared values (val, use_count):")
    for v, c in top_shared:
        print(f"    val={v} (used {c} times, is_target={v in goals})")

dag_stats(prog_230, "Prog 230 (SOTA)")
dag_stats(prog_300, "Prog 300 (Minpal)")
