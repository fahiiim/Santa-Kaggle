import pandas as pd
import json
import subprocess
import time
from src.vm import ElfVM

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles_df = pd.read_csv('data/puzzles.csv')
p = puzzles_df[puzzles_df['id'] == 'scored_0051'].iloc[0]
seeds = json.loads(p['starting_values'])
goals = json.loads(p['targets'])
limit = int(p['value_limit'])

sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
prog_sota = json.loads(sota_df[sota_df['id'] == 'scored_0051'].iloc[0]['program'])
curr_len = len(prog_sota)
print(f"scored_0051: Current SOTA = {curr_len} steps, {len(seeds)} seeds, {len(goals)} targets")

inp = f"scored_0051 {limit} {len(seeds)} {len(goals)}\n" + ' '.join(map(str, seeds)) + '\n' + ' '.join(map(str, sorted(goals))) + '\n'

# Test 1: elf_congruence_minpal with different orders and widths
exe_cong = 'research/atakan/extracted_source/elf_congruence_minpal.exe'
for order in [0, 1, 2]:
    for w in [3, 6, 10]:
        cmd = [exe_cong, str(w), '0.18', '48', '54', '20', str(order), '1']
        t0 = time.time()
        res = subprocess.run(cmd, input=inp, text=True, capture_output=True)
        dt = time.time() - t0
        lines = [l for l in res.stdout.strip().split('\n') if l.startswith('scored_0051')]
        if lines:
            prog = json.loads(lines[0][len('scored_0051'):].strip())
            vm = ElfVM(value_limit=limit)
            result = vm.run_program(seeds, prog, set(goals))
            diff = len(prog) - curr_len
            print(f"congruence order={order} w={w:2d}: {len(prog)} ({diff:+d}) in {dt:.2f}s | Success: {result['success']}")

# Test 2: elf_shared_synthesis_minpal
exe_syn = 'research/atakan/extracted_source/elf_shared_synthesis_minpal.exe'
for mode in [0, 3, 9, 15]:
    cmd = [exe_syn, '16', '6', '54', '3', str(mode)]
    t0 = time.time()
    res = subprocess.run(cmd, input=inp, text=True, capture_output=True)
    dt = time.time() - t0
    lines = [l for l in res.stdout.strip().split('\n') if l.startswith('scored_0051')]
    if lines:
        prog = json.loads(lines[0][len('scored_0051'):].strip())
        vm = ElfVM(value_limit=limit)
        result = vm.run_program(seeds, prog, set(goals))
        diff = len(prog) - curr_len
        print(f"synthesis mode={mode:2d}: {len(prog)} ({diff:+d}) in {dt:.2f}s | Success: {result['success']}")
