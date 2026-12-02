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
p = puzzles_df[puzzles_df['id'] == 'scored_0001'].iloc[0]
seeds = json.loads(p['starting_values'])
goals = json.loads(p['targets'])
limit = int(p['value_limit'])
inp = f"scored_0001 {limit} {len(seeds)} {len(goals)}\n" + ' '.join(map(str, seeds)) + '\n' + ' '.join(map(str, goals)) + '\n'

exe = 'research/atakan/extracted_source/elf_congruence_generated.exe'

for order in [0, 1, 2]:
    for w in [3, 6, 8]:
        # argv: [width, ALPHA, N_DONE, N_RECENT, INDEX_BITS, TARGET_ORDER, ENABLE_CONGRUENCE]
        cmd = [exe, str(w), '0.18', '52', '56', '20', str(order), '1']
        t0 = time.time()
        res = subprocess.run(cmd, input=inp, text=True, capture_output=True)
        dt = time.time() - t0
        lines = [l for l in res.stdout.strip().split('\n') if l.startswith('scored_0001')]
        if lines:
            prog = json.loads(lines[0][len('scored_0001'):].strip())
            # Verify with ElfVM
            vm = ElfVM(value_limit=limit)
            result = vm.run_program(seeds, prog, set(goals))
            print(f"order={order} w={w}: len={len(prog)} in {dt:.2f}s | Success: {result['success']} (missing: {len(result['missing_targets'])})")
        else:
            print(f"order={order} w={w}: failed in {dt:.2f}s | stderr: {res.stderr.strip()[:100]}")
