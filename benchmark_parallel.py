import subprocess
import json
import time
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from src.vm import ElfVM

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles = pd.read_csv('data/puzzles.csv').set_index('id')
sub = pd.read_csv('submissions/submission_SOTA_best.csv').set_index('id')
exe = 'research/datasets/arsen/source_bundle/solver_v2_static.exe'

test_pids = [
    'scored_0001', 'scored_0010', 'scored_0050', 'scored_0100', 'scored_0200',
    'scored_0300', 'scored_0400', 'scored_0500', 'scored_0600', 'scored_0700'
]

configs = [
    ['8', '112', '0.14', '0', '0', '64'],
    ['8', '112', '0.18', '0', '1', '64'],
    ['10', '128', '0.18', '0', '42', '64'],
    ['12', '128', '0.16', '1', '0', '64'],
    ['12', '128', '0.20', '0', '1', '64'],
]

def eval_puzzle(pid):
    prog = json.loads(sub.loc[pid, 'program'])
    cur_best = len(prog)
    seeds = json.loads(puzzles.loc[pid, 'starting_values'])
    targets = json.loads(puzzles.loc[pid, 'targets'])
    limit = int(puzzles.loc[pid, 'value_limit'])

    payload = f'{pid} {limit} {len(seeds)} {len(targets)} ' + ' '.join(map(str, seeds)) + ' ' + ' '.join(map(str, targets)) + '\n'

    best_len = cur_best
    best_cand = None
    for cfg in configs:
        res = subprocess.run([exe, *cfg], input=payload, text=True, capture_output=True)
        if res.returncode == 0 and res.stdout.strip():
            parts = res.stdout.strip().split(' ', 1)
            cand = json.loads(parts[1])
            vm = ElfVM(48, limit)
            if vm.run_program(seeds, cand, set(targets))['success'] and len(cand) < best_len:
                best_len = len(cand)
                best_cand = cand
    return pid, cur_best, best_len

def main():
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(eval_puzzle, test_pids))
    dt = time.time() - t0
    print(f'Done in {dt:.2f}s!')
    for pid, orig, new in results:
        diff = new - orig
        status = f'GAIN -{abs(diff)}' if diff < 0 else ('TIED' if diff == 0 else f'+{diff}')
        print(f'  {pid}: orig={orig}, new={new} ({status})')

if __name__ == '__main__':
    main()
