import pandas as pd
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from src.vm import ElfVM

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

def evaluate_puzzle(args):
    pid, seeds, goals, limit, curr_prog = args
    curr_len = len(curr_prog)
    
    inp_sorted = f"{pid} {limit} {len(seeds)} {len(goals)}\n" + ' '.join(map(str, seeds)) + '\n' + ' '.join(map(str, sorted(goals))) + '\n'
    inp_raw = f"{pid} {limit} {len(seeds)} {len(goals)}\n" + ' '.join(map(str, seeds)) + '\n' + ' '.join(map(str, goals)) + '\n'
    
    best_len = curr_len
    best_prog = curr_prog
    method = "current"
    
    # Tool 1: elf_congruence_minpal
    exe_cong = 'research/atakan/extracted_source/elf_congruence_minpal.exe'
    for inp in [inp_sorted, inp_raw]:
        for order in [0, 1, 2]:
            for w in [6, 12]:
                for alpha in [0.18, 0.24]:
                    cmd = [exe_cong, str(w), str(alpha), '48', '54', '20', str(order), '1']
                    try:
                        res = subprocess.run(cmd, input=inp, text=True, capture_output=True, timeout=5)
                        lines = [l for l in res.stdout.strip().split('\n') if l.startswith(pid)]
                        if lines:
                            prog = json.loads(lines[0][len(pid):].strip())
                            if len(prog) < best_len:
                                vm = ElfVM(value_limit=limit)
                                if vm.run_program(seeds, prog, set(goals))['success']:
                                    best_len = len(prog)
                                    best_prog = prog
                                    method = f"congruence(w={w},a={alpha},ord={order})"
                    except Exception:
                        pass
                        
    # Tool 2: elf_shared_synthesis_minpal
    exe_syn = 'research/atakan/extracted_source/elf_shared_synthesis_minpal.exe'
    for mode in [0, 3, 9]:
        cmd = [exe_syn, '16', '6', '54', '3', str(mode)]
        try:
            res = subprocess.run(cmd, input=inp_sorted, text=True, capture_output=True, timeout=10)
            lines = [l for l in res.stdout.strip().split('\n') if l.startswith(pid)]
            if lines:
                prog = json.loads(lines[0][len(pid):].strip())
                if len(prog) < best_len:
                    vm = ElfVM(value_limit=limit)
                    if vm.run_program(seeds, prog, set(goals))['success']:
                        best_len = len(prog)
                        best_prog = prog
                        method = f"synthesis(mode={mode})"
        except Exception:
            pass
            
    diff = best_len - curr_len
    return pid, curr_len, best_len, diff, method, best_prog

def main():
    puzzles_df = pd.read_csv('data/puzzles.csv')
    sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
    sota_map = dict(zip(sota_df['id'], sota_df['program'].apply(lambda x: json.loads(x))))
    puzzles_map = {r['id']: r for _, r in puzzles_df.iterrows()}

    # Select 30 diverse puzzles
    sorted_by_len = sorted(sota_map.items(), key=lambda x: len(x[1]))
    small_sample = [p for p, _ in sorted_by_len[:6]]
    med_sample = [p for p, _ in sorted_by_len[250:260]]
    large_sample = [p for p, _ in sorted_by_len[600:614]]
    sample_pids = small_sample + med_sample + large_sample

    print(f"Benchmarking {len(sample_pids)} diverse puzzles across our solver suite:")
    tasks = []
    for pid in sample_pids:
        p = puzzles_map[pid]
        seeds = json.loads(p['starting_values'])
        goals = json.loads(p['targets'])
        limit = int(p['value_limit'])
        tasks.append((pid, seeds, goals, limit, sota_map[pid]))

    gains = 0
    with ProcessPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(evaluate_puzzle, t): t[0] for t in tasks}
        for fut in as_completed(futures):
            pid, curr_len, best_len, diff, method, best_prog = fut.result()
            if diff < 0:
                print(f"  *** GAIN! {pid}: {curr_len} -> {best_len} ({diff:+d} steps) via {method} ***", flush=True)
                gains += (-diff)
            else:
                print(f"  {pid}: {curr_len} -> {best_len} (+0)", flush=True)

    print(f"\nDone sweep! Total steps saved: {gains}")

if __name__ == '__main__':
    main()
