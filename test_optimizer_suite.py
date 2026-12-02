import json
import subprocess
import time
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from src.vm import ElfVM

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

def optimize_case(args):
    pid, seeds, goals, limit, orig_prog = args
    curr_len = len(orig_prog)
    best_len = curr_len
    best_prog = orig_prog
    actions = []
    
    window_exe = 'research/atakan/extracted_source/elf_window.exe'
    scaffold_exe = 'research/atakan/extracted_source/elf_scaffold_exchange.exe'
    
    def make_inp(prog):
        inp = f"{pid} {limit} {len(seeds)} {len(goals)} {len(prog)}\n"
        inp += ' '.join(map(str, seeds)) + '\n'
        inp += ' '.join(map(str, goals)) + '\n'
        for s in prog:
            inp += f"{s[0]} {s[1]} {s[2]} {s[3]}\n"
        return inp
        
    def try_window(w, p):
        nonlocal best_len, best_prog
        inp = make_inp(best_prog)
        try:
            res = subprocess.run([window_exe, str(w), str(p)], input=inp, text=True, capture_output=True, timeout=8)
            lines = res.stdout.strip().split('\n')
            if lines and len(lines[0].split()) >= 2:
                new_len = int(lines[0].split()[1])
                if new_len < best_len and len(lines) == new_len + 1:
                    new_prog = []
                    for line in lines[1:]:
                        toks = line.split()
                        new_prog.append([toks[0], int(toks[1]), int(toks[2]), int(toks[3])])
                    vm = ElfVM(value_limit=limit)
                    if vm.run_program(seeds, new_prog, set(goals))['success']:
                        best_len = new_len
                        best_prog = new_prog
                        actions.append(f"win({w},{p})")
                        return True
        except Exception:
            pass
        return False

    def try_scaffold(jobs, w, z, l, p, m):
        nonlocal best_len, best_prog
        inp = make_inp(best_prog)
        try:
            res = subprocess.run([scaffold_exe, str(jobs), str(w), str(z), str(l), str(p), str(m)], 
                                input=inp, text=True, capture_output=True, timeout=12)
            lines = res.stdout.strip().split('\n')
            if lines and len(lines[0].split()) >= 2:
                new_len = int(lines[0].split()[1])
                if new_len < best_len and len(lines) == new_len + 1:
                    new_prog = []
                    for line in lines[1:]:
                        toks = line.split()
                        new_prog.append([toks[0], int(toks[1]), int(toks[2]), int(toks[3])])
                    vm = ElfVM(value_limit=limit)
                    if vm.run_program(seeds, new_prog, set(goals))['success']:
                        best_len = new_len
                        best_prog = new_prog
                        actions.append(f"scaffold({w},{z},{m})")
                        return True
        except Exception:
            pass
        return False

    # Multi-phase optimization pipeline:
    # Phase 1: Elide helpers & reschedule
    try_window(0, 8)
    try_window(-20, 16)
    
    # Phase 2: Graph rewrites
    try_window(-2050, 8)
    try_window(-4050, 8)
    
    # Phase 3: Window sweeps
    try_window(2, 4)
    try_window(102, 4)
    
    # Phase 4: Scaffold exchange variants
    try_scaffold(16, 4, 4, 88, 2, 1)
    try_scaffold(16, 4, 4, 88, 2, 2)
    
    # Phase 5: Re-elide & re-window if scaffold improved
    if best_len < curr_len:
        try_window(0, 8)
        try_window(2, 4)

    return pid, curr_len, best_len, best_len - curr_len, best_prog, '+'.join(actions)

def main():
    puzzles_df = pd.read_csv('data/puzzles.csv')
    sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
    sota_map = dict(zip(sota_df['id'], sota_df['program'].apply(lambda x: json.loads(x))))
    puzzles_map = {r['id']: r for _, r in puzzles_df.iterrows()}
    
    # Pick 50 diverse puzzles
    pids = list(sota_df['id'])[50:100]
    tasks = []
    for pid in pids:
        p = puzzles_map[pid]
        seeds = json.loads(p['starting_values'])
        goals = json.loads(p['targets'])
        limit = int(p['value_limit'])
        tasks.append((pid, seeds, goals, limit, sota_map[pid]))
        
    print(f"Testing pipeline on {len(tasks)} puzzles (scored_0050 to scored_0100)...")
    total_gain = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=10) as pool:
        futures = {pool.submit(optimize_case, t): t[0] for t in tasks}
        for fut in as_completed(futures):
            pid, curr, best, diff, _, acts = fut.result()
            if diff < 0:
                print(f"  [GAIN] {pid}: {curr} -> {best} ({diff:+d}) via {acts}", flush=True)
                total_gain += (-diff)
    print(f"Done in {time.time()-t0:.2f}s! Total gain: {total_gain}")

if __name__ == '__main__':
    main()
