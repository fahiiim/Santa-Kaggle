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

def optimize_single(args):
    pid, seeds, goals, limit, orig_prog = args
    curr_len = len(orig_prog)
    best_len = curr_len
    best_prog = orig_prog
    tools_used = []
    
    window_exe = 'research/atakan/extracted_source/elf_window.exe'
    scaffold_exe = 'research/atakan/extracted_source/elf_scaffold_exchange.exe'
    
    # Format input for elf_window / elf_scaffold_exchange
    def make_inp(prog):
        inp = f"{pid} {limit} {len(seeds)} {len(goals)} {len(prog)}\n"
        inp += ' '.join(map(str, seeds)) + '\n'
        inp += ' '.join(map(str, goals)) + '\n'
        for s in prog:
            inp += f"{s[0]} {s[1]} {s[2]} {s[3]}\n"
        return inp
    
    # 1. Try window sweeps on current program
    for w, p in [(2, 4), (102, 4), (0, 8), (-20, 24)]:
        inp = make_inp(best_prog)
        try:
            res = subprocess.run([window_exe, str(w), str(p)], input=inp, text=True, capture_output=True, timeout=10)
            lines = res.stdout.strip().split('\n')
            if lines and len(lines[0].split()) >= 2:
                new_len = int(lines[0].split()[1])
                if new_len < best_len and len(lines) == new_len + 1:
                    new_prog = []
                    for line in lines[1:]:
                        tokens = line.split()
                        new_prog.append([tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])])
                    vm = ElfVM(value_limit=limit)
                    if vm.run_program(seeds, new_prog, set(goals))['success']:
                        best_len = new_len
                        best_prog = new_prog
                        tools_used.append(f"win({w},{p})")
        except Exception:
            pass

    # 2. Try scaffold exchange
    if best_len <= curr_len:
        inp = make_inp(best_prog)
        try:
            res = subprocess.run([scaffold_exe, '28', '4', '4', '88', '2', '1'], input=inp, text=True, capture_output=True, timeout=15)
            lines = res.stdout.strip().split('\n')
            if lines and len(lines[0].split()) >= 2:
                new_len = int(lines[0].split()[1])
                if new_len < best_len and len(lines) == new_len + 1:
                    new_prog = []
                    for line in lines[1:]:
                        tokens = line.split()
                        new_prog.append([tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])])
                    vm = ElfVM(value_limit=limit)
                    if vm.run_program(seeds, new_prog, set(goals))['success']:
                        best_len = new_len
                        best_prog = new_prog
                        tools_used.append("scaffold(28,4,4)")
        except Exception:
            pass

    diff = best_len - curr_len
    return pid, curr_len, best_len, diff, best_prog, '+'.join(tools_used)

def main():
    puzzles_df = pd.read_csv('data/puzzles.csv')
    sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
    sota_map = dict(zip(sota_df['id'], sota_df['program'].apply(lambda x: json.loads(x))))
    puzzles_map = {r['id']: r for _, r in puzzles_df.iterrows()}
    
    # Test first 100 puzzles
    all_pids = list(sota_df['id'])[:100]
    tasks = []
    for pid in all_pids:
        p = puzzles_map[pid]
        seeds = json.loads(p['starting_values'])
        goals = json.loads(p['targets'])
        limit = int(p['value_limit'])
        tasks.append((pid, seeds, goals, limit, sota_map[pid]))
        
    print(f"Starting parallel execution on {len(tasks)} puzzles using 10 workers...")
    total_gain = 0
    with ProcessPoolExecutor(max_workers=10) as pool:
        futures = {pool.submit(optimize_single, t): t[0] for t in tasks}
        for fut in as_completed(futures):
            pid, curr_len, best_len, diff, best_prog, tools = fut.result()
            if diff < 0:
                print(f"  [GAIN] {pid}: {curr_len} -> {best_len} ({diff:+d}) via {tools}", flush=True)
                total_gain += (-diff)
            else:
                pass
    print(f"Finished 100 puzzles. Total gain: {total_gain}")

if __name__ == '__main__':
    main()
