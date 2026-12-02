import json
import subprocess
import time
import os
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from src.vm import ElfVM

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

def optimize_single_puzzle(args):
    pid, seeds, goals, limit, orig_prog = args
    curr_len = len(orig_prog)
    best_len = curr_len
    best_prog = orig_prog
    tools_used = []
    
    window_exe = 'research/atakan/extracted_source/elf_window.exe'
    scaffold_exe = 'research/atakan/extracted_source/elf_scaffold_exchange.exe'
    
    def make_inp(prog):
        inp = f"{pid} {limit} {len(seeds)} {len(goals)} {len(prog)}\n"
        inp += ' '.join(map(str, seeds)) + '\n'
        inp += ' '.join(map(str, goals)) + '\n'
        for s in prog:
            inp += f"{s[0]} {s[1]} {s[2]} {s[3]}\n"
        return inp
        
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
                        tools_used.append(f"scaffold({w},{z},v{m})")
                        return True
        except Exception:
            pass
        return False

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
                        tools_used.append(f"win({w},{p})")
                        return True
        except Exception:
            pass
        return False

    # Try Scaffold Exchange: Variant 1 (cuts + back-join)
    try_scaffold(28, 4, 4, 88, 2, 1)
    
    # Try Scaffold Exchange: Variant 3 (cuts + back-join alternate)
    try_scaffold(28, 4, 4, 88, 2, 3)
    
    # Try Window peephole sweeps & rescheduling
    try_window(2, 4)
    try_window(102, 4)
    try_window(0, 8)
    try_window(-20, 16)
    
    diff = best_len - curr_len
    return pid, curr_len, best_len, diff, best_prog, '+'.join(tools_used)

def main():
    puzzles_df = pd.read_csv('data/puzzles.csv')
    sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
    
    sota_map = {}
    for _, r in sota_df.iterrows():
        sota_map[r['id']] = json.loads(r['program'])
        
    puzzles_map = {r['id']: r for _, r in puzzles_df.iterrows()}
    
    initial_score = sum(len(p) for p in sota_map.values())
    print(f"Starting score: {initial_score:,} instructions across {len(sota_map)} puzzles", flush=True)
    
    tasks = []
    for pid in sota_df['id']:
        p = puzzles_map[pid]
        seeds = json.loads(p['starting_values'])
        goals = json.loads(p['targets'])
        limit = int(p['value_limit'])
        tasks.append((pid, seeds, goals, limit, sota_map[pid]))
        
    total_gains = 0
    improved_count = 0
    checkpoint_file = 'submissions/submission_improved_checkpoint.csv'
    final_output = 'submissions/submission_new_best.csv'
    
    t0 = time.time()
    print(f"Launching 10 parallel workers on all {len(tasks)} puzzles...", flush=True)
    
    processed = 0
    with ProcessPoolExecutor(max_workers=10) as pool:
        futures = {pool.submit(optimize_single_puzzle, t): t[0] for t in tasks}
        for fut in as_completed(futures):
            processed += 1
            pid, curr_len, best_len, diff, best_prog, tools = fut.result()
            if diff < 0:
                sota_map[pid] = best_prog
                total_gains += (-diff)
                improved_count += 1
                print(f"[{processed}/{len(tasks)}] GAIN! {pid}: {curr_len} -> {best_len} ({diff:+d}) via {tools} | Total saved: {total_gains}", flush=True)
            elif processed % 100 == 0:
                print(f"[{processed}/{len(tasks)}] Processed {processed} puzzles. Current total saved: {total_gains} steps", flush=True)
                
            # Periodic checkpoint every 50 puzzles
            if processed % 50 == 0:
                rows = [{'id': k, 'program': json.dumps(v, separators=(',', ':'))} for k, v in sota_map.items()]
                pd.DataFrame(rows).to_csv(checkpoint_file, index=False)
                
    # Final export
    final_score = sum(len(p) for p in sota_map.values())
    rows = [{'id': k, 'program': json.dumps(v, separators=(',', ':'))} for k, v in sota_map.items()]
    df_out = pd.DataFrame(rows)
    df_out.to_csv(final_output, index=False)
    
    print("\n" + "="*60, flush=True)
    print(f"COMPLETED in {time.time()-t0:.2f}s!", flush=True)
    print(f"Initial score: {initial_score:,}", flush=True)
    print(f"Final score:   {final_score:,} (-{total_gains} instructions across {improved_count} puzzles)", flush=True)
    print(f"Saved to:      {final_output}", flush=True)
    print("="*60, flush=True)

if __name__ == '__main__':
    main()
