"""
SANTA 2026 — Maximum Optimization Pipeline
===========================================
Multi-stage, multi-engine optimization that runs every available solver
configuration in parallel, merges results, then applies local-search
post-processing passes.

Stages:
  1. Parallel From-Scratch Synthesis  (solver_v2_static × many configs)
  2. Latent-Hub Joint Synthesis       (elf_shared_synthesis)
  3. Merge best-of-all into portfolio
  4. Local-Search Passes              (elf_pair, elf_suffix_ext, elf_scaffold_exchange)
  5. Final verification & submission
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

# ── project paths ──────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "puzzles.csv"
BEST = ROOT / "submissions" / "submission_SOTA_best.csv"
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"

SOLVER_V2 = ROOT / "research" / "datasets" / "arsen" / "source_bundle" / "solver_v2_static.exe"
SHARED_SYN = ROOT / "research" / "atakan" / "extracted_source" / "elf_shared_synthesis.exe"
SCAFFOLD_EX = ROOT / "research" / "atakan" / "extracted_source" / "elf_scaffold_exchange.exe"
ELF_PAIR = ROOT / "research" / "datasets" / "asterios" / "elf_tools" / "elf_pair.exe"
ELF_SUFFIX = ROOT / "research" / "datasets" / "asterios" / "elf_tools" / "elf_suffix_ext.exe"

# ── puzzle loading ─────────────────────────────────────────────────────
def load_puzzles():
    import pandas as pd, ast
    df = pd.read_csv(DATA)
    puzzles = {}
    for _, row in df.iterrows():
        pid = row['id']
        puzzles[pid] = {
            'id': pid,
            'seeds': ast.literal_eval(row['starting_values']),
            'targets': ast.literal_eval(row['targets']),
            'limit': int(row['value_limit']),
        }
    return puzzles

def load_submission(path):
    sub = {}
    with open(path, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            sub[r['id']] = json.loads(r['program'])
    return sub

def save_submission(sub, path, puzzles):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'program'])
        for pid in sorted(puzzles.keys()):
            w.writerow([pid, json.dumps(sub[pid], separators=(',', ':'))])

def verify_program(puzzle, prog):
    """Fast Python verification."""
    seeds = puzzle['seeds']
    targets = set(puzzle['targets'])
    limit = puzzle['limit']
    bank = list(seeds) + [0] * (48 - len(seeds))
    remaining = targets - set(seeds)
    for op, a, b, d in prog:
        va, vb = bank[a], bank[b]
        if op == '+': res = va + vb
        elif op == '-': res = va - vb
        elif op == '*': res = va * vb
        elif op == '/':
            if vb == 0 or va % vb != 0: return False
            res = va // vb
        else: return False
        if res <= 0 or res > limit: return False
        bank[d] = res
        remaining.discard(res)
    return len(remaining) == 0

# ── Stage 1: Parallel from-scratch synthesis ───────────────────────────
# solver_v2_static argv: width leafmax alpha style ordering trials trace
SOLVER_CONFIGS = [
    # (width, leafmax, alpha, style, ordering, trials)
    (6, 96, 0.18, 0, 0, 32),
    (6, 96, 0.18, 0, 100, 32),
    (6, 96, 0.18, 1, 0, 32),
    (6, 96, 0.18, 1, 100, 32),
    (6, 96, 0.18, 2, 0, 32),
    (6, 96, 0.18, 2, 100, 32),
    (6, 96, 0.18, 3, 0, 32),
    (6, 96, 0.18, 3, 100, 32),
    (8, 96, 0.18, 0, 0, 32),
    (8, 96, 0.18, 0, 100, 32),
    (8, 96, 0.18, 2, 0, 32),
    (8, 96, 0.18, 2, 100, 32),
    (8, 128, 0.18, 0, 0, 32),
    (8, 128, 0.18, 0, 100, 32),
    (8, 128, 0.22, 0, 100, 32),
    (10, 96, 0.15, 0, 100, 32),
    (10, 128, 0.18, 0, 100, 32),
    (4, 72, 0.18, 2, 0, 16),
    (4, 72, 0.18, 2, 100, 16),
    (4, 72, 0.18, 3, 0, 16),
    # Random orderings
    (6, 96, 0.18, 0, 2, 32),
    (6, 96, 0.18, 0, 3, 32),
    (6, 96, 0.18, 0, 5, 32),
    (6, 96, 0.18, 0, 7, 32),
    (6, 96, 0.18, 0, 11, 32),
    (6, 96, 0.18, 0, 13, 32),
    (6, 96, 0.18, 0, 17, 32),
    (6, 96, 0.18, 0, 19, 32),
    (8, 96, 0.18, 0, 2, 32),
    (8, 96, 0.18, 0, 5, 32),
    (8, 96, 0.18, 0, 7, 32),
    (8, 96, 0.18, 0, 11, 32),
]

def run_solver_batch(puzzle_batch, config):
    """Run solver_v2_static on a batch of puzzles with one config."""
    w, l, a, s, o, t = config
    cmd = [str(SOLVER_V2), str(w), str(l), str(a), str(s), str(o), str(t), '0']
    
    input_lines = []
    for p in puzzle_batch:
        input_lines.append(f"{p['id']} {p['limit']} {len(p['seeds'])} {len(p['targets'])}")
        input_lines.append(' '.join(map(str, p['seeds'])))
        input_lines.append(' '.join(map(str, p['targets'])))
    
    payload = '\n'.join(input_lines) + '\n'
    try:
        proc = subprocess.run(cmd, input=payload, text=True, capture_output=True, timeout=600)
        results = {}
        for line in proc.stdout.strip().split('\n'):
            if not line.strip():
                continue
            # Find the puzzle ID (scored_XXXX)
            for p in puzzle_batch:
                if line.startswith(p['id'] + ' '):
                    prog_json = line[len(p['id']):].strip()
                    try:
                        prog = json.loads(prog_json)
                        results[p['id']] = prog
                    except json.JSONDecodeError:
                        pass
                    break
        return results
    except Exception as e:
        return {}

def run_synthesis_batch(puzzle_batch, hubs=12, width=8, leaves=80, pivots=3):
    """Run elf_shared_synthesis on a batch of puzzles."""
    input_lines = []
    for p in puzzle_batch:
        input_lines.append(f"{p['id']} {p['limit']} {len(p['seeds'])} {len(p['targets'])}")
        input_lines.append(' '.join(map(str, p['seeds'])))
        input_lines.append(' '.join(map(str, sorted(p['targets']))))
    
    payload = '\n'.join(input_lines) + '\n'
    cmd = [str(SHARED_SYN), str(hubs), str(width), str(leaves), str(pivots)]
    try:
        proc = subprocess.run(cmd, input=payload, text=True, capture_output=True, timeout=600)
        results = {}
        for line in proc.stdout.strip().split('\n'):
            if not line.strip():
                continue
            for p in puzzle_batch:
                if line.startswith(p['id'] + ' '):
                    prog_json = line[len(p['id']):].strip()
                    try:
                        prog = json.loads(prog_json)
                        results[p['id']] = prog
                    except json.JSONDecodeError:
                        pass
                    break
        return results
    except Exception as e:
        return {}

def run_scaffold_exchange(puzzle, prog, jobs=18, w=4, depth=4, leaves=80, passes=2, variant=3):
    """Run elf_scaffold_exchange on a single puzzle."""
    p = puzzle
    input_text = f"{p['id']} {p['limit']} {len(p['seeds'])} {len(p['targets'])} {len(prog)}\n"
    input_text += ' '.join(map(str, p['seeds'])) + '\n'
    input_text += ' '.join(map(str, p['targets'])) + '\n'
    for s in prog:
        input_text += f"{s[0]} {s[1]} {s[2]} {s[3]}\n"
    
    cmd = [str(SCAFFOLD_EX), str(jobs), str(w), str(depth), str(leaves), str(passes), str(variant)]
    try:
        proc = subprocess.run(cmd, input=input_text, text=True, capture_output=True, timeout=120)
        if proc.returncode != 0:
            return None
        lines = proc.stdout.strip().split('\n')
        if not lines:
            return None
        header = lines[0].split()
        new_len = int(header[1])
        if new_len >= len(prog):
            return None
        new_prog = []
        for i in range(1, new_len + 1):
            parts = lines[i].split()
            new_prog.append([parts[0], int(parts[1]), int(parts[2]), int(parts[3])])
        return new_prog
    except Exception:
        return None

def run_elf_pair(puzzle, prog, width=4, attempts=8, step=1, pairs=2, groups=15):
    """Run elf_pair on a single puzzle."""
    p = puzzle
    input_text = f"{len(p['seeds'])} {len(p['targets'])} {p['limit']} {len(prog)}\n"
    input_text += ' '.join(map(str, p['seeds'])) + '\n'
    input_text += ' '.join(map(str, p['targets'])) + '\n'
    for s in prog:
        input_text += f"{s[0]} {s[1]} {s[2]} {s[3]}\n"
    
    cmd = [str(ELF_PAIR), str(width), str(attempts), str(step), str(pairs), str(groups)]
    try:
        proc = subprocess.run(cmd, input=input_text, text=True, capture_output=True, timeout=120)
        if proc.returncode != 0:
            return None
        tokens = proc.stdout.strip().split()
        new_len = int(tokens[0])
        if new_len >= len(prog):
            return None
        new_prog = []
        idx = 1
        for _ in range(new_len):
            new_prog.append([tokens[idx], int(tokens[idx+1]), int(tokens[idx+2]), int(tokens[idx+3])])
            idx += 4
        return new_prog
    except Exception:
        return None

def run_elf_suffix(puzzle, prog, width=4, attempts=8, step=2):
    """Run elf_suffix_ext on a single puzzle."""
    p = puzzle
    input_text = f"{len(p['seeds'])} {len(p['targets'])} {p['limit']} {len(prog)}\n"
    input_text += ' '.join(map(str, p['seeds'])) + '\n'
    input_text += ' '.join(map(str, p['targets'])) + '\n'
    for s in prog:
        input_text += f"{s[0]} {s[1]} {s[2]} {s[3]}\n"
    
    cmd = [str(ELF_SUFFIX), str(width), str(attempts), str(step)]
    try:
        proc = subprocess.run(cmd, input=input_text, text=True, capture_output=True, timeout=60)
        if proc.returncode != 0:
            return None
        tokens = proc.stdout.strip().split()
        new_len = int(tokens[0])
        if new_len >= len(prog):
            return None
        new_prog = []
        idx = 1
        for _ in range(new_len):
            new_prog.append([tokens[idx], int(tokens[idx+1]), int(tokens[idx+2]), int(tokens[idx+3])])
            idx += 4
        return new_prog
    except Exception:
        return None

# ── Worker functions for ProcessPoolExecutor ───────────────────────────
def _worker_solver(args):
    """Worker: run one solver config on one chunk of puzzles."""
    chunk, config_idx, config = args
    results = run_solver_batch(chunk, config)
    return config_idx, results

def _worker_synthesis(args):
    """Worker: run shared synthesis on one chunk."""
    chunk, params = args
    results = run_synthesis_batch(chunk, *params)
    return results

def _worker_local_search(args):
    """Worker: run local search on a single puzzle."""
    pid, puzzle, prog, tool = args
    if tool == 'pair':
        new_prog = run_elf_pair(puzzle, prog, width=4, attempts=8, step=1, pairs=2, groups=20)
    elif tool == 'suffix':
        new_prog = run_elf_suffix(puzzle, prog, width=4, attempts=8, step=2)
    elif tool == 'scaffold':
        new_prog = run_scaffold_exchange(puzzle, prog)
    else:
        new_prog = None
    
    if new_prog and verify_program(puzzle, new_prog) and len(new_prog) < len(prog):
        return pid, new_prog
    return pid, None

# ── Main pipeline ──────────────────────────────────────────────────────
def main():
    t_start = time.time()
    puzzles = load_puzzles()
    best = load_submission(BEST)
    
    # Also load all donor CSVs
    donor_files = [
        ROOT / "research" / "datasets" / "elias" / "submission.csv",
        ROOT / "research" / "datasets" / "hanif" / "submission.csv",
        ROOT / "research" / "datasets" / "konbu" / "submission.csv",
        ROOT / "research" / "datasets" / "lucifer" / "xray_anchor_v2.csv",
        ROOT / "research" / "datasets" / "ozertuu" / "best_programs.csv",
        ROOT / "research" / "datasets" / "rishabh" / "best_programs.csv",
        ROOT / "research" / "datasets" / "thisray" / "submission.csv",
        ROOT / "research" / "outputs" / "atakan" / "submission.csv",
        ROOT / "research" / "outputs" / "avazaku" / "submission.csv",
        ROOT / "research" / "outputs" / "goutam" / "submission.csv",
        ROOT / "research" / "outputs" / "lightning" / "submission.csv",
        ROOT / "research" / "outputs" / "ozertuu_141131" / "submission.csv",
        ROOT / "research" / "outputs" / "roman" / "submission.csv",
        ROOT / "sacus_output" / "submission.csv",
    ]
    
    for f in donor_files:
        if f.exists():
            try:
                donor = load_submission(f)
                for pid, prog in donor.items():
                    if pid in best and len(prog) < len(best[pid]):
                        if verify_program(puzzles[pid], prog):
                            best[pid] = prog
            except Exception:
                pass
    
    initial_total = sum(len(p) for p in best.values())
    print(f"{'='*70}")
    print(f"  SANTA 2026 - MAXIMUM OPTIMIZATION PIPELINE")
    print(f"  Starting score: {initial_total:,} instructions")
    print(f"{'='*70}")
    
    # Sort puzzles by current cost (hardest first)
    puzzle_list = sorted(puzzles.values(), key=lambda p: len(best[p['id']]), reverse=True)
    
    # ── STAGE 1: Parallel from-scratch solver_v2 ───────────────────────
    print(f"\n[STAGE 1] From-scratch synthesis with {len(SOLVER_CONFIGS)} configs...")
    stage1_gains = 0
    
    # Process in chunks of 50 puzzles per solver call
    CHUNK = 50
    tasks = []
    for cfg_idx, cfg in enumerate(SOLVER_CONFIGS):
        for i in range(0, len(puzzle_list), CHUNK):
            chunk = puzzle_list[i:i+CHUNK]
            tasks.append((chunk, cfg_idx, cfg))
    
    print(f"  Submitting {len(tasks)} solver tasks across {len(SOLVER_CONFIGS)} configs...")
    
    with ProcessPoolExecutor(max_workers=10) as pool:
        futures = {pool.submit(_worker_solver, t): t for t in tasks}
        done_count = 0
        for future in as_completed(futures):
            done_count += 1
            try:
                cfg_idx, results = future.result()
                for pid, prog in results.items():
                    if pid in best and len(prog) < len(best[pid]):
                        if verify_program(puzzles[pid], prog):
                            gain = len(best[pid]) - len(prog)
                            best[pid] = prog
                            stage1_gains += gain
            except Exception as e:
                pass
            if done_count % 50 == 0:
                cur = sum(len(p) for p in best.values())
                print(f"  [{done_count}/{len(tasks)}] Current: {cur:,} (saved {stage1_gains} so far)")
    
    cur = sum(len(p) for p in best.values())
    print(f"  Stage 1 complete: {cur:,} (saved {stage1_gains})")
    
    # Save checkpoint
    save_submission(best, ROOT / "submissions" / "submission_stage1.csv", puzzles)
    
    # ── STAGE 2: Latent hub synthesis for hard puzzles ─────────────────
    print(f"\n[STAGE 2] Latent-hub shared synthesis (hard puzzles)...")
    stage2_gains = 0
    hard_puzzles = [p for p in puzzle_list if len(best[p['id']]) >= 100]
    
    # Multiple synthesis configs
    syn_configs = [
        (12, 8, 80, 3),   # hubs, width, leaves, pivots
        (16, 10, 96, 4),
        (8, 6, 64, 2),
        (20, 12, 100, 5),
    ]
    
    syn_tasks = []
    for params in syn_configs:
        for i in range(0, len(hard_puzzles), 10):
            chunk = hard_puzzles[i:i+10]
            syn_tasks.append((chunk, params))
    
    print(f"  Submitting {len(syn_tasks)} synthesis tasks...")
    
    with ProcessPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(_worker_synthesis, t): t for t in syn_tasks}
        done_count = 0
        for future in as_completed(futures):
            done_count += 1
            try:
                results = future.result()
                for pid, prog in results.items():
                    if pid in best and len(prog) < len(best[pid]):
                        if verify_program(puzzles[pid], prog):
                            gain = len(best[pid]) - len(prog)
                            best[pid] = prog
                            stage2_gains += gain
            except Exception:
                pass
            if done_count % 20 == 0:
                cur = sum(len(p) for p in best.values())
                print(f"  [{done_count}/{len(syn_tasks)}] Current: {cur:,} (saved {stage2_gains} so far)")
    
    cur = sum(len(p) for p in best.values())
    print(f"  Stage 2 complete: {cur:,} (saved {stage2_gains})")
    
    # Save checkpoint
    save_submission(best, ROOT / "submissions" / "submission_stage2.csv", puzzles)
    
    # ── STAGE 3: Local search passes ───────────────────────────────────
    print(f"\n[STAGE 3] Local search passes (elf_pair, elf_suffix, scaffold)...")
    stage3_gains = 0
    
    # Sort again by current cost
    puzzle_list = sorted(puzzles.values(), key=lambda p: len(best[p['id']]), reverse=True)
    
    # Run elf_pair on top 200 hardest
    top_puzzles = puzzle_list[:200]
    pair_tasks = [(p['id'], p, best[p['id']], 'pair') for p in top_puzzles]
    
    print(f"  Running elf_pair on {len(pair_tasks)} puzzles...")
    with ProcessPoolExecutor(max_workers=10) as pool:
        futures = {pool.submit(_worker_local_search, t): t for t in pair_tasks}
        for future in as_completed(futures):
            try:
                pid, new_prog = future.result()
                if new_prog:
                    gain = len(best[pid]) - len(new_prog)
                    best[pid] = new_prog
                    stage3_gains += gain
                    print(f"    GAIN: {pid} saved {gain} steps")
            except Exception:
                pass
    
    # Run elf_suffix on top 200 hardest 
    puzzle_list = sorted(puzzles.values(), key=lambda p: len(best[p['id']]), reverse=True)
    top_puzzles = puzzle_list[:200]
    suffix_tasks = [(p['id'], p, best[p['id']], 'suffix') for p in top_puzzles]
    
    print(f"  Running elf_suffix on {len(suffix_tasks)} puzzles...")
    with ProcessPoolExecutor(max_workers=10) as pool:
        futures = {pool.submit(_worker_local_search, t): t for t in suffix_tasks}
        for future in as_completed(futures):
            try:
                pid, new_prog = future.result()
                if new_prog:
                    gain = len(best[pid]) - len(new_prog)
                    best[pid] = new_prog
                    stage3_gains += gain
                    print(f"    GAIN: {pid} saved {gain} steps")
            except Exception:
                pass
    
    # Run scaffold_exchange on top 100 hardest
    puzzle_list = sorted(puzzles.values(), key=lambda p: len(best[p['id']]), reverse=True)
    top_puzzles = puzzle_list[:100]
    scaffold_tasks = [(p['id'], p, best[p['id']], 'scaffold') for p in top_puzzles]
    
    print(f"  Running scaffold_exchange on {len(scaffold_tasks)} puzzles...")
    with ProcessPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(_worker_local_search, t): t for t in scaffold_tasks}
        for future in as_completed(futures):
            try:
                pid, new_prog = future.result()
                if new_prog:
                    gain = len(best[pid]) - len(new_prog)
                    best[pid] = new_prog
                    stage3_gains += gain
                    print(f"    GAIN: {pid} saved {gain} steps")
            except Exception:
                pass
    
    cur = sum(len(p) for p in best.values())
    print(f"  Stage 3 complete: {cur:,} (saved {stage3_gains})")
    
    # ── STAGE 4: Second round of from-scratch with wider search ────────
    print(f"\n[STAGE 4] Second round synthesis (wider search, random orderings)...")
    stage4_gains = 0
    
    extra_configs = [
        (6, 96, 0.18, 0, 23, 32),
        (6, 96, 0.18, 0, 29, 32),
        (6, 96, 0.18, 0, 31, 32),
        (6, 96, 0.18, 0, 37, 32),
        (6, 96, 0.18, 0, 41, 32),
        (6, 96, 0.18, 0, 43, 32),
        (6, 96, 0.18, 0, 47, 32),
        (6, 96, 0.18, 0, 53, 32),
        (8, 96, 0.18, 0, 13, 32),
        (8, 96, 0.18, 0, 17, 32),
        (8, 96, 0.18, 0, 19, 32),
        (8, 96, 0.18, 0, 23, 32),
        (10, 96, 0.18, 0, 2, 32),
        (10, 96, 0.18, 0, 5, 32),
        (10, 96, 0.18, 0, 7, 32),
        (10, 96, 0.18, 0, 11, 32),
    ]
    
    tasks = []
    for cfg_idx, cfg in enumerate(extra_configs):
        for i in range(0, len(puzzle_list), CHUNK):
            chunk = puzzle_list[i:i+CHUNK]
            tasks.append((chunk, cfg_idx, cfg))
    
    print(f"  Submitting {len(tasks)} solver tasks across {len(extra_configs)} configs...")
    
    with ProcessPoolExecutor(max_workers=10) as pool:
        futures = {pool.submit(_worker_solver, t): t for t in tasks}
        done_count = 0
        for future in as_completed(futures):
            done_count += 1
            try:
                cfg_idx, results = future.result()
                for pid, prog in results.items():
                    if pid in best and len(prog) < len(best[pid]):
                        if verify_program(puzzles[pid], prog):
                            gain = len(best[pid]) - len(prog)
                            best[pid] = prog
                            stage4_gains += gain
            except Exception:
                pass
            if done_count % 50 == 0:
                cur = sum(len(p) for p in best.values())
                print(f"  [{done_count}/{len(tasks)}] Current: {cur:,} (saved {stage4_gains} so far)")
    
    cur = sum(len(p) for p in best.values())
    print(f"  Stage 4 complete: {cur:,} (saved {stage4_gains})")
    
    # ── STAGE 5: Final verification ────────────────────────────────────
    print(f"\n[STAGE 5] Final verification...")
    total = 0
    valid_count = 0
    invalid = []
    for pid in sorted(puzzles.keys()):
        prog = best[pid]
        total += len(prog)
        if verify_program(puzzles[pid], prog):
            valid_count += 1
        else:
            invalid.append(pid)
    
    # Save final submission
    out_path = ROOT / "submissions" / "submission_max_optimized.csv"
    save_submission(best, out_path, puzzles)
    
    dt = time.time() - t_start
    total_saved = initial_total - total
    
    print(f"\n{'='*70}")
    print(f"  OPTIMIZATION COMPLETE")
    print(f"{'='*70}")
    print(f"  Initial score:  {initial_total:,}")
    print(f"  Final score:    {total:,}")
    print(f"  Total saved:    {total_saved:,} instructions")
    print(f"  Valid puzzles:  {valid_count}/1000")
    if invalid:
        print(f"  INVALID:        {invalid}")
    print(f"  Elapsed:        {dt:.1f}s ({dt/60:.1f} min)")
    print(f"  Output file:    {out_path}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
