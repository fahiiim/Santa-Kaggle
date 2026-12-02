"""
Rank 1 Autonomous Optimization Pipeline for Santa 2026 - The Elf Calculator.
Combines 4 distinct C++ SOTA engines:
1. Multiplier Frontier Hub Synthesis (frontier.exe with santa_factor64.h)
2. Interface Closure Optimizer (closure.exe)
3. Simulated Annealing Diverse Crossover (anneal.exe)
4. Value-DAG LNS with Kick-Slack & Helper Moves (elfopt.exe)
Runs in parallel across all CPU cores to continuously grind steps toward Rank 1.
"""
import os
import sys
import time
import json
import csv
import glob
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

BASE_DIR = r"C:\Users\Md Fahim Sarker\Desktop\santa-2026"
GOODPJW_DIR = os.path.join(BASE_DIR, r"research\datasets_new\goodpjw")
sys.path.insert(0, GOODPJW_DIR)
import elf
import pfmt

PUZZLES_PATH = os.path.join(BASE_DIR, r"data\puzzles.csv")
BEST_PATH = os.path.join(BASE_DIR, r"submissions\submission_new_best.csv")
HIST_PATH = os.path.join(BASE_DIR, r"rank1_search_history.csv")

FRONTIER_BIN = os.path.join(GOODPJW_DIR, r"atakan_optimizers\frontier.exe")
CLOSURE_BIN = os.path.join(GOODPJW_DIR, r"atakan_optimizers\closure.exe")
ANNEAL_BIN = os.path.join(GOODPJW_DIR, r"wangjakie_strategies\anneal.exe")
ELFOPT_BIN = os.path.join(GOODPJW_DIR, r"elfopt.exe")

P = elf.load_puzzles(PUZZLES_PATH)

def load_donor_banks():
    """Load historical candidate tapes from multiple sources for crossover."""
    banks = {}
    csv_candidates = [
        os.path.join(BASE_DIR, r"research\datasets_new\asterios\best_programs.csv"),
        os.path.join(BASE_DIR, r"research\datasets_new\alexchilton\rudolph_programs.csv"),
        os.path.join(BASE_DIR, r"research\datasets_new\kindasomethin\submission_133813.csv"),
        os.path.join(BASE_DIR, r"submissions\submission_141077_verified.csv"),
    ]
    for path in csv_candidates:
        if os.path.exists(path):
            try:
                sub = elf.read_submission(path)
                for k, prog in sub.items():
                    banks.setdefault(k, []).append(prog)
            except Exception:
                pass
    return banks

DONOR_BANKS = load_donor_banks()

def get_current_best():
    return elf.read_submission(BEST_PATH)

def save_current_best(S, note=""):
    tmp = BEST_PATH + ".tmp"
    elf.write_submission(tmp, P, S)
    os.replace(tmp, BEST_PATH)
    total = sum(len(p) for p in S.values())
    with open(HIST_PATH, "a") as f:
        f.write(f"{time.time()},{total},{note}\n")
    print(f"[{time.strftime('%H:%M:%S')}] NEW BEST SAVED! Total score: {total:,} ({note})", flush=True)

def optimize_with_frontier(batch_pids, S, budget_ms=2000):
    """Run Atakan's multiplier frontier on a batch."""
    salt = random.randrange(1, 2**31)
    args = [FRONTIER_BIN, "8", "4200", "9", "10", "9", str(salt), str(budget_ms)]
    
    def case(k):
        p = P[k]; t = sorted(set(p.targets)); prog = S[k]
        return "\n".join([f"{k} {p.limit} {len(p.starts)} {len(t)} {len(prog)}", " ".join(map(str, p.starts)),
                          " ".join(map(str, t))] + [f"{op} {x} {y} {d}" for op, x, y, d in prog])
                          
    inp = "\n".join(case(k) for k in batch_pids) + "\n"
    try:
        r = subprocess.run(args, input=inp, capture_output=True, text=True, timeout=len(batch_pids) * (budget_ms / 1000.0) + 15)
        lines = r.stdout.splitlines(); pos = 0; wins = {}
        while pos < len(lines):
            head = lines[pos].split(); pos += 1
            if len(head) < 2: continue
            k, n = head[0], int(head[1])
            prog = [[x[0], int(x[1]), int(x[2]), int(x[3])] for x in (l.split() for l in lines[pos:pos + n])]
            pos += n
            if k in S and n < len(S[k]):
                try:
                    ok = elf.replay(P[k], prog)
                    if ok < len(S[k]): wins[k] = prog
                except Exception:
                    pass
        return wins
    except Exception:
        return {}

def optimize_with_closure(batch_pids, S, ms=3000):
    """Run Atakan's interface closure optimizer on a batch."""
    salt = random.randrange(1, 2**31)
    args = [CLOSURE_BIN, "92", "32", "4", str(salt), str(ms)]
    
    def case(k):
        p = P[k]; t = sorted(set(p.targets)); prog = S[k]
        return "\n".join([f"{k} {p.limit} {len(p.starts)} {len(t)} {len(prog)}", " ".join(map(str, p.starts)),
                          " ".join(map(str, t))] + [f"{op} {x} {y} {d}" for op, x, y, d in prog])
                          
    inp = "\n".join(case(k) for k in batch_pids) + "\n"
    try:
        r = subprocess.run(args, input=inp, capture_output=True, text=True, timeout=len(batch_pids) * (ms / 1000.0) + 15)
        lines = r.stdout.splitlines(); pos = 0; wins = {}
        while pos < len(lines):
            head = lines[pos].split(); pos += 1
            if len(head) < 2: continue
            k, n = head[0], int(head[1])
            prog = [[x[0], int(x[1]), int(x[2]), int(x[3])] for x in (l.split() for l in lines[pos:pos + n])]
            pos += n
            if k in S and n < len(S[k]):
                try:
                    ok = elf.replay(P[k], prog)
                    if ok < len(S[k]): wins[k] = prog
                except Exception:
                    pass
        return wins
    except Exception:
        return {}

def optimize_with_anneal(batch_pids, S, rounds=1000):
    """Run Wang Jakie's simulated annealing crossover on a batch."""
    def job_text(k):
        p = P[k]
        tapes = [S[k]]
        if k in DONOR_BANKS:
            tapes += [t for t in DONOR_BANKS[k] if len(t) <= len(S[k]) + 4][:3]
        rows = [f"{p.limit} {p.registers} {rounds} 0 {random.randrange(1, 2**31)}",
                " ".join(map(str, (len(p.starts), *p.starts))),
                " ".join(map(str, (len(set(p.targets)), *sorted(set(p.targets))))), str(len(tapes))]
        for t in tapes:
            rows.append(str(len(t))); rows += [f"{op} {x} {y} {d}" for op, x, y, d in t]
        return "\n".join(rows)

    inp = f"{len(batch_pids)}\n" + "\n".join(job_text(k) for k in batch_pids) + "\n"
    try:
        r = subprocess.run([ANNEAL_BIN], input=inp, capture_output=True, text=True, timeout=len(batch_pids) * 15 + 15)
        lines = [l.strip() for l in r.stdout.splitlines() if l.strip()]
        wins = {}
        for k, line in zip(batch_pids, lines):
            toks = line.split()
            n = int(toks[0])
            if n < len(S[k]):
                cand = []
                idx = 1
                for _ in range(n):
                    cand.append([toks[idx], int(toks[idx+1]), int(toks[idx+2]), int(toks[idx+3])])
                    idx += 4
                try:
                    ok = elf.replay(P[k], cand)
                    if ok < len(S[k]): wins[k] = cand
                except Exception:
                    pass
        return wins
    except Exception:
        return {}

def run_round(engine_name, batch_size=4, jobs=10, limit_pids=100):
    S = get_current_best()
    # Sort by longest programs
    all_pids = sorted(P.keys(), key=lambda k: -len(S[k]))[:limit_pids]
    random.shuffle(all_pids)
    
    batches = [all_pids[i:i + batch_size] for i in range(0, len(all_pids), batch_size)]
    print(f"[{time.strftime('%H:%M:%S')}] Round '{engine_name}': {len(all_pids)} puzzles in {len(batches)} batches across {jobs} workers...", flush=True)
    
    def worker(batch):
        if engine_name == "frontier": return optimize_with_frontier(batch, S)
        elif engine_name == "closure": return optimize_with_closure(batch, S)
        elif engine_name == "anneal": return optimize_with_anneal(batch, S)
        return {}

    wins = {}
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        for res in executor.map(worker, batches):
            wins.update(res)
            
    if wins:
        gained = 0
        for k, prog in wins.items():
            if len(prog) < len(S[k]):
                diff = len(S[k]) - len(prog)
                print(f"  >>> [WIN] {k}: {len(S[k])} -> {len(prog)} (-{diff}) via {engine_name}!", flush=True)
                gained += diff
                S[k] = prog
        if gained > 0:
            save_current_best(S, note=f"{engine_name} -{gained}")
            return gained
    return 0

def main_loop(rounds=10):
    engines = ["frontier", "closure", "anneal"]
    for r in range(rounds):
        engine = engines[r % len(engines)]
        print(f"\n==========================================", flush=True)
        print(f"  CYCLE {r+1}/{rounds} | ENGINE: {engine.upper()}", flush=True)
        print(f"==========================================", flush=True)
        run_round(engine, batch_size=4, jobs=10, limit_pids=120)

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    main_loop(n)
