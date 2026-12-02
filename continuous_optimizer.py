"""
Continuous Multi-Engine Optimizer for Santa 2026 - The Elf Calculator.
Runs native C++ Value-DAG LNS (elfopt) and Multiplier-Frontier Hub Synthesis (frontier)
in parallel batches across CPU threads to continuously trim steps from the best submission.
"""
import os
import sys
import time
import json
import glob
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

sys.path.insert(0, r"C:\Users\Md Fahim Sarker\Desktop\santa-2026\research\datasets_new\goodpjw")
import elf
import pfmt

PUZZLES_PATH = r"C:\Users\Md Fahim Sarker\Desktop\santa-2026\data\puzzles.csv"
BEST_PATH = r"C:\Users\Md Fahim Sarker\Desktop\santa-2026\submissions\submission_new_best.csv"
HIST_PATH = r"C:\Users\Md Fahim Sarker\Desktop\santa-2026\optimizer_history.csv"
ELFOPT_BIN = r"C:\Users\Md Fahim Sarker\Desktop\santa-2026\research\datasets_new\goodpjw\elfopt.exe"
FRONTIER_BIN = r"C:\Users\Md Fahim Sarker\Desktop\santa-2026\research\datasets_new\goodpjw\atakan_optimizers\frontier.exe"

P = elf.load_puzzles(PUZZLES_PATH)

def get_current_best():
    return elf.read_submission(BEST_PATH)

def save_current_best(S):
    tmp = BEST_PATH + ".tmp"
    elf.write_submission(tmp, P, S)
    os.replace(tmp, BEST_PATH)

def run_elfopt_shard(shard_pids, S, time_per_puzzle=5.0):
    """Run elfopt.exe on a batch of puzzles."""
    d = r"C:\Users\Md Fahim Sarker\Desktop\santa-2026\temp_opt"
    os.makedirs(d, exist_ok=True)
    tag = random.randrange(10000, 99999)
    in_file = os.path.join(d, f"in_{tag}.txt")
    
    with open(in_file, "w", encoding="utf-8") as f:
        for pid in shard_pids:
            f.write(pfmt.encode(P[pid], S[pid]))
            
    seed = random.randrange(1, 10**9)
    cmd = [
        ELFOPT_BIN,
        "--time", str(time_per_puzzle),
        "--seed", str(seed),
        "--kicks", "100",
        "--kslack", "2",
        "--helpers", "1",
        "--orders", "3"
    ]
    
    try:
        with open(in_file, "r", encoding="utf-8") as inf:
            res = subprocess.run(cmd, stdin=inf, capture_output=True, text=True, timeout=len(shard_pids) * time_per_puzzle + 30)
        improved = {}
        if res.stdout.strip():
            parsed = pfmt.parse_results(res.stdout)
            for pid, prog in parsed.items():
                try:
                    n = elf.replay(P[pid], prog)
                    if n < len(S[pid]):
                        improved[pid] = prog
                except Exception:
                    pass
        return improved
    except Exception as e:
        return {}
    finally:
        if os.path.exists(in_file):
            try: os.remove(in_file)
            except Exception: pass

def optimize_round(jobs=10, time_per_puzzle=5.0, top_k=200):
    S = get_current_best()
    initial_total = sum(len(p) for p in S.values())
    
    # Focus on the longest programs where most slack exists
    all_pids = sorted(P.keys(), key=lambda k: -len(S[k]))
    focus_pids = all_pids[:top_k]
    random.shuffle(focus_pids)
    
    shards = [[] for _ in range(jobs)]
    for i, pid in enumerate(focus_pids):
        shards[i % jobs].append(pid)
        
    print(f"[{time.strftime('%H:%M:%S')}] Launching round on {len(focus_pids)} hardest puzzles ({jobs} jobs, {time_per_puzzle}s per puzzle)...")
    
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        futures = [executor.submit(run_elfopt_shard, sh, S, time_per_puzzle) for sh in shards if sh]
        all_improvements = {}
        for fut in futures:
            imp = fut.result()
            all_improvements.update(imp)
            
    if all_improvements:
        S = get_current_best()
        gain = 0
        for pid, prog in all_improvements.items():
            if len(prog) < len(S[pid]):
                try:
                    ok = elf.replay(P[pid], prog)
                    gain += len(S[pid]) - ok
                    print(f"  [WIN] {pid}: {len(S[pid])} -> {ok} (-{len(S[pid]) - ok})")
                    S[pid] = prog
                except Exception:
                    pass
        if gain > 0:
            save_current_best(S)
            new_total = sum(len(p) for p in S.values())
            with open(HIST_PATH, "a") as h:
                h.write(f"{time.time()},{new_total},{gain}\n")
            print(f"[{time.strftime('%H:%M:%S')}] ROUND SUCCESS: Saved {gain} steps! New total: {new_total}")
            return new_total
    else:
        print(f"[{time.strftime('%H:%M:%S')}] Round finished: No strict improvements found.")
    return initial_total

if __name__ == "__main__":
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    t = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
    for r in range(rounds):
        print(f"\n--- Optimizer Round {r+1}/{rounds} ---")
        optimize_round(jobs=10, time_per_puzzle=t, top_k=150)
