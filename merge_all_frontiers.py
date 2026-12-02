import glob
import json
import os
import pandas as pd
from src.vm import ElfVM
from src.parser import load_puzzles

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles = load_puzzles('data/puzzles.csv')

# Start with goodpjw (132,954)
df_base = pd.read_csv('research/datasets_new/goodpjw/our_programs.csv')
best = {r['id']: json.loads(r['program']) for _, r in df_base.iterrows()}

# Apply asterios gift (132,953)
with open('research/asterios_new/santa-2026-best-public-score-a-gift-per-run.ipynb', encoding='utf-8') as f:
    nb = json.load(f)
src = ''.join(nb['cells'][7]['source'])
idx = src.find('CHANGE = {')
end_idx = src.find('\n\nfor pid', idx)
dict_str = src[idx+9:end_idx].strip()
change = json.loads(dict_str)
for pid, prog in change.items():
    if len(prog) < len(best[pid]):
        p = puzzles[pid]
        vm = ElfVM(value_limit=p.value_limit)
        if vm.run_program(p.starting_values, prog, set(p.targets))['success']:
            print(f"Applied Asterios gift on {pid}: {len(best[pid])} -> {len(prog)}")
            best[pid] = prog

# Now inspect EVERY SINGLE CSV file anywhere in research/
all_csvs = glob.glob('research/**/*.csv', recursive=True) + glob.glob('submissions/*.csv')
# Exclude known invalid or sample files
all_csvs = [f for f in all_csvs if 'sample' not in f and 'practice' not in f and 'history' not in f and 'families' not in f and 'atlas' not in f and 'headroom' not in f and 'experiments' not in f and 'attribution' not in f and 'goutam' not in f]

print(f"Auditing {len(all_csvs)} candidate CSV files...")
total_extra_saved = 0

for fpath in all_csvs:
    try:
        df = pd.read_csv(fpath)
        if 'id' in df.columns and 'program' in df.columns:
            for _, r in df.iterrows():
                pid = r['id']
                if pid in best:
                    try:
                        prog = json.loads(r['program'])
                        if len(prog) < len(best[pid]):
                            p = puzzles[pid]
                            vm = ElfVM(value_limit=p.value_limit)
                            res = vm.run_program(p.starting_values, prog, set(p.targets))
                            if res['success']:
                                diff = len(best[pid]) - len(prog)
                                print(f"  [WIN] {pid}: {len(best[pid])} -> {len(prog)} (-{diff}) from {fpath}")
                                best[pid] = prog
                                total_extra_saved += diff
                    except Exception:
                        pass
    except Exception:
        pass

total_score = sum(len(p) for p in best.values())
print("="*60)
print(f"AUDIT COMPLETE!")
print(f"Final Combined Global Frontier: {total_score:,} instructions")
print("="*60)

# Save to submissions/submission_132k_frontier.csv
rows = [{'id': k, 'program': json.dumps(v, separators=(',', ':'))} for k, v in best.items()]
df_out = pd.DataFrame(rows)
out_path = 'submissions/submission_132k_frontier.csv'
df_out.to_csv(out_path, index=False)
print(f"Written verified submission to: {out_path}")
