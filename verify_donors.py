import glob
import json
import pandas as pd
from src.vm import ElfVM
from src.parser import load_puzzles

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles = load_puzzles('data/puzzles.csv')
best_df = pd.read_csv('submissions/submission_SOTA_best.csv')
best = dict(zip(best_df['id'], best_df['program'].apply(lambda x: json.loads(x))))

all_csvs = glob.glob('research/**/*.csv', recursive=True) + glob.glob('submissions/*.csv')
all_csvs = [f for f in all_csvs if 'submission_SOTA_best' not in f and 'goutam' not in f and 'window' not in f]

valid_improvements = {}
for f in all_csvs:
    try:
        df = pd.read_csv(f)
        if 'id' in df.columns and 'program' in df.columns:
            for _, row in df.iterrows():
                pid = row['id']
                if pid in best:
                    try:
                        prog = json.loads(row['program'])
                        if len(prog) < len(best[pid]):
                            # VERIFY with ElfVM
                            p = puzzles[pid]
                            vm = ElfVM(48, p.value_limit)
                            res = vm.run_program(p.starting_values, prog, set(p.targets))
                            if res['success']:
                                diff = len(best[pid]) - len(prog)
                                if pid not in valid_improvements or diff > valid_improvements[pid][0]:
                                    valid_improvements[pid] = (diff, len(prog), f, prog)
                    except Exception:
                        pass
    except Exception:
        pass

print(f"Total VERIFIED valid improvements found across ALL files: {len(valid_improvements)}")
for pid, (diff, new_len, src, _) in valid_improvements.items():
    print(f"  {pid}: {len(best[pid])} -> {new_len} (-{diff} steps) from {src}")
