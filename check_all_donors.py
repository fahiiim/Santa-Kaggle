import glob
import json
import pandas as pd

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

best_df = pd.read_csv('submissions/submission_SOTA_best.csv')
best = dict(zip(best_df['id'], best_df['program'].apply(lambda x: json.loads(x))))
initial_score = sum(len(p) for p in best.values())
print(f"Current best score: {initial_score:,}")

all_csvs = glob.glob('research/**/*.csv', recursive=True) + glob.glob('submissions/*.csv')
all_csvs = [f for f in all_csvs if 'submission_SOTA_best' not in f]

improvements = {}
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
                            diff = len(best[pid]) - len(prog)
                            if pid not in improvements or diff > improvements[pid][0]:
                                improvements[pid] = (diff, len(prog), f, prog)
                    except Exception:
                        pass
    except Exception:
        pass

print(f"Found {len(improvements)} potential improvements across all CSV files!")
for pid, (diff, new_len, src, _) in sorted(improvements.items(), key=lambda x: -x[1][0]):
    print(f"  {pid}: {len(best[pid])} -> {new_len} (-{diff} steps) from {src}")
