import pandas as pd
import json

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

df = pd.read_csv('submissions/submission_SOTA_best.csv')
puzzles_df = pd.read_csv('data/puzzles.csv')
pm = {r['id']: r for _, r in puzzles_df.iterrows()}

lengths = []
for _, row in df.iterrows():
    pid = row['id']
    prog = json.loads(row['program'])
    p = pm[pid]
    seeds = json.loads(p['starting_values'])
    targets = json.loads(p['targets'])
    lengths.append({
        'id': pid,
        'steps': len(prog),
        'n_seeds': len(seeds),
        'n_targets': len(targets),
        'limit': int(p['value_limit'])
    })

ldf = pd.DataFrame(lengths)
print("Step count percentiles:")
print(ldf['steps'].describe(percentiles=[0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]))

print("\nPuzzles with steps <= 60:", len(ldf[ldf['steps'] <= 60]))
print("Puzzles with steps 61-100:", len(ldf[(ldf['steps'] > 60) & (ldf['steps'] <= 100)]))
print("Puzzles with steps 101-150:", len(ldf[(ldf['steps'] > 100) & (ldf['steps'] <= 150)]))
print("Puzzles with steps 151-200:", len(ldf[(ldf['steps'] > 150) & (ldf['steps'] <= 200)]))
print("Puzzles with steps > 200:", len(ldf[ldf['steps'] > 200]))

# Total steps by bracket
print("\nTotal steps by bracket:")
for low, high in [(0, 60), (61, 100), (101, 150), (151, 200), (201, 400)]:
    sub = ldf[(ldf['steps'] >= low) & (ldf['steps'] <= high)]
    print(f"[{low:3d}-{high:3d}]: {len(sub):3d} puzzles, {sub['steps'].sum():6d} total steps ({sub['steps'].sum()/141085*100:4.1f}%)")
