import json
import pandas as pd
from src.vm import ElfVM
from src.parser import load_puzzles

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles = load_puzzles('data/puzzles.csv')
goutam_df = pd.read_csv('research/outputs/goutam/submission.csv')

valid_count = 0
invalid_count = 0
reasons = {}

for _, row in goutam_df.iterrows():
    pid = row['id']
    prog = json.loads(row['program'])
    p = puzzles[pid]
    
    vm = ElfVM(48, p.value_limit)
    res = vm.run_program(p.starting_values, prog, set(p.targets))
    if res['success']:
        valid_count += 1
    else:
        invalid_count += 1
        err = res['error'] if res['error'] else f"Missing targets: {len(res['missing_targets'])}/{len(p.targets)}"
        reasons[err] = reasons.get(err, 0) + 1

print(f"Goutam submission verification:")
print(f"  Valid: {valid_count}")
print(f"  Invalid: {invalid_count}")
print(f"Top failure reasons:")
for r, c in sorted(reasons.items(), key=lambda x: -x[1])[:10]:
    print(f"  [{c} times] {r}")
