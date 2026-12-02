import json
import pandas as pd

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

puzzles_df = pd.read_csv('data/puzzles.csv')
p_row = puzzles_df[puzzles_df['id'] == 'scored_0051'].iloc[0]
targets = json.loads(p_row['targets'])
limit = int(p_row['value_limit'])

print(f"scored_0051: {len(targets)} targets, limit: {limit}")
for t in targets[:10]:
    print(f"  {t} ({t.bit_length()} bits)")
