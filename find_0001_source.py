import json
import glob
import pandas as pd

files = glob.glob('research/**/*.csv', recursive=True) + glob.glob('submissions/*.csv')
best_sources = []
for f in files:
    try:
        df = pd.read_csv(f)
        if 'id' in df.columns and 'program' in df.columns:
            sub = df[df['id'] == 'scored_0001']
            if len(sub):
                prog = json.loads(sub.iloc[0]['program'])
                best_sources.append((f, len(prog)))
    except Exception:
        pass

best_sources.sort(key=lambda x: x[1])
for f, l in best_sources[:10]:
    print(f"{f}: {l}")
