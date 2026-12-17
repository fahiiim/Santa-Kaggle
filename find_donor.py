import json
import glob
import pandas as pd

files = glob.glob('research/**/*.csv', recursive=True) + glob.glob('submissions/*.csv')
for f in files:
    try:
        df = pd.read_csv(f)
        if 'id' in df.columns and 'program' in df.columns:
            sub = df[df['id'] == 'scored_0005']
            if len(sub):
                prog = json.loads(sub.iloc[0]['program'])
                print(f"{f}: {len(prog)} steps")
    except Exception:
        pass
