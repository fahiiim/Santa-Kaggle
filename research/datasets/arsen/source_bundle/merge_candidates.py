"""SPDX-License-Identifier: Apache-2.0
Replay all inputs and select the shortest valid program independently per puzzle.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from run_solver import replay

def main():
    p = argparse.ArgumentParser()
    p.add_argument('inputs', nargs='+')
    p.add_argument('--puzzles', default='/task/data/puzzles.csv')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    rows = list(csv.DictReader(open(a.puzzles)))
    sources = []
    for file in a.inputs:
        records = list(csv.DictReader(open(file)))
        data = {r['id']: r['program'] for r in records}
        assert len(records) == len(data) == len(rows)
        assert set(data) == {r['id'] for r in rows}
        sources.append((file, data))
    report = {'instructions': 0, 'puzzles': len(rows), 'by_source': {}, 'by_family': {},
              'inputs': {file: hashlib.sha256(Path(file).read_bytes()).hexdigest() for file in a.inputs}}
    with open(a.output, 'w') as f:
        w = csv.writer(f); w.writerow(['id', 'program'])
        for row in rows:
            choices = [(replay(row, json.loads(data[row['id']])), i, file, data[row['id']])
                       for i, (file, data) in enumerate(sources)]
            n, _, source, raw = min(choices)
            w.writerow([row['id'], raw])
            report['instructions'] += n
            report['by_source'][source] = report['by_source'].get(source, 0) + 1
            family = row.get('family', 'scored')
            report['by_family'][family] = report['by_family'].get(family, 0) + n
    report['sha256'] = hashlib.sha256(Path(a.output).read_bytes()).hexdigest()
    Path(a.output).with_suffix('.report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
