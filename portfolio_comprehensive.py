import csv
import json
from pathlib import Path
from src.parser import load_puzzles
from src.vm import ElfVM

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

def main():
    puzzles = load_puzzles('data/puzzles.csv')

    # Load baseline
    best = {}
    best_len = {}
    with open('submissions/submission_SOTA_best.csv', 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = row['id']
            prog = json.loads(row['program'])
            best[pid] = prog
            best_len[pid] = len(prog)

    initial_total = sum(best_len.values())
    print(f'Starting baseline total steps: {initial_total:,}')

    candidates = list(Path('research').rglob('*.csv'))
    print(f'Found {len(candidates)} CSV candidate files')

    for c_path in candidates:
        if 'puzzles' in c_path.name or 'sample' in c_path.name:
            continue
        try:
            with open(c_path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if not header or 'id' not in header or 'program' not in header:
                    continue
                id_idx = header.index('id')
                prog_idx = header.index('program')
                improved = 0
                steps_saved = 0
                for row in reader:
                    if len(row) <= max(id_idx, prog_idx):
                        continue
                    pid = row[id_idx]
                    if pid not in puzzles:
                        continue
                    try:
                        prog = json.loads(row[prog_idx])
                    except Exception:
                        continue
                    n = len(prog)
                    if n < best_len[pid]:
                        # Verify with ElfVM
                        p = puzzles[pid]
                        vm = ElfVM(p.registers, p.value_limit)
                        res = vm.run_program(p.starting_values, prog, set(p.targets))
                        if res['success']:
                            saved = best_len[pid] - n
                            best_len[pid] = n
                            best[pid] = prog
                            improved += 1
                            steps_saved += saved
                if improved > 0:
                    print(f'  [{c_path}] improved {improved} puzzles, saved {steps_saved} steps! Current total: {sum(best_len.values()):,}')
        except Exception as e:
            pass

    # Now check JSON files like bikram_updates.json
    json_files = list(Path('research').rglob('*.json'))
    print(f'Found {len(json_files)} JSON candidate files')
    for j_path in json_files:
        if 'manifest' in j_path.name:
            continue
        try:
            with open(j_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, dict):
                    improved = 0
                    steps_saved = 0
                    for pid, prog in data.items():
                        if pid not in puzzles:
                            continue
                        n = len(prog)
                        if n < best_len[pid]:
                            p = puzzles[pid]
                            vm = ElfVM(p.registers, p.value_limit)
                            res = vm.run_program(p.starting_values, prog, set(p.targets))
                            if res['success']:
                                saved = best_len[pid] - n
                                best_len[pid] = n
                                best[pid] = prog
                                improved += 1
                                steps_saved += saved
                    if improved > 0:
                        print(f'  [{j_path}] improved {improved} puzzles, saved {steps_saved} steps! Current total: {sum(best_len.values()):,}')
        except Exception as e:
            pass

    final_total = sum(best_len.values())
    print(f'\nFinal merged score: {final_total:,} (Net improvement: {initial_total - final_total:,} steps)')

    if final_total < initial_total:
        out_path = Path('submissions/submission_portfolio_merged.csv')
        with open(out_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['id', 'program'])
            for pid in sorted(puzzles):
                writer.writerow([pid, json.dumps(best[pid], separators=(',', ':'))])
        print(f'Wrote improved submission to: {out_path}')

if __name__ == '__main__':
    main()
