#!/usr/bin/env python3
"""Santa 2026 (Elf Calculator) validator and scorer. Our own code.

Usage:
  python3 validate.py SUBMISSION.csv [--puzzles PUZZLES.csv]      # full check + score
  import: from validate import load_puzzles, check_program
Rules implemented from the competition Data/Evaluation pages:
  48 registers; start values in regs 0..k-1; op in + - * /; sources defined; result positive int <= value_limit;
  '-' needs a>b; '/' exact; every target must appear in some register at some time (start counts);
  <=4096 instructions; JSON cell <= 131072 UTF-8 bytes.
"""
import csv, json, sys, os
csv.field_size_limit(10**9)
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PUZZLES = os.path.join(HERE, '..', 'data_shared', 'puzzles.csv')

def load_puzzles(path=DEFAULT_PUZZLES):
    out = {}
    for r in csv.DictReader(open(path)):
        out[r['id']] = dict(start=json.loads(r['starting_values']), targets=json.loads(r['targets']),
                            limit=int(r['value_limit']), regs=int(r['registers']),
                            family=r.get('family'), tier=r.get('design_tier'))
    return out

def check_program(p, prog):
    """Return (ok, message). p: puzzle dict; prog: list of [op,i,j,d]."""
    R = [None]*p['regs']
    for k, v in enumerate(p['start']): R[k] = v
    need = set(p['targets']) - set(p['start'])
    lim = p['limit']
    if len(prog) > 4096: return False, 'too many instructions'
    for n, ins in enumerate(prog):
        if not (isinstance(ins, list) and len(ins) == 4): return False, f'bad instr {n}'
        op, i, j, d = ins
        if op not in ('+', '-', '*', '/'): return False, f'bad op {n}'
        for x in (i, j, d):
            if type(x) is not int or not (0 <= x < p['regs']): return False, f'bad reg {n}'
        a, b = R[i], R[j]
        if a is None or b is None: return False, f'undefined source at {n}'
        if op == '+': v = a + b
        elif op == '-':
            if a <= b: return False, f'nonpositive sub at {n}'
            v = a - b
        elif op == '*': v = a * b
        else:
            if a % b: return False, f'inexact div at {n}'
            v = a // b
        if v > lim: return False, f'over limit at {n}'
        R[d] = v
        need.discard(v)
    if need: return False, f'{len(need)} targets missing'
    return True, 'ok'

def cell_ok(prog):
    return len(json.dumps(prog, separators=(',', ':')).encode()) <= 131072

def main():
    sub = sys.argv[1]
    pz = sys.argv[sys.argv.index('--puzzles')+1] if '--puzzles' in sys.argv else DEFAULT_PUZZLES
    P = load_puzzles(pz)
    rows = list(csv.reader(open(sub, encoding='utf-8')))
    assert rows[0] == ['id', 'program'], 'header must be id,program'
    seen = set(); total = 0; bad = 0
    for rid, cell in rows[1:]:
        if rid in seen or rid not in P: print('BAD id', rid); bad += 1; continue
        seen.add(rid)
        prog = json.loads(cell)
        ok, msg = check_program(P[rid], prog)
        if not ok or not cell_ok(prog): print('INVALID', rid, msg); bad += 1
        total += len(prog)
    missing = set(P) - seen
    if missing: print('MISSING', len(missing)); bad += len(missing)
    print(f'score {total}  invalid {bad}  rows {len(seen)}')
    sys.exit(1 if bad else 0)

if __name__ == '__main__':
    main()
