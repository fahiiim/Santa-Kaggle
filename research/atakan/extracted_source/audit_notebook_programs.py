"""Read-only, exact-integer comparison of the public notebook audit snapshots."""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from santa_optimality import check_cell, read_programs, read_puzzles


ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / 'references/public-score-audit-20261119'
V9 = ROOT / 'release/whole-program-v9/submission.csv'


def load(puzzles, file):
    raw = read_programs(file, puzzles)
    if raw.keys() != puzzles.keys():
        raise ValueError(f'Missing puzzles in {file}')
    return {k: check_cell(p, raw[k]) for k, p in puzzles.items()}


def values(p, code):
    regs = list(p.start) + [None] * (p.registers - len(p.start))
    emitted = []
    for op, i, j, d in code:
        a, b = regs[i], regs[j]
        if op == '+': v = a + b
        elif op == '-': v = a - b
        elif op == '*': v = a * b
        else: v = a // b
        regs[d] = v
        if op in ('+', '*') and b < a: a, b = b, a
        emitted.append((op, a, b, v))
    return emitted


def summarize(puzzles, base, candidate):
    positive, negative, wins, near, delta_by_count = {}, {}, [], Counter(), Counter()
    exact = sum(base[k][0] == candidate[k][0] for k in base)
    for k, (program, new) in candidate.items():
        before, old = base[k]
        p = puzzles[k]
        gain = old.length - new.length
        delta_by_count['large' if len(p.targets) >= 25 else 'small'] += gain
        if gain > 0:
            positive[k] = gain
            left, right = values(p, before), values(p, program)
            vl, vr = {r[3] for r in left} - set(p.start), {r[3] for r in right} - set(p.start)
            rec_l, rec_r = set(left),set(right)
            near['same_numerical_values'] += int(vl == vr)
            near['unique_values_removed'] += len(vl) - len(vr)
            near['repeat_writes_removed'] += len(left)-len(vl) - (len(right)-len(vr))
            if len(p.targets) >= 25:
                first = sorted(old.target_steps.values())[4] - sorted(new.target_steps.values())[4]
                near['gain_through_first_5'] += first
                near['gain_after_first_5'] += gain - first
            wins.append((k,gain,old.length,new.length,len(p.targets),len(rec_l-rec_r),len(rec_r-rec_l)))
        elif gain < 0:
            negative[k] = -gain
    return {'total':sum(r.length for _,r in candidate.values()),'wins':len(positive),'losses':len(negative),
            'ties':len(base)-len(positive)-len(negative),'exact_programs':exact,
            'gross_win':sum(positive.values()),'gross_loss':sum(negative.values()),'savings_by_size':dict(delta_by_count),
            'win_structure':dict(near),'win_hist':dict(sorted(Counter(positive.values()).items())),
            'top_wins':sorted(wins,key=lambda r:(-r[1],r[0]))[:10]}


def main():
    puzzles=read_puzzles(ROOT/'data/puzzles.csv')
    v9=load(puzzles,V9)
    control=sum(r.length for _,r in v9.values())
    banks={}
    for path in sorted(AUDIT.glob('*/submission.csv')):
        label=path.parent.name
        try:
            banks[label]=load(puzzles,path)
        except ValueError as error:
            print(label,str(error))
            continue
        print(label,json.dumps(summarize(puzzles,v9,banks[label]),ensure_ascii=False))
    print('V9',control)
    top=['sacuscreed-29','romanrozen-6','hanifnoerrofiq-10','nilanjansaha123-10','lightningv08-5','avazaku-3']
    for a,b in combinations([k for k in top if k in banks],2):
        x,y=banks[a],banks[b]
        vals_a,vals_b=[[src[k][1].length for k in v9] for src in (x,y)]
        print('pair',a,b,'same_length',sum(u==v for u,v in zip(vals_a,vals_b)),
              'same_program',sum(x[k][0]==y[k][0] for k in v9),'min_total',sum(map(min,vals_a,vals_b)))
    actual=[banks[k] for k in top if k in banks]
    print('top_union_min',sum(min(bank[k][1].length for bank in actual) for k in v9))
    best={k:min(bank[k][1].length for bank in [v9,*actual]) for k in v9}
    print('with_v9_union_min',sum(best.values()),'saved_cases',sum(best[k]<v9[k][1].length for k in v9))
    for a,b in [('hanifnoerrofiq-9','hanifnoerrofiq-10'),('sacuscreed-24','avazaku-3'),
                ('sacuscreed-24','sacuscreed-29'),('hanif-dataset','hanifnoerrofiq-10'),
                ('elias-dataset','b05204047elias-4'),('nilanjansaha123-9','nilanjansaha123-10')]:
        if a in banks and b in banks:
            print('provenance',a,b,json.dumps(summarize(puzzles,banks[a],banks[b])))
    recovered={k:v9[k][1].length-min(bank[k][1].length for bank in actual) for k in v9}
    print('V9_own_cheaper_rows',[(k,-n) for k,n in recovered.items() if n<0][:16])


if __name__ == '__main__':
    main()
