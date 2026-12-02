"""Cross-trace graph extraction with cycle constraints imposed only as needed."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

from audit_notebook_programs import AUDIT, ROOT, V9, values
from benchmark_scaffold_exchange import PUBLIC_SHA, V9_SHA, contexts
from global_recipes import build_pool, cp_model, required_recipes, schedule, trace_recipes
from package_portfolio import checked_programs, digest
from santa_optimality import read_puzzles, write_improved_submission


def cycles(seeds, targets, plan):
    state, path, at = {}, [], {}
    seen = set()
    result = []
    def visit(v):
        if v in seeds or state.get(v) == 2:
            return
        if state.get(v) == 1:
            ring = frozenset(path[at[v]:])
            if ring not in seen:
                result.append(ring)
                seen.add(ring)
            return
        state[v] = 1;at[v] = len(path);path.append(v)
        _, a, b = plan[v]
        visit(a);visit(b)
        path.pop();state[v] = 2
    for t in targets:
        visit(t)
    return result


def model_for(p, initial, options, cap):
    seeds = frozenset(p.start)
    model = cp_model.CpModel()
    live = {v: model.new_bool_var('live') for v in options}
    definitions = {}
    parents = defaultdict(list)
    for v, variants in options.items():
        used = []
        for op,a,b in variants:
            if a == v or b == v:
                continue
            recipe = (op,a,b)
            pick = definitions[v,recipe] = model.new_bool_var('recipe')
            used.append(pick)
            for x in {a,b}-seeds:
                model.add_implication(pick,live[x])
                parents[v,x].append(pick)
            model.add_hint(pick,int(initial.get(v)==recipe))
        model.add(sum(used)==live[v])
        model.add_hint(live[v],int(v in initial))
    for (a,b),idx in parents.items():
        if a<b and (b,a) in parents:
            model.add(sum(idx)+sum(parents[b,a])<=1)
    for v in set(p.targets)-seeds:
        model.add(live[v] == 1)
    total = sum(live.values())
    model.add(total < cap)
    model.minimize(total)
    return model, definitions


def optimize(p, programs, cap, seconds, rounds, enrich):
    base, options, _, helpers = build_pool(p, programs, enrich, False)
    model, definitions = model_for(p,base,options,cap)
    start = perf_counter()
    cuts = 0
    last = 'UNKNOWN'
    for turn in range(rounds):
        left = seconds-(perf_counter()-start)
        if left <= 0:
            break
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.linearization_level = 0
        solver.parameters.max_time_in_seconds = left
        stat = solver.solve(model)
        last = solver.status_name(stat)
        if stat not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            break
        plan = {v:recipe for (v,recipe),choice in definitions.items() if solver.boolean_value(choice)}
        rings=cycles(set(p.start),p.targets,plan)
        if not rings:
            return required_recipes(p.start,p.targets,plan),last,cuts,helpers
        for ring in rings:
            model.add(sum(definitions[v,plan[v]] for v in ring)<len(ring))
            cuts += 1
        last = 'CYCLE_LIMIT'
    return None,last,cuts,helpers


def shard(cases, programs, exe, seconds, rounds, enrich):
    ready = []
    classes = Counter()
    for p, bank in zip(cases, programs):
        graph, label, count, helpers = optimize(p,bank,len(bank[0]),seconds,rounds,enrich)
        classes.update({label:1,'cycle_cuts':count,'helper_values':helpers})
        if graph is not None:
            ready.append((p,len(bank[0]),graph))
    return (schedule(ready,exe,34) if ready else {}), classes


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--preview',type=int,default=0)
    cli.add_argument('--workers',type=int,default=14)
    cli.add_argument('--seconds',type=float,default=.55)
    cli.add_argument('--rounds',type=int,default=10)
    cli.add_argument('--enrich',action='store_true')
    cli.add_argument('--donors',type=int,default=3)
    cli.add_argument('--weak',action='store_true')
    args=cli.parse_args()
    csv_base=AUDIT/'sacuscreed-29/submission.csv'
    if digest(csv_base)!=PUBLIC_SHA or digest(V9)!=V9_SHA:
        raise ValueError('Unexpected baseline')
    official=ROOT/'data/puzzles.csv'
    p=read_puzzles(official)
    base=checked_programs(csv_base,p)
    v9=checked_programs(V9,p)
    names=('hanifnoerrofiq-10','nilanjansaha123-10','lightningv08-5','avazaku-3','sacuscreed-24')
    saved = [AUDIT/k/'submission.csv' for k in names]
    refs={k:checked_programs(path,p) for k,path in zip(names,saved)}
    weakest=checked_programs(AUDIT/'elias-dataset/submission.csv',p) if args.weak else None
    cases=sorted(p.values(),key=lambda x:(len(x.targets),max(x.targets).bit_length(),x.id))
    if args.preview:
        import hashlib
        n=len(cases)
        cases=[min(cases[i*n//args.preview:(i+1)*n//args.preview],key=lambda x:
                   hashlib.sha256(f'lazy-scaffold-v12:{x.id}'.encode()).digest()) for i in range(args.preview)]
    programs=[]
    for x in cases:
        k=x.id
        bank=[v for _,v in contexts(x,base[k],[('v9',v9[k]),*((n,refs[n][k]) for n in names)],args.donors,5)]
        if weakest and (len(bank)==1 or len(x.targets)<25):
            bank.append(weakest[k])
        programs.append(bank)
    exe=ROOT/'elf_global_pressure.exe'
    n=min(len(cases),4*args.workers)
    start=perf_counter()
    best={}; stats=Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(shard,cases[i::n],programs[i::n],exe,args.seconds,args.rounds,args.enrich) for i in range(n)]
        for i,job in enumerate(as_completed(jobs),1):
            found,counters=job.result()
            best.update(found);stats.update(counters)
            if i%max(1,n//4)==0 or i==n:
                print(f'{i}/{n} batches, {len(best)} accepted programs',flush=True)
    args.out.mkdir(parents=True,exist_ok=False)
    result=base|best
    dst=args.out/'submission.csv'
    write_improved_submission(dst,result,p)
    if checked_programs(dst,p)!=result:
        raise AssertionError('Round trip failed')
    meta={'cases':len(cases),'preview':bool(args.preview),'v9':sum(map(len,v9.values())),
          'public':sum(map(len,base.values())),'total':sum(map(len,result.values())),
          'gains':{k:len(base[k])-len(v) for k,v in sorted(best.items())},'style':'lazy-cycle-cuts',
          'options':{'seconds':args.seconds,'rounds':args.rounds,'enrich':args.enrich,'weak':args.weak},
          'context_sizes':dict(Counter(map(len,programs))), 'status':dict(stats),
          'public_sha256':PUBLIC_SHA,'v9_sha256':V9_SHA,'puzzles_sha256':digest(official),
          'submission_sha256':digest(dst),'compiler_sha256':digest(exe),
          'seconds':round(perf_counter()-start,2)}
    (args.out/'verification.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(meta),flush=True)


if __name__=='__main__':main()
