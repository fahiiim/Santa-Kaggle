"""Compare complete fan-out rewrites against two frozen, valid controls."""

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

from audit_notebook_programs import AUDIT, ROOT, V9, values
from package_portfolio import checked_programs, digest
from santa_optimality import read_puzzles, replay, write_improved_submission


PUBLIC_SHA = '1526626ec040659196fe81ed357af6708313e267f5ef7f8ae007962e7be906fe'
V9_SHA = '4da79b82b008c94831c8cd3d5f8f87f2d59e38c5f2339627f27f6b7945594f7d'
DONORS = ('hanifnoerrofiq-10', 'avazaku-3', 'nilanjansaha123-10', 'lightningv08-5')


def run_chunk(exe, profile, rows):
    body = []
    for tag, p, code in rows:
        body += [f'{tag} {p.limit} {len(p.start)} {len(p.targets)} {len(code)}',
                 ' '.join(map(str,p.start)), ' '.join(map(str,p.targets))]
        body.extend(f'{op} {a} {b} {d}' for op,a,b,d in code)
    call = subprocess.run([str(exe.resolve()), *profile], input='\n'.join(body)+'\n', text=True,
                          capture_output=True, timeout=700)
    if call.returncode:
        raise RuntimeError(call.stderr[-2000:])
    lines = iter(call.stdout.splitlines())
    answer = {}
    for tag, p, old in rows:
        name, length, *metrics = next(lines).split()
        if name != tag or len(metrics) != 4:
            raise ValueError('Unexpected scaffold output')
        code = []
        for _ in range(int(length)):
            op,a,b,d = next(lines).split()
            code.append([op,int(a),int(b),int(d)])
        if replay(p,code).length > len(old):
            raise AssertionError('Scaffold optimizer regressed')
        answer[tag] = (code, tuple(map(int,metrics)))
    if next(lines,None) is not None:
        raise ValueError('Unexpected extra scaffold output')
    return answer


def contexts(p, ref, alternatives, max_count, slack):
    pool = [('public',ref)]
    original = frozenset(values(p,ref))
    seen = {original}
    candidates = []
    for name, code in alternatives:
        if len(code)>len(ref)+slack or code==ref:
            continue
        shape = frozenset(values(p,code))
        if shape in seen:
            continue
        seen.add(shape)
        candidates.append((-len(shape^original),len(code),name,code))
    for _,_,name,code in sorted(candidates)[:max_count]:
        pool.append((name,code))
    return pool


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary',type=Path,default=ROOT/'elf_scaffold_exchange.exe')
    parser.add_argument('--profile',nargs=6,default=['28','0','4','88','2','1'])
    parser.add_argument('--out',type=Path, required=True)
    parser.add_argument('--preview',type=int,default=0)
    parser.add_argument('--sample',default='scaffold-holdout-v12')
    parser.add_argument('--donors',type=int,default=1)
    parser.add_argument('--slack',type=int,default=1)
    parser.add_argument('--workers',type=int,default=14)
    a=parser.parse_args()
    public=AUDIT/'sacuscreed-29/submission.csv'
    if digest(public)!=PUBLIC_SHA or digest(V9)!=V9_SHA:
        raise ValueError('A frozen baseline changed')
    source=ROOT/'data/puzzles.csv'
    p=read_puzzles(source)
    base=checked_programs(public,p)
    v9=checked_programs(V9,p)
    controls={name:checked_programs(AUDIT/name/'submission.csv',p) for name in DONORS} if a.donors else {}
    cases=sorted(p.values(),key=lambda q:(len(q.targets),max(q.targets).bit_length(),q.id))
    if a.preview:
        n=len(cases)
        cases=[min(cases[i*n//a.preview:(i+1)*n//a.preview],key=lambda q:
                   hashlib.sha256(f'{a.sample}:{q.id}'.encode()).digest()) for i in range(a.preview)]
    tasks=[]
    for case in cases:
        k=case.id
        refs=[('v9',v9[k])]+[(name,table[k]) for name,table in controls.items()]
        for name,program in contexts(case,base[k],refs,a.donors,a.slack):
            tasks.append((f'{k}:{name}',case,program))
    start=perf_counter()
    progress=min(a.workers*3,len(tasks))
    chosen=dict(base)
    origin={}
    stats=Counter()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(run_chunk,a.binary,a.profile,tasks[i::progress]) for i in range(progress)]
        for i,job in enumerate(as_completed(futures),1):
            for tag,(program,metrics) in job.result().items():
                key,name=tag.split(':',1)
                stats.update(dict(zip(('cuts','fast_wins','beam_wins','neutral'),metrics)))
                if len(program)<len(chosen[key]):
                    chosen[key]=program;origin[key]=name
            if i%max(1,progress//4)==0 or i==progress:
                print(f'{i}/{progress} shards, {sum(len(base[k])-len(chosen[k]) for k in origin)} own steps saved',flush=True)
    a.out.mkdir(parents=True,exist_ok=False)
    dst=a.out/'submission.csv'
    write_improved_submission(dst,chosen,p)
    if checked_programs(dst,p)!=chosen:
        raise AssertionError('Saved artifact failed independent replay')
    meta={'preview':bool(a.preview),'cases':len(cases),'contexts':len(tasks),'sample':a.sample,
          'compared_public_cases':sum(len(base[c.id]) for c in cases),
          'v9':sum(map(len,v9.values())),'public':sum(map(len,base.values())),
          'total':sum(map(len,chosen.values())),
          'origin':{k:[len(base[k]),len(chosen[k]),name] for k,name in sorted(origin.items())},
          'profile':a.profile,'donor_count':a.donors,'slack':a.slack,
          'v9_sha256':V9_SHA,'public_sha256':PUBLIC_SHA,'puzzles_sha256':digest(source),
          'binary_sha256':digest(a.binary),'submission_sha256':digest(dst),
          'statistics':dict(stats),'seconds':round(perf_counter()-start,2)}
    (a.out/'verification.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    with (a.out/'gain.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(('id','v9','public','ours','source_context'))
        w.writerows((c.id,len(v9[c.id]),len(base[c.id]),len(chosen[c.id]),origin.get(c.id,'')) for c in cases)
    print(json.dumps(meta),flush=True)


if __name__=='__main__':main()
