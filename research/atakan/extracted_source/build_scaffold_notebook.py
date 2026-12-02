"""Build a verified Kaggle notebook with separate public and local gains."""

import argparse
import hashlib
import json
from pathlib import Path

import nbformat as nb

from benchmark_scaffold_exchange import PUBLIC_SHA, V9_SHA
from build_global_notebook import DECODER
from build_opening_notebook import encode_programs, encode_source
from package_portfolio import checked_programs, digest
from santa_optimality import read_puzzles, write_improved_submission


ROOT=Path(__file__).resolve().parent
FRESH_SHA='3bb879c1c081abbf2ba9fe1774353131bd2a0a38b3dba1432949535ba2fc3871'
SOURCES=('elf_scaffold_exchange.cpp','elf_target_blocks.cpp','elf_shared_synthesis.cpp',
         'elf_congruence_generated.cpp','elf_window.cpp','santa_factor64.h','elf_global_schedule.cpp',
         'benchmark_scaffold_exchange.py','scaffold_lazy_extract.py','audit_notebook_programs.py',
         'audit_public_notebooks.py','global_recipes.py','package_portfolio.py','santa_optimality.py',
         'test_scaffold_exchange.py','build_scaffold_notebook.py')


VERIFY='''
puzzles = official_puzzles()
assert len(puzzles) == 1000
v9 = decode(V9_TAPE, V9_HASH)
public = v9 | decode(PUBLIC_TAPE, PUBLIC_HASH)
candidate = public | decode(EXCHANGE_TAPE, EXCHANGE_HASH)
for name,bank,score in [('V9',v9,V9_SCORE),('Public Merge V30',public,PUBLIC_SCORE),('Scaffold Exchange',candidate,EXCHANGE_SCORE)]:
    result = exact_score(puzzles, bank)
    actual = sum(r.length for r in result.values())
    assert actual == score, (name, actual, score)
    print(f'{name}: {actual:,}; {len(result):,} independently replayed programs')
assert all(len(candidate[k]) <= len(public[k]) <= len(v9[k]) for k in puzzles)
output = (Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path.cwd()) / 'submission.csv'
write_improved_submission(output, candidate, puzzles)
assert hashlib.sha256(output.read_bytes()).hexdigest() == SUBMISSION_SHA256
print(output)
'''


def build(experiments, release, notebook):
    puzzle_file=ROOT/'data/puzzles.csv'
    puzzles=read_puzzles(puzzle_file)
    v9_file=ROOT/'release/whole-program-v9/submission.csv'
    older_file=ROOT/'references/public-score-audit-20261119/sacuscreed-29/submission.csv'
    fresh_file=ROOT/'references/public-chase-refresh-20261119/sacuscreed-30/submission.csv'
    for path,expect in ((v9_file,V9_SHA),(older_file,PUBLIC_SHA),(fresh_file,FRESH_SHA)):
        if digest(path)!=expect:
            raise ValueError(f'Changed frozen input: {path}')
    v9,old,new=(checked_programs(path,puzzles) for path in (v9_file,older_file,fresh_file))
    stages=[sum(map(len,b.values())) for b in (v9,old,new)]
    if stages!=[141392,141363,141360] or any(len(new[k])>len(v9[k]) for k in puzzles):
        raise ValueError('Control totals or paired ordering differ')
    winner=dict(new)
    origin={}
    reports=[]
    for folder in experiments:
        meta=json.loads((folder/'verification.json').read_text(encoding='utf-8'))
        path=folder/'submission.csv'
        if (meta['preview'] or meta['cases']!=len(puzzles) or meta['submission_sha256']!=digest(path)
                or meta['v9_sha256']!=V9_SHA or meta['public_sha256']!=PUBLIC_SHA
                or meta['puzzles_sha256']!=digest(puzzle_file)):
            raise ValueError(f'Expected a full, auditable experiment: {folder}')
        report=checked_programs(path,puzzles)
        if meta['total']!=sum(map(len,report.values())) or any(len(report[k])>len(old[k]) for k in puzzles):
            raise ValueError('Bad run score')
        for k,code in report.items():
            if len(code)<len(old[k]) and len(code)<len(winner[k]):
                winner[k]=code
                origin[k]=[len(new[k]),len(code),folder.name,meta.get('origin',{}).get(k,['','','joint'])[2]]
        reports.append({'run':folder.name,'audit':meta})
    total=sum(map(len,winner.values()))
    if not origin or total>=stages[-1]:
        raise ValueError('No new own gain over the latest open baseline')
    release.mkdir(parents=True,exist_ok=False)
    sub=release/'submission.csv'
    write_improved_submission(sub,winner,puzzles)
    if checked_programs(sub,puzzles)!=winner:
        raise ValueError('Bad round-trip')
    hashes={name:digest(p) for name,p in (('puzzles',puzzle_file),('v9',v9_file),('public_v29',older_file),
                                            ('public_v30',fresh_file),('submission',sub))}
    record={'puzzles':len(puzzles),'v9':stages[0],'public_v29':stages[1],'public_v30':stages[2],'score':total,
            'public_gain_vs_v9':stages[0]-stages[2], 'own_gain_vs_public':stages[2]-total,
            'leader_score_at_start':131697,'strict_lead_target_at_start':131696,
            'sha256':hashes,'own_changes':dict(sorted(origin.items())),'runs':reports}
    (release/'verification.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    packed=f'SUBMISSION_SHA256={hashes["submission"]!r}\n'
    for tag,bank,keys in [('V9',v9,sorted(puzzles)),
                          ('PUBLIC',new,sorted(k for k in puzzles if new[k]!=v9[k])),('EXCHANGE',winner,sorted(origin))]:
        tape=encode_programs(bank,keys)
        packed+=f'{tag}_SCORE={sum(map(len,bank.values()))}\n{tag}_HASH={hashlib.sha256(tape).hexdigest()!r}\n'
        packed+=encode_source(tag+'_TAPE',tape)
    sources={n:(ROOT/n).read_text(encoding='utf-8') for n in SOURCES}
    check,rest=sources['santa_optimality.py'].split('# %% Exact search',1)
    export=rest[rest.index('def write_improved_submission'):]
    md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell
    title=f'''# Santa 2026 | Joint Recipes for Large Puzzles

## Complete scaffold exchange: {total:,} verified instructions

Same puzzle file, 1,000 exact replays. The public source update and the
algorithmic gain are intentionally reported separately.

| Stage | Instructions | Saved vs previous |
|---|---:|---:|
| V9 | {stages[0]:,} | — |
| Public Merge V30 | {stages[2]:,} | {stages[0]-stages[2]} (public input) |
| **Scaffold Exchange** | **{total:,}** | **{stages[2]-total} in {len(origin)} puzzles (new optimization)** |

The leaderboard leader was at 131,697 when the run began. This is a
verified incremental improvement, not a claim of beating that result.
'''
    method='''## Why cut all of a helper's consumers?

Changing one of two users of a shared value does not remove the cost of
producing it. We find groups of dependent writes, cut their existing
producers together, and price a replacement using the values that remain
reachable outside the cut. The reverse search intersects exact arithmetic
demands, including for helpers absent from the original program. It tries
short replacement scripts and multiple tied or near-tied traces. Different
values in an equally short tape can make a region easier to replace.

Only fully scheduled, shorter programs are kept. The offline search is
bounded; it does not certify optimality. Run all cells to reproduce the
submitted CSV and its digest, not to rerun the expensive offline search.
'''
    reference='''## Sources and attribution

- [Public Merge V30](https://www.kaggle.com/code/sacuscreed/public-merge?scriptVersionId=371191957), Apache 2.0, is the public baseline. Its V29 was the frozen search input; the final comparison uses V30. Upstream sources are attributed by Public Merge.
- Alternative contexts: [Hanif's licensed program dataset](https://www.kaggle.com/datasets/hanifnoerrofiq/santa-2026-elf-calculator-peephole-programs), [Best-of-Public](https://www.kaggle.com/code/nilanjansaha123/best-of-public-elf-optimizer), [Luna](https://www.kaggle.com/code/lightningv08/santa-2026-shared-intermediates-cuda-cofactors), [Cross-Trace MILP](https://www.kaggle.com/code/avazaku/elf-calc-cross-trace-milp-arithmetic-cuts) and our [V9 notebook](https://www.kaggle.com/code/atakanaldemir/santa-2026-joint-recipes-for-large-puzzles).
- The arithmetic beam primitive is adapted from [Tony Li](https://www.kaggle.com/code/tonylica/elf-calculator-with-register-reuse) and [konbu17](https://www.kaggle.com/code/konbu17/santa-2026-wider-dictionary-portfolio-163k). Source headers retain attribution and license; see [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0).
- [Official Santa 2026 puzzle data](https://www.kaggle.com/competitions/santa-2026/data).
'''
    nbfile=nb.v4.new_notebook(cells=[md(title),md(method),md(reference),code(check.strip()+'\n\n'+export.strip()),
        code(packed.strip()),code((DECODER+VERIFY).strip()),
        md('## Offline implementation and audit\n\nThe archive below contains the source, profiles, hashes and per-puzzle attribution.'),
        code((encode_source('SOURCE_BUNDLE',json.dumps(sources).encode())+encode_source('AUDIT',json.dumps(record).encode())+
              'files = json.loads(zlib.decompress(b85decode(SOURCE_BUNDLE)))\n'
              'audit = json.loads(zlib.decompress(b85decode(AUDIT)))\n'
              'print("Offline source files:", sorted(files))\n'
              'print("Separate public and local gains:", audit["public_gain_vs_v9"], audit["own_gain_vs_public"])').strip())],
        metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    nb.validate(nbfile)
    nb.write(nbfile,notebook)
    print(f'Verified {total:,}, public gain {record["public_gain_vs_v9"]}, own gain {record["own_gain_vs_public"]}, {notebook}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,action='append',required=True)
    p.add_argument('--release',type=Path,required=True)
    p.add_argument('--notebook',type=Path,required=True)
    a=p.parse_args()
    build(a.experiment,a.release,a.notebook)
