"""SPDX-License-Identifier: Apache-2.0
Reproduce the portfolio from public competition inputs without cached programs.
Run from the release directory after extracting source_bundle.zip.
"""
import argparse
from pathlib import Path
import subprocess

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--puzzles', required=True)
    p.add_argument('--outdir', default='reproduction')
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    base = out / 'baseline.csv'
    graph = out / 'graph.csv'
    greedy = out / 'greedy.csv'
    common = ['--puzzles', a.puzzles, '--workers', str(a.workers)]
    def run(args):
        subprocess.run(['python', *map(str, args)], check=True)
    run(['run_solver.py', *common, '--output', base, '--config', '3', '64', '.18', '0', '0'])
    run(['run_solver.py', *common, '--source', 'solver_v2.cpp', '--trace', base,
         '--output', graph, '--config', '3', '64', '.18', '0', '0', '32', '1'])
    run(['run_solver.py', *common, '--source', 'solver_v2.cpp', '--output', greedy,
         '--config', '3', '128', '.18', '0', '100', '32'])
    run(['merge_candidates.py', '--puzzles', a.puzzles, '--output', out/'submission.csv', base, graph, greedy])

if __name__ == '__main__':
    main()
