import json
import subprocess
import time
import pandas as pd
from collections import defaultdict
from ortools.sat.python import cp_model
from src.vm import ElfVM

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

def test_schedule_0020():
    pid = 'scored_0020'
    puzzles_df = pd.read_csv('data/puzzles.csv')
    p = puzzles_df[puzzles_df['id'] == pid].iloc[0]
    seeds = tuple(json.loads(p['starting_values']))
    goals = tuple(json.loads(p['targets']))
    limit = int(p['value_limit'])
    
    sota_df = pd.read_csv('submissions/submission_SOTA_best.csv')
    prog_sota = json.loads(sota_df[sota_df['id'] == pid].iloc[0]['program'])
    cap = len(prog_sota)
    
    def trace_recipes(seeds, prog):
        regs = list(seeds) + [0] * (48 - len(seeds))
        first = {}
        routes = defaultdict(set)
        for op, a, b, d in prog:
            va, vb = regs[a], regs[b]
            if op == '+': v = va + vb
            elif op == '-': v = va - vb
            elif op == '*': v = va * vb
            elif op == '/': v = va // vb
            regs[d] = v
            if v in seeds or v in (va, vb): continue
            if op in ('+', '*') and vb < va: va, vb = vb, va
            recipe = (op, va, vb)
            routes[v].add(recipe)
            first.setdefault(v, recipe)
        return first, routes
        
    all_routes = defaultdict(set)
    _, r1 = trace_recipes(seeds, prog_sota)
    for v, rset in r1.items(): all_routes[v].update(rset)
    
    exe_minpal = 'research/atakan/extracted_source/elf_congruence_minpal.exe'
    inp = f"{pid} {limit} {len(seeds)} {len(goals)}\n" + ' '.join(map(str, seeds)) + '\n' + ' '.join(map(str, goals)) + '\n'
    res = subprocess.run([exe_minpal, '12', '0.24', '48', '54', '20', '2', '1'], input=inp, text=True, capture_output=True)
    for l in res.stdout.strip().split('\n'):
        if l.startswith(pid):
            prog = json.loads(l[len(pid):].strip())
            _, r = trace_recipes(seeds, prog)
            for v, rset in r.items(): all_routes[v].update(rset)
            
    exe_synth = 'research/atakan/extracted_source/elf_shared_synthesis_minpal.exe'
    res = subprocess.run([exe_synth, '15', '5', '54', '2', '0', '0.18'], input=inp, text=True, capture_output=True)
    for l in res.stdout.strip().split('\n'):
        if l.startswith(pid):
            prog = json.loads(l[len(pid):].strip())
            _, r = trace_recipes(seeds, prog)
            for v, rset in r.items(): all_routes[v].update(rset)
            
    # Bridges
    all_known = sorted(all_routes.keys())
    seeds_set = set(seeds)
    for i in range(min(120, len(all_known))):
        for j in range(i, min(120, len(all_known))):
            a, b = all_known[i], all_known[j]
            for op in ['+', '-', '*']:
                if op == '+': v = a + b
                elif op == '-': v = b - a
                elif op == '*':
                    if a <= limit // b: v = a * b
                    else: continue
                if v in all_routes and v not in seeds_set:
                    all_routes[v].add((op, a, b))
                    
    # Model
    model = cp_model.CpModel()
    live = {v: model.new_bool_var(f'live_{v}') for v in all_routes}
    definitions = {}
    parents = defaultdict(list)
    
    for v, recipes in all_routes.items():
        used = []
        for recipe in recipes:
            op, a, b = recipe
            if a == v or b == v: continue
            pick = model.new_bool_var(f'rec_{v}')
            definitions[v, recipe] = pick
            used.append(pick)
            for x in {a, b} - seeds_set:
                if x in live:
                    model.add_implication(pick, live[x])
                    parents[v, x].append(pick)
                else:
                    model.add(pick == 0)
        model.add(sum(used) == live[v])
        
    for (a, b), idx in list(parents.items()):
        if a < b and (b, a) in parents:
            model.add(sum(idx) + sum(parents[b, a]) <= 1)
            
    for g in goals:
        if g not in seeds_set and g in live:
            model.add(live[g] == 1)
            
    total = sum(live.values())
    model.minimize(total)
    
    # Lazy cycle cut loop
    def find_cycles(plan):
        state, path, at = {}, [], {}
        seen = set()
        result = []
        def visit(v):
            if v in seeds_set or state.get(v) == 2: return
            if state.get(v) == 1:
                ring = frozenset(path[at[v]:])
                if ring not in seen:
                    result.append(ring)
                    seen.add(ring)
                return
            state[v] = 1; at[v] = len(path); path.append(v)
            if v in plan:
                _, a, b = plan[v]
                visit(a); visit(b)
            path.pop(); state[v] = 2
        for t in goals:
            visit(t)
        return result

    for round_num in range(15):
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 4
        solver.parameters.max_time_in_seconds = 5.0
        status = solver.solve(model)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            print("CP-SAT no feasible solution:", solver.status_name(status))
            return
        
        plan = {v: recipe for (v, recipe), var in definitions.items() if solver.boolean_value(var)}
        rings = find_cycles(plan)
        if not rings:
            print(f"Acyclic solution found at round {round_num}! Objective: {int(solver.objective_value)}")
            break
        print(f"Round {round_num}: Found {len(rings)} cycle(s), adding cuts...")
        for ring in rings:
            model.add(sum(definitions[v, plan[v]] for v in ring) < len(ring))
    else:
        print("Cycle cut limit reached.")
        return
        
    obj = int(solver.objective_value)
    print(f"Final Acyclic DAG obj: {obj} vs cap: {cap}")
    
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        obj = int(solver.objective_value)
        print(f"CP-SAT obj: {obj} vs cap: {cap}")
        
        # Extract chosen definitions
        chosen = {}
        for (v, recipe), var in definitions.items():
            if solver.boolean_value(var):
                chosen[v] = recipe
                
        # Recursive DFS to collect needed definitions
        needed = {}
        visiting = set()
        def visit(val):
            if val in seeds_set or val in needed: return
            if val in visiting:
                raise ValueError(f"Cycle at {val}")
            visiting.add(val)
            op, a, b = chosen[val]
            visit(a)
            visit(b)
            visiting.remove(val)
            needed[val] = (op, a, b)
            
        for g in goals:
            visit(g)
            
        print(f"Needed DAG nodes: {len(needed)}")
        
        # Pass to elf_global_schedule.exe
        schedule_exe = 'research/atakan/extracted_source/elf_global_schedule.exe'
        sched_inp = f"{pid} {limit} {len(seeds)} {len(goals)} {len(needed)} {cap}\n"
        sched_inp += ' '.join(map(str, seeds)) + '\n'
        sched_inp += ' '.join(map(str, goals)) + '\n'
        for val, (op, a, b) in needed.items():
            sched_inp += f"{val} {op} {a} {b}\n"
            
        res = subprocess.run([schedule_exe, '30'], input=sched_inp, text=True, capture_output=True)
        lines = res.stdout.strip().split('\n')
        if lines and len(lines[0].split()) == 2:
            key, sched_len = lines[0].split()
            sched_len = int(sched_len)
            print(f"Schedule result: {key} length = {sched_len} (cap was {cap})")
            if sched_len < cap and len(lines) == sched_len + 1:
                new_prog = []
                for l in lines[1:]:
                    toks = l.split()
                    new_prog.append([toks[0], int(toks[1]), int(toks[2]), int(toks[3])])
                vm = ElfVM(value_limit=limit)
                ver = vm.run_program(seeds, new_prog, set(goals))
                print(f"VM verification: success={ver['success']}, steps={ver['steps']}")
                if ver['success']:
                    print("*** SUCCESS! 1 STEP SAVED ON scored_0020! ***")
        else:
            print("Scheduler output:", res.stdout[:200], "stderr:", res.stderr[:200])

if __name__ == '__main__':
    test_schedule_0020()
