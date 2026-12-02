"""Joint recipe selection and register-aware verification for large Santa puzzles."""

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

from package_portfolio import checked_programs, digest
from santa_optimality import check_cell, read_programs, read_puzzles, replay, write_improved_submission


PROJECT_DEPS = Path(__file__).resolve().parent / ".solverdeps"
if PROJECT_DEPS.is_dir():
    sys.path.insert(0, str(PROJECT_DEPS))
from ortools.sat.python import cp_model


def value_of(op, a, b):
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    return a // b if a % b == 0 else 0


def trace_recipes(puzzle, program):
    bank = list(puzzle.start) + [0] * (puzzle.registers - len(puzzle.start))
    seeds = set(puzzle.start)
    first = {}
    routes = defaultdict(set)
    for op, a, b, destination in program:
        left, right = bank[a], bank[b]
        value = value_of(op, left, right)
        bank[destination] = value
        if value in seeds or value in (left, right):
            continue
        if op in ("+", "*") and right < left:
            left, right = right, left
        recipe = (op, left, right)
        routes[value].add(recipe)
        first.setdefault(value, recipe)
    return first, routes


def required_recipes(seeds, targets, definitions):
    visiting = set()
    collected = {}
    seeds = set(seeds)

    def visit(value):
        if value in seeds or value in collected:
            return
        if value in visiting:
            raise ValueError(f"Recipe cycle at {value}")
        visiting.add(value)
        op, a, b = definitions[value]
        visit(a)
        visit(b)
        collected[value] = (op, a, b)
        visiting.remove(value)

    for target in targets:
        visit(target)
    return collected


def cycle_components(routes, seeds):
    """Rank constraints are needed only inside a cyclic dependency component."""
    number, low, assigned = {}, {}, {}
    stack, active = [], set()
    sizes = []

    def dfs(v):
        number[v] = low[v] = len(number)
        stack.append(v)
        active.add(v)
        neighbors = {x for _, a, b in routes[v] for x in (a, b)} - seeds
        for w in sorted(neighbors):
            if w not in number:
                dfs(w)
                low[v] = min(low[v], low[w])
            elif w in active:
                low[v] = min(low[v], number[w])
        if low[v] == number[v]:
            size = 0
            while stack:
                w = stack.pop()
                active.remove(w)
                assigned[w] = len(sizes)
                size += 1
                if w == v:
                    break
            sizes.append(size)

    for v in routes:
        if v not in number:
            dfs(v)
    return assigned, sizes


def acyclic_pool(incumbent, routes, seeds, ranks, preference=0):
    """Keep many alternative witnesses in a single globally acyclic pool.

    Each directed edge goes from a value to its operand. Transitive bitsets
    allow cycle checks before CP-SAT, so the model needs no order variables.
    """
    keys = list(routes)
    ids = {v: i for i, v in enumerate(keys)}
    bits = [1 << i for i in range(len(keys))]
    parents, users = [0] * len(keys), [0] * len(keys)
    accepted = {v: [] for v in keys}

    def add(v, recipe):
        vi = ids[v]
        group = [ids[a] for a in set(recipe[1:]) - seeds]
        upstream = 0
        for ai in group:
            upstream |= bits[ai] | parents[ai]
        if upstream & bits[vi]:
            return False
        new = upstream & ~parents[vi]
        related = users[vi] | bits[vi]
        while new:
            bit = new & -new
            index = bit.bit_length() - 1
            users[index] |= related
            new ^= bit
        while related:
            bit = related & -related
            index = bit.bit_length() - 1
            parents[index] |= upstream
            related ^= bit
        accepted[v].append(recipe)
        return True

    for v, recipe in incumbent.items():
        if not add(v, recipe):
            raise ValueError("An incumbent witness cannot form a cycle")
    candidates = []
    for value, alternatives in routes.items():
        for number, recipe in enumerate(alternatives):
            if incumbent.get(value) == recipe:
                continue
            _, a, b = recipe
            maturity = max(ranks[a], ranks[b])
            extra = int(a not in incumbent and a not in seeds) + int(b not in incumbent and b not in seeds)
            if preference == 0:
                score = (maturity - ranks[value], extra, number, value, recipe)
            else:
                score = (number, extra, maturity - ranks[value], value, recipe)
            candidates.append((score, value, recipe))
    for _, value, recipe in sorted(candidates):
        add(value, recipe)
    return accepted


def algebraic_links(a, b):
    yield a + b, ("+", a, b)
    yield a * b, ("*", a, b)
    if b > a:
        yield b - a, ("-", b, a)
    if b % a == 0:
        yield b // a, ("/", b, a)


def complements(target, b, limit):
    if target > b:
        yield target - b, "+", True
    if target + b <= limit:
        yield target + b, "-", True
    if b > target:
        yield b - target, "-", False
    if target % b == 0:
        yield target // b, "*", True
    if target <= limit // b:
        yield target * b, "/", True
    if b % target == 0:
        yield b // target, "/", False


def build_pool(puzzle, programs, enrich, deep=False):
    seeds = set(puzzle.start)
    first, _ = trace_recipes(puzzle, programs[0])
    incumbent = required_recipes(seeds, puzzle.targets, first)
    routes = defaultdict(set)
    ranks = {seed: 0.0 for seed in seeds}
    for program in programs:
        defs, alternatives = trace_recipes(puzzle, program)
        required = required_recipes(seeds, puzzle.targets, defs)
        size = len(required) + 1
        for i, value in enumerate(required, start=1):
            # Include all witnessed legal alternatives among live values.
            ranks[value] = min(ranks.get(value, 1.0), i / size)
            for op, a, b in alternatives[value]:
                if (a in required or a in seeds) and (b in required or b in seeds):
                    routes[value].add((op, a, b))
    for key, recipe in incumbent.items():
        routes[key].add(recipe)

    helpers_added = 0
    if enrich:
        existing = sorted(set(routes) | seeds)
        in_pool = set(existing)
        extras = defaultdict(list)
        # Keep latent helpers only if another group of values can reuse them.
        basis = sorted(existing, key=lambda x: (ranks[x], x))[:(360 if deep else 170)]
        basis.sort()
        for i, a in enumerate(basis):
            for b in basis[i:]:
                for value, recipe in algebraic_links(a, b):
                    if value in seeds or value in (a, b) or value > puzzle.limit:
                        continue
                    if value in in_pool:
                        routes[value].add(recipe)
                    elif len(extras[value]) < 4:
                        extras[value].append(recipe)
        activity = Counter(value for _, a, b in incumbent.values() for value in {a, b})
        targets = set(puzzle.targets)
        focus = sorted(incumbent, key=lambda v: (v not in targets, -activity[v], -v.bit_length()))
        if not deep:
            focus = focus[:55]
        removable = {}
        for value, (_, a, b) in incumbent.items():
            removable[value] = set()
            for x in {a, b}:
                if x in incumbent and x not in targets and activity[x] == 1:
                    removable[value].add(x)
                    removable[value].update(removable[x])
        candidates = defaultdict(dict)
        for value in focus:
            for other in basis:
                if other == value:
                    continue
                for helper, op, first_arg in complements(value, other, puzzle.limit):
                    if helper in (value, other) or helper not in extras:
                        continue
                    recipe = (op, helper, other) if first_arg else (op, other, helper)
                    candidates[helper].setdefault(value, recipe)
        def helper_priority(key):
            links = candidates[key]
            early = min(max(ranks[a], ranks[b]) for _, a, b in extras[key])
            hits = sum(v in targets for v in links)
            if not deep:
                return (-len(links), -hits, early, key)
            # A one-target helper is also valuable if it can replace a long
            # exclusive subtree. Prefer witnesses that don't reuse that subtree.
            benefits = []
            for value, (_, a, b) in links.items():
                other = b if a == key else a
                best = max(len(removable[value] - {other, x, y})
                           for _, x, y in extras[key] if value not in (x, y)) if any(
                    value not in (x, y) for _, x, y in extras[key]) else -1
                if best >= 0:
                    benefits.append(best)
            expected = sum(benefits) - 1
            return (-expected, -len(benefits), -hits, early, key)

        eligible = [value for value, links in candidates.items() if len(links) >= 2 or deep]
        eligible.sort(key=helper_priority)
        for h in eligible[:(96 if deep else 24)]:
            routes[h].update(extras[h])
            ranks[h] = min(max(ranks[a], ranks[b]) for _, a, b in extras[h]) + 0.005
            for value, recipe in candidates[h].items():
                routes[value].add(recipe)
            helpers_added += 1

    capped = {}
    for value, options in routes.items():
        # Keep the incumbent witness and prioritize existing, early operands.
        sorted_options = sorted(options, key=lambda r: (
            r != incumbent.get(value),
            max(ranks[r[1]], ranks[r[2]]) >= ranks[value],
            max(ranks[r[1]], ranks[r[2]]), r,
        ))
        capped[value] = sorted_options[:(20 if deep else 12)]
    return incumbent, capped, ranks, helpers_added


def select_graph(puzzle, programs, seconds, enrich, ordered, deep=False, dag=0):
    incumbent, routes, ranks, helpers_added = build_pool(puzzle, programs, enrich, deep)
    seeds = set(puzzle.start)
    if dag:
        routes = acyclic_pool(incumbent, routes, seeds, ranks, dag - 1)
    minimize = cp_model.CpModel()
    live = {value: minimize.new_bool_var(f"v{index}") for index, value in enumerate(routes)}
    needs_rank = not ordered and not dag
    components, sizes = cycle_components(routes, seeds) if needs_rank else ({}, [])
    rank = {value: minimize.new_int_var(1, sizes[components[value]], f"d{index}")
            for index, value in enumerate(routes) if needs_rank and sizes[components[value]] > 1}

    # The ordered control is faster. The flexible model is allowed to use
    # inverse arithmetic, and enforces a topological rank per chosen recipe.
    preferred = dict.fromkeys(seeds, 0)
    preferred.update({value: i + 1 for i, value in enumerate(incumbent)})
    for value in sorted(routes, key=lambda v: (ranks[v], v)):
        if value not in preferred:
            preferred[value] = len(preferred)
    hints, hint_count = {}, Counter()
    for value in incumbent:
        if value in rank:
            hint_count[components[value]] += 1
            hints[value] = hint_count[components[value]]
    chosen = {}
    for value, options in routes.items():
        contenders = []
        for op, a, b in options:
            if ordered and max(preferred[a], preferred[b]) >= preferred[value]:
                if (op, a, b) != incumbent.get(value):
                    continue
            variable = minimize.new_bool_var("")
            contenders.append(variable)
            chosen[variable.index] = (value, (op, a, b), variable)
            for source in {a, b} - seeds:
                minimize.add_implication(variable, live[source])
                if needs_rank and components[value] == components[source]:
                    minimize.add(rank[value] >= rank[source] + 1).only_enforce_if(variable)
            minimize.add_hint(variable, int((op, a, b) == incumbent.get(value)))
        minimize.add(sum(contenders) == live[value])
        minimize.add_hint(live[value], int(value in incumbent))
        if value in rank:
            minimize.add_hint(rank[value], hints.get(value, 1))
    for target in set(puzzle.targets) - seeds:
        minimize.add(live[target] == 1)
    cost = sum(live.values())
    minimize.add(cost <= len(incumbent))
    minimize.minimize(cost)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.random_seed = 73
    result = solver.solve(minimize)
    if result not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {}, solver.status_name(result), len(incumbent), helpers_added
    solution = {value: recipe for value, recipe, var in chosen.values() if solver.boolean_value(var)}
    needed = required_recipes(seeds, puzzle.targets, solution)
    return needed, solver.status_name(result), len(incumbent), helpers_added


def schedule(block, executable, attempts):
    records = []
    for puzzle, cap, definitions in block:
        records.append(f"{puzzle.id} {puzzle.limit} {len(puzzle.start)} {len(puzzle.targets)} "
                       f"{len(definitions)} {cap}")
        records.append(" ".join(map(str, puzzle.start)))
        records.append(" ".join(map(str, puzzle.targets)))
        records.extend(f"{value} {op} {a} {b}" for value, (op, a, b) in definitions.items())
    completed = subprocess.run([str(executable.resolve()), str(attempts)],
                               input="\n".join(records) + "\n", check=True,
                               capture_output=True, text=True, timeout=180)
    lines = iter(completed.stdout.splitlines())
    outputs = {}
    for puzzle, cap, _ in block:
        key, length = next(lines).split()
        if key != puzzle.id:
            raise ValueError("Register compiler returned an unexpected ID")
        if int(length) == 0:
            continue
        program = []
        for _ in range(int(length)):
            op, a, b, d = next(lines).split()
            program.append([op, int(a), int(b), int(d)])
        if replay(puzzle, program).length >= cap:
            raise ValueError(f"Expected a strictly shorter program for {key}")
        outputs[key] = program
    return outputs


def solve_shard(puzzles, data, executable, seconds, enrich, ordered, attempts, deep=False, dag=0):
    stats = {}
    block = []
    for puzzle, programs in zip(puzzles, data):
        graph, status, inherited_work, helpers = select_graph(puzzle, programs, seconds, enrich, ordered, deep, dag)
        stats[puzzle.id] = (status, inherited_work, len(graph), helpers)
        if graph and len(graph) < len(programs[0]):
            block.append((puzzle, len(programs[0]), graph))
    return stats, schedule(block, executable, attempts) if block else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=[], action="append")
    parser.add_argument("--partial-source", type=Path, default=[], action="append",
                        help="A validated CSV covering a subset of the puzzle IDs.")
    parser.add_argument("--binary", type=Path, default=Path("elf_global_schedule.exe"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--preview", type=int, default=0)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seconds", type=float, default=0.55)
    parser.add_argument("--attempts", type=int, default=24)
    parser.add_argument("--enrich", action="store_true")
    parser.add_argument("--ordered", action="store_true")
    parser.add_argument("--deep", action="store_true")
    parser.add_argument("--dag", type=int, choices=[0, 1, 2], default=0)
    args = parser.parse_args()
    if bool(args.out) == bool(args.preview):
        parser.error("Choose exactly one of --out or --preview")
    if not (args.source or args.partial_source):
        parser.error("Supply at least one alternative source")
    game = Path("data/puzzles.csv")
    puzzles = read_puzzles(game)
    if len(puzzles) != 1000:
        raise ValueError("Expected the official 1,000 scored puzzles")
    full_paths = [args.baseline, *args.source]
    paths = [*full_paths, *args.partial_source]
    inputs = [checked_programs(file, puzzles) for file in full_paths]
    for file in args.partial_source:
        cells = read_programs(file, puzzles)
        inputs.append({k: check_cell(puzzles[k], v)[0] for k, v in cells.items()})
    keys = sorted(puzzles)
    best_public = {k: min((i for i, data in enumerate(inputs) if k in data),
                          key=lambda i: len(inputs[i][k])) for k in keys}
    chosen = {k: inputs[best_public[k]][k] for k in keys}
    cases = [puzzles[k] for k in keys if len(puzzles[k].targets) >= 25]
    if args.preview:
        cases = [cases[i * len(cases) // args.preview] for i in range(args.preview)]
    start = perf_counter()

    def libraries(puzzle):
        key = puzzle.id
        primary = chosen[key]
        options = [primary]
        for catalog in inputs:
            if key not in catalog:
                continue
            code = catalog[key]
            if code not in options:
                options.append(code)
        return options

    complete, audit = {}, {}
    source_data = [libraries(puzzle) for puzzle in cases]
    shards = min(args.workers * 4, len(cases))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(solve_shard, cases[i::shards], source_data[i::shards], args.binary, args.seconds,
                             args.enrich or args.deep, args.ordered, args.attempts, args.deep, args.dag)
                 for i in range(shards)]
        for i, task in enumerate(tasks, 1):
            stats, wins = task.result()
            audit.update(stats)
            complete.update(wins)
            if i % max(1, shards // 4) == 0:
                print(f"Shards {i}/{shards}, accepted shorter schedules {len(complete)}", flush=True)
    old_score = sum(map(len, inputs[0].values()))
    pooled = sum(map(len, chosen.values()))
    saved = sum(len(chosen[key]) - len(code) for key, code in complete.items())
    for key, program in complete.items():
        chosen[key] = program
    total = sum(map(len, chosen.values()))
    assert total == pooled - saved
    stats = {
        "puzzles": len(puzzles), "modeled_large_puzzles": len(cases),
        "baseline_total": old_score, "merge_only_total": pooled, "total": total,
        "joint_model_savings": saved, "joint_model_improvements": len(complete),
        "joint_model_status": dict(Counter(row[0] for row in audit.values())),
        "modeled_helpers_mean": mean(row[3] for row in audit.values()),
        "preview_only": bool(args.preview), "ordered_pool": args.ordered,
        "enriched_pool": args.enrich or args.deep, "deep_pool": args.deep, "dag_profile": args.dag,
        "seconds": round(perf_counter() - start, 2), "solver_seconds_per_case": args.seconds,
        "puzzles_sha256": digest(game), "optimizer_sha256": digest(args.binary),
        "sources": [{"file": path.as_posix(), "sha256": digest(path)} for path in paths],
    }
    print(json.dumps(stats), flush=True)
    if not args.out:
        return
    args.out.mkdir(parents=True, exist_ok=False)
    submission = args.out / "submission.csv"
    write_improved_submission(submission, chosen, puzzles)
    if checked_programs(submission, puzzles) != chosen:
        raise AssertionError("The written program bank differs from the checked program bank")
    with (args.out / "provenance.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "our_previous", "pooled", "final", "origin", "optimizer_gain", "sat_status"])
        for k in keys:
            origin = paths[best_public[k]].parent.name
            steps = len(inputs[best_public[k]][k])
            writer.writerow([k, len(inputs[0][k]), steps, len(chosen[k]),
                             "joint_cpsat_from:" + origin if k in complete else origin,
                             steps - len(chosen[k]), audit.get(k, ("skipped",))[0]])
    stats["submission_sha256"] = digest(submission)
    (args.out / "verification.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
