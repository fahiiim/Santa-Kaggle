# ===== search/replay.py =====
import csv
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_puzzles(path):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    puzzles = {r["id"]: (tuple(json.loads(r["starting_values"])),
                         tuple(json.loads(r["targets"])), int(r["value_limit"]))
               for r in rows if int(r["registers"]) == 48}
    if len(rows) != 1000 or set(puzzles) != {f"scored_{i:04}" for i in range(1, 1001)}:
        raise ValueError("Incorrect scored puzzle IDs or register count")
    return puzzles


def replay(puzzle, program):
    starts, targets, limit = puzzle
    regs = list(starts) + [None] * (48 - len(starts))
    seen = set(starts)
    if type(program) is not list or len(program) > 4096:
        raise ValueError("Invalid program length or type")
    for step, ins in enumerate(program):
        if type(ins) is not list or len(ins) != 4:
            raise ValueError(f"Malformed instruction at {step}")
        op, i, j, d = ins
        if any(type(x) is not int or not 0 <= x < 48 for x in (i, j, d)):
            raise ValueError(f"Invalid register at {step}")
        a, b = regs[i], regs[j]
        if a is None or b is None:
            raise ValueError(f"Undefined operand at {step}")
        if op == "+": result = a + b
        elif op == "-": result = a - b
        elif op == "*": result = a * b
        elif op == "/" and a % b == 0: result = a // b
        else: raise ValueError(f"Invalid operation at {step}")
        if not 1 <= result <= limit:
            raise ValueError(f"Value outside puzzle range at {step}")
        regs[d] = result
        seen.add(result)
    if not set(targets) <= seen:
        raise ValueError("Missing targets")
    return len(program)


def read_verified(path, puzzles):
    programs = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["id", "program"]:
            raise ValueError("Expected exactly id,program")
        for row in reader:
            pid, cell = row["id"], row["program"]
            if len(row) != 2 or pid in programs or pid not in puzzles or len(cell.encode("utf-8")) > 131072:
                raise ValueError(f"Invalid row {pid}")
            program = json.loads(cell)
            replay(puzzles[pid], program)
            programs[pid] = program
    if programs.keys() != puzzles.keys():
        raise ValueError("Incomplete puzzle coverage")
    return programs


def write_programs(path, programs):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "program"])
        for pid, program in sorted(programs.items()):
            writer.writerow((pid, json.dumps(program, separators=(",", ":"))))


# ===== search/graphs.py =====
from collections import Counter, defaultdict, deque


def arithmetic(op, a, b):
    if op == "+": return a + b
    if op == "-": return a - b
    if op == "*": return a * b
    return a // b


def to_graph(starts, program):
    registers = list(starts) + [None] * (48 - len(starts))
    recipes = {}
    initial = set(starts)
    for op, i, j, d in program:
        a, b = registers[i], registers[j]
        value = arithmetic(op, a, b)
        if value not in initial:
            recipes.setdefault(value, (op, a, b))
        registers[d] = value
    return recipes


def schedule(starts, targets, recipes, hints=()):
    done = set(starts)
    active = set()
    order = []

    def visit(x):
        if x in done:
            return
        if x in active:
            raise ValueError("Cyclic recipe")
        active.add(x)
        _, a, b = recipes[x]
        visit(a)
        visit(b)
        active.remove(x)
        done.add(x)
        order.append(x)

    for v in targets:
        visit(v)
    if hints:
        needed = done
        done = set(starts)
        order = []
        for v in hints:
            if v in needed:
                visit(v)
        for v in targets:
            visit(v)
    return order


def allocate(starts, targets, recipes, order):
    """Emit in the chosen order and rebuild a spilled value on demand."""
    uses = defaultdict(deque)
    for step, value in enumerate(order):
        _, a, b = recipes[value]
        for arg in {a, b}:
            uses[arg].append(step)
    slots = list(starts) + [None] * (48 - len(starts))
    live = {v: i for i, v in enumerate(starts)}
    pending_targets = set(targets).difference(starts)
    initial = set(starts)
    program = []

    def emit(value, protected):
        if value in live:
            return live[value]
        op, a, b = recipes[value]
        i = emit(a, protected)
        j = emit(b, protected | {i})
        # Both source operands may be overwritten after they are read.
        dest = None
        farthest = -1
        for k, old in enumerate(slots):
            if k in protected or (old in initial and uses[old]):
                continue
            if old is None or (not uses[old] and old not in initial):
                dest = k
                break
            # Preserve initial seeds even past their last direct use. A spilled
            # descendant may need to be reconstructed from them later.
            if old not in initial and uses[old][0] > farthest:
                dest, farthest = k, uses[old][0]
        if dest is None:
            raise OverflowError("No writable register")
        live.pop(slots[dest], None)
        slots[dest] = value
        live[value] = dest
        program.append([op, i, j, dest])
        pending_targets.discard(value)
        return dest

    for step, v in enumerate(order):
        _, a, b = recipes[v]
        # Consume after emission so recursion cannot treat a needed value as dead.
        emit(v, set())
        for arg in {a, b}:
            uses[arg].popleft()
    if pending_targets:
        raise ValueError("Missing target in schedule")
    return program


def cut_jobs(starts, targets, recipes, order, max_leaves=176):
    """Find each root's exclusively owned ancestors and independent survivors."""
    index = {v: i for i, v in enumerate(order)}
    refs = Counter(targets)
    parents = {}
    ancestors = {v: 0 for v in starts}
    for v in order:
        _, a, b = recipes[v]
        parents[v] = {a, b}
        refs.update(parents[v])
        ancestors[v] = ancestors[a] | ancestors[b] | (1 << index[v])
    jobs = []
    for v in order:
        lost = Counter()
        removed = {v}
        stack = [v]
        while stack:
            for u in parents[stack.pop()]:
                lost[u] += 1
                if u in parents and lost[u] == refs[u]:
                    removed.add(u)
                    stack.append(u)
        if len(removed) < 2:
            continue
        bit = 1 << index[v]
        survivors = [u for u in order if u not in removed and not (ancestors[u] & bit)]
        if len(survivors) > max_leaves - len(starts):
            survivors.sort(key=lambda u: (abs(index[u] - index[v]), index[u]))
            survivors = survivors[:max_leaves - len(starts)]
        leaves = sorted(set(starts).union(survivors))
        jobs.append((v, leaves, len(removed)))
    return jobs


# ===== search/optimizer.py =====
import numpy as np
import cupy as cp
from itertools import groupby


class BridgeSearch:
    def __init__(self, source):
        module = cp.RawModule(code=source, options=("--std=c++14",))
        self.build = module.get_function("build")
        self.join = module.get_function("join")
        self.backward = module.get_function("backward")
        self.fork = module.get_function("fork_search")

    def find(self, jobs, limit):
        """Return the shortest balanced expression found for each cut."""
        answer = {}
        # Group similar dictionaries to keep both memory and empty probes small.
        priority = lambda job: min(job[2], 5)
        ordered = sorted(jobs, key=lambda job: (priority(job), len(job[1])))
        batches = []
        for _, section in groupby(ordered, key=priority):
            section = list(section)
            batches.extend(section[k:k+24] for k in range(0, len(section), 24))
        for group in batches:
            width = max(len(leaves) for _, leaves, _ in group)
            rows = len(group)
            capacity = 1 << (5 * width * width + width).bit_length()
            leaves = np.zeros((rows, width), dtype=np.uint64)
            for j, (_, vals, _) in enumerate(group):
                leaves[j, :len(vals)] = vals
            sizes = cp.asarray([len(job[1]) for job in group], dtype=cp.int32)
            device_leaves = cp.asarray(leaves)
            goals = cp.asarray([job[0] for job in group], dtype=cp.uint64)
            keys = cp.zeros((rows, capacity), dtype=cp.uint64)
            codes = cp.full((rows, capacity), 0xffffffff, dtype=cp.uint32)
            best = cp.full(rows, 0xffffffffffffffff, dtype=cp.uint64)
            args = (np.uint64(limit), keys, codes, np.uint32(capacity))
            self.build(((width*width+127)//128, rows), (128,),
                       (device_leaves, sizes, np.int32(width), *args))
            self.join(((capacity+127)//128, rows), (128,),
                      (goals, keys, codes, np.uint32(capacity), np.uint64(limit), best))
            serial = cp.full_like(best, 0xffffffffffffffff)
            forked = cp.full_like(best, 0xffffffffffffffff)
            if group[0][2] >= 4:
                extra = 12 if group[0][2] >= 5 else 0
                self.backward(((width*width*(extra+1)+127)//128,rows), (128,),
                              (goals, device_leaves, sizes, np.int32(width), keys, codes,
                               np.uint32(capacity), np.uint64(limit), serial, np.int32(extra)))
            if group[0][2] >= 5:
                count = min(width, 48)
                self.fork(((capacity+127)//128,rows,count), (128,),
                          (goals, device_leaves, sizes, np.int32(width), keys, codes,
                           np.uint32(capacity), np.uint64(limit), np.int32(count), forked))
            for packed, chain, fork, (goal, vals, removable) in zip(
                    best.get().tolist(), serial.get().tolist(), forked.get().tolist(), group):
                cost = min(packed >> 42, chain >> 52, fork >> 52)
                if cost >= removable:
                    continue
                edits = {}

                def unpack(code):
                    if code < 256:
                        return vals[code]
                    pair, op = divmod(code-256, 4)
                    i, j = divmod(pair, 256)
                    recipe = ("+-*/"[op], vals[i], vals[j])
                    val = arithmetic(*recipe)
                    edits[val] = recipe
                    return val

                def combine(mode, base, known):
                    op = "+--*//"[mode]
                    return (op, known, base) if mode in (2, 5) else (op, base, known)

                if packed >> 42 == cost:
                    a = unpack((packed >> 19) & 0x7ffff)
                    b = unpack(packed & 0x7ffff)
                    recipe = ("+-*/"[(packed >> 38) & 3], a, b)
                elif chain >> 52 == cost:
                    base = unpack(chain & 0x7ffff)
                    outer = unpack((chain >> 27) & 0x7ffff)
                    inner = combine((chain >> 46) & 7, base, vals[(chain >> 19) & 255])
                    mid = arithmetic(*inner)
                    edits[mid] = inner
                    recipe = combine((chain >> 49) & 7, mid, outer)
                else:
                    known = unpack((fork >> 19) & 0x7ffff)
                    base = unpack(fork & 0x7ffff)
                    inner = combine((fork>>38)&7, base, known)
                    mid = arithmetic(*inner)
                    edits[mid] = inner
                    recipe = combine((fork>>41)&7, mid, vals[(fork>>44)&255])
                if arithmetic(*recipe) != goal:
                    raise ArithmeticError("CUDA witness disagrees with integer arithmetic")
                edits[goal] = recipe
                answer[goal] = (removable - cost, edits)
        return answer


def program_variants(puzzle, graph, hints):
    starts, goals, _ = puzzle
    targets = sorted(goals, key=lambda v: hints.get(v, -1))
    chronological = tuple(hints)
    for preference in (chronological, ()):
        order = schedule(starts, targets, graph, preference)
        try:
            proposal = allocate(starts, targets, graph, order)
        except OverflowError:
            continue
        replay(puzzle, proposal)
        yield proposal


def optimize(puzzle, original, engine, passes=2):
    starts, targets, limit = puzzle
    best = original
    initial = to_graph(starts, original)
    hints = {v: i for i, v in enumerate(initial)}
    for trial in program_variants(puzzle, initial, hints):
        if len(trial) < len(best):
            best = trial
    cpu_length = len(best)
    graph = initial
    searched = 0
    for sweep in range(passes):
        order = schedule(starts, targets, graph, tuple(graph))
        active = {v: graph[v] for v in order}
        jobs = cut_jobs(starts, targets, active, order)
        searched += len(jobs)
        bridges = engine.find(jobs, limit)
        changed = False
        for goal, (_, edits) in sorted(bridges.items(), key=lambda item: -item[1][0]):
            if goal not in active:
                continue
            proposal = active.copy()
            for v, operands in edits.items():
                if v == goal or v not in proposal:
                    proposal[v] = operands
            try:
                sequence = schedule(starts, targets, proposal, tuple(active))
            except (ValueError, KeyError):
                continue
            if len(sequence) >= len(active):
                continue
            active = {v: proposal[v] for v in sequence}
            changed = True
            for trial in program_variants(puzzle, active, hints):
                if len(trial) < len(best):
                    best = trial
        graph = active
        if not changed:
            break
    return best, cpu_length, searched


# ===== search/registers.py =====
def allocate_exact(starts, recipes, order):
    """Linear-scan lowering. A destination may reuse either retiring source."""
    remaining=Counter()
    for x in order:
        _,a,b=recipes[x]
        remaining.update({a,b} if a!=b else (a,))
    live={v:i for i,v in enumerate(starts) if remaining[v]}
    free=[i for i in range(47,-1,-1) if i not in live.values()]
    program=[]
    for v in order:
        op,a,b=recipes[v]
        i,j=live[a],live[b]
        for x in {a,b}:
            remaining[x]-=1
            if remaining[x]==0:
                free.append(live.pop(x))
        if not free:return None
        d=free.pop()
        program.append([op,i,j,d])
        if remaining[v]:live[v]=d
        else:free.append(d)
    return program


def pressure_order(starts,recipes,order):
    outgoing=defaultdict(list)
    pending={}
    priority={x:i for i,x in enumerate(order)}
    initial=set(starts)
    for v in order:
        _,a,b=recipes[v]
        parents={a,b}
        pending[v]=len(parents-initial)
        for x in parents:outgoing[x].append(v)
    remaining={x:len(vs) for x,vs in outgoing.items()}
    ready=[v for v in order if not pending[v]]
    schedule=[]
    while ready:
        def key(v):
            _,a,b=recipes[v]
            released=int(remaining[a]==1)+int(a!=b and remaining[b]==1)
            return released-int(v in remaining),-priority[v]
        v=max(ready,key=key)
        ready.remove(v)
        schedule.append(v)
        _,a,b=recipes[v]
        for x in {a,b}:remaining[x]-=1
        for x in outgoing.get(v,()):
            pending[x]-=1
            if not pending[x]:ready.append(x)
    return schedule


def physical_programs(puzzle,graph,hints):
    s,t,_=puzzle
    ordered_targets=sorted(t,key=lambda x:hints.get(x,-1))
    order=schedule(s,ordered_targets,graph,tuple(hints))
    tried=(order,schedule(s,ordered_targets,graph),pressure_order(s,graph,order))
    for seq in tried:
        p=allocate_exact(s,graph,seq)
        if p is not None:
            replay(puzzle,p)
            yield p
            return
    yield from program_variants(puzzle,graph,hints)


# ===== search/residual.py =====
from numba import njit


@njit
def slot_for(keys, v):
    # The folded high bits distinguish the very large multiples of two.
    h = v ^ (v >> 29) ^ (v >> 47)
    slot = (h * 2654435761) & (len(keys)-1)
    while keys[slot] != 0 and keys[slot] != v:
        slot = (slot+1) & (len(keys)-1)
    return slot


@njit
def add_entry(keys, recipes, val, code):
    pos = slot_for(keys, val)
    if keys[pos] == 0 or code < recipes[pos]:
        keys[pos] = val
        recipes[pos] = code


@njit
def make_atoms(leaves, limit):
    n=len(leaves)
    cap=16
    while cap<6*n*n:
        cap*=2
    keys=np.zeros(cap,np.int64)
    recipes=np.full(cap,-1,np.int32)
    for i,a in enumerate(leaves):
        add_entry(keys,recipes,a,i)
        for j in range(i+1):
            b=leaves[j]
            # Both leaf IDs fit in 10 bits for all competition programs here.
            code=1024+4*(1024*i+j)
            if a+b<=limit: add_entry(keys,recipes,a+b,code)
            if a>b: add_entry(keys,recipes,a-b,code+1)
            if a<=limit//b: add_entry(keys,recipes,a*b,code+2)
            if a%b==0: add_entry(keys,recipes,a//b,code+3)
    values=np.sort(keys[keys!=0])
    codes=np.empty(len(values),np.int32)
    for i,v in enumerate(values):
        codes[i]=recipes[slot_for(keys,v)]
    return keys,recipes,values,codes


@njit
def find_code(keys,codes,x):
    if x<=0: return -1
    return codes[slot_for(keys,x)]


@njit
def inner_finish(t,leaves,keys,recipes,limit):
    code=find_code(keys,recipes,t)
    if code>=0: return (int(code>=1024),code,-1,0)
    # t = inner OP leaf; modes 2 and 5 reverse the operands.
    for i,x in enumerate(leaves):
        for mode in range(6):
            if mode==0: v=t-x
            elif mode==1: v=t+x if t+x<=limit else 0
            elif mode==2: v=x-t
            elif mode==3: v=t//x if t%x==0 else 0
            elif mode==4: v=t*x if t<=limit//x else 0
            else: v=x//t if x%t==0 else 0
            b=find_code(keys,recipes,v)
            if b>=0 and v!=t:
                return (1+int(b>=1024),b,i,mode)
    return (99,-1,-1,0)


@njit
def residual_witness(target,leaves,limit,budget):
    keys,recipes,atoms,codes=make_atoms(leaves,limit)
    # A witness has an approximation (two atoms and an operation), followed
    # by the correction expression. A negative atom ID denotes an empty term.
    best_cost=budget
    witness=np.full(8,-1,np.int64)
    straightforward=inner_finish(target,leaves,keys,recipes,limit)
    if straightforward[0]<best_cost:
        best_cost=straightforward[0]
        witness[0]=-2
        witness[4:7]=np.array(straightforward[1:])
    if best_cost<=2:
        return witness,best_cost
    # Keep the nearest corrections separately at each approximation cost.
    # Running minima across coarse buckets prevent a cluster of almost
    # identical values from occupying the whole shortlist.
    slots=80
    deltas=np.full((4,slots),limit+1,np.int64)
    candidates=np.full((4,slots,3),-1,np.int32)
    for kind in range(5):
        # leaf + atom and leaf * atom have a different instruction price from
        # atom + atom. Query both tables, including opposite operand orders.
        xs=leaves if kind<2 else atoms
        xs_codes=np.arange(len(leaves),dtype=np.int32) if kind<2 else codes
        mode=0 if kind==0 or kind==2 else (2 if kind==1 or kind==3 else 1)
        cursor=len(atoms)-1 if mode!=1 else 0
        for i,x in enumerate(xs):
            if mode==0:
                if x>=target: break
                want=target-x
            elif mode==2:
                want=target//x
            else:
                if x>limit-target: break
                want=target+x
            if mode==1:
                while cursor+1<len(atoms) and atoms[cursor+1]<=want:
                    cursor+=1
            else:
                while cursor>0 and atoms[cursor]>want:
                    cursor-=1
            for j in range(max(0,cursor-1), min(len(atoms),cursor+3)):
                y=atoms[j]
                if mode==0: z=x+y
                elif mode==1: z=y-x
                else:
                    if x>limit//y: continue
                    z=x*y
                if z<=0 or z>limit or z==x or z==y: continue
                a,b=xs_codes[i],codes[j]
                cost=1+int(a>=1024)+int(b>=1024 and b!=a)
                if z==target and cost<best_cost:
                    best_cost=cost
                    witness[:4]=np.array([a,b,mode,0])
                    continue
                if cost+1>=best_cost or z==target: continue
                d=abs(target-z)
                digit=find_code(keys,recipes,d)
                if digit>=0:
                    c=cost+1+int(digit>=1024 and digit!=a and digit!=b)
                    if c<best_cost:
                        best_cost=c
                        witness[:7]=np.array([a,b,mode,1 if z<target else 2,digit,-1,0])
                if cost+2>=best_cost: continue
                bucket=(d ^ (d>>23))%slots
                if d<deltas[cost,bucket]:
                    deltas[cost,bucket]=d
                    candidates[cost,bucket]=np.array([a,b,mode])
    for cost in range(1,4):
        if cost+2>=best_cost: continue
        for k in np.argsort(deltas[cost]):
            a,b,mode=candidates[cost,k]
            if a<0: continue
            d=deltas[cost,k]
            c,r,i,dirn=inner_finish(d,leaves,keys,recipes,limit)
            if cost+1+c>=best_cost: continue
            def atom_val(code):
                if code<1024:return leaves[code]
                p,op=divmod(code-1024,4); ix,jx=divmod(p,1024)
                x=leaves[ix];y=leaves[jx]
                if op==0:return x+y
                if op==1:return x-y
                if op==2:return x*y
                return x//y
            x,y=atom_val(a),atom_val(b)
            z=x+y if mode==0 else (y-x if mode==1 else x*y)
            best_cost=cost+1+c
            witness[:7]=np.array([a,b,mode,1 if z<target else 2,r,i,dirn])
    return witness,best_cost


def residual_edits(goal,free,limit,budget):
    vals=sorted(free)
    if len(vals)>=1024:
        raise ValueError("Too many operands")
    w,cost=residual_witness(goal,np.array(vals,dtype=np.int64),limit,budget)
    if cost>=budget:
        return {}
    edits={}

    def make(op,a,b):
        v=arithmetic(op,a,b)
        if v not in free:
            edits[v]=(op,a,b)
        return v

    def atom(code):
        if code<1024:return vals[code]
        pair,op=divmod(code-1024,4)
        i,j=divmod(pair,1024)
        return make("+-*/"[op],vals[i],vals[j])

    def correction():
        c=atom(w[4])
        if w[5]<0: return c
        x=vals[w[5]];mode=w[6]
        return make("+--*//"[mode],x,c) if mode in (2,5) else make("+--*//"[mode],c,x)

    if w[0]==-2:
        res=correction()
    else:
        a,b=atom(w[0]),atom(w[1])
        q=make("-",b,a) if w[2]==1 else make("+*"[w[2]//2],a,b)
        res=q if w[3]==0 else make("+" if w[3]==1 else "-",q,correction())
    if res!=goal:
        raise ValueError("Residual reconstruction failed")
    return edits


# ===== search/network.py =====
from math import gcd
from itertools import combinations


class RecipeNetwork:
    def __init__(self, source):
        mod = cp.RawModule(code=source, options=("--std=c++14",))
        self.identities = mod.get_function("identities")
        self.relax = mod.get_function("relax")

    def prepare(self, puzzle, banks):
        starts, goals, limit = puzzle
        values = set(starts)
        for bank in banks:
            values.update(to_graph(starts, bank))
        for a, b in combinations(goals, 2):
            factor = gcd(a, b)
            values.add(b-a)
            if factor > 1:
                values.update((factor, a//factor, b//factor))
        values = np.array(sorted(values), dtype=np.uint64)
        size = len(values)
        ids = {v: i for i, v in enumerate(values.tolist())}
        count = cp.zeros(1, dtype=cp.int32)
        gpu_values = cp.asarray(values)
        capacity = size*200
        while True:
            raw = cp.empty((capacity, 4), dtype=cp.int32)
            count.fill(0)
            self.identities(((size*size+255)//256,), (256,), (
                gpu_values,np.int32(size),np.uint64(limit),np.int32(capacity),count,raw))
            actual = count.item()
            if actual <= capacity:
                break
            capacity = actual
        if actual >= 2**22:
            raise ValueError("Recipe ID exceeds packed pointer")
        # Lexicographic ordering makes equal-cost pointer selection reproducible.
        raw = raw[:actual].get()
        order = np.lexsort((raw[:,3],raw[:,2],raw[:,1],raw[:,0]))
        raw = np.ascontiguousarray(raw[order])
        offsets = np.searchsorted(raw[:,0], np.arange(size+1)).astype(np.int32)
        self.values = values.tolist()
        self.ids = ids
        self.host_edges = raw
        self.edges = cp.asarray(raw)
        self.offsets = cp.asarray(offsets)

    def grow(self, free_sets, rounds=9):
        n = len(self.values)
        initial = np.full((len(free_sets), n), 0xffffffff, dtype=np.uint32)
        for i, free in enumerate(free_sets):
            initial[i,[self.ids[v] for v in free if v in self.ids]] = 0
        before = cp.asarray(initial)
        after = cp.empty_like(before)
        for _ in range(rounds):
            self.relax(((n+3)//4,len(free_sets)), (128,),
                       (self.edges,self.offsets,np.int32(n),before,after))
            before, after = after, before
        return before.get()

    def decode(self, labels, value, edits):
        ids, edges = self.ids, self.host_edges

        def recover(v):
            entry = int(labels[ids[v]])
            if entry == 0 or v in edits:
                return
            _, a, b, op = edges[entry & 0x3fffff]
            av, bv = self.values[a], self.values[b]
            recover(av)
            recover(bv)
            edits[v] = ("+-*/"[op], av, bv)
        recover(value)


def branch_cuts(starts, targets, graph, order):
    index = {v: i for i,v in enumerate(order)}
    parents = {}
    refs = Counter(targets)
    dependencies = {x: 0 for x in starts}
    for v in order:
        _, a, b = graph[v]
        parents[v] = {a,b}
        refs.update(parents[v])
        dependencies[v] = dependencies[a] | dependencies[b] | (1<<index[v])
    for v in order:
        gone = {v}
        lost = Counter()
        stack = [v]
        while stack:
            for u in parents[stack.pop()]:
                lost[u] += 1
                if u in parents and lost[u] == refs[u]:
                    gone.add(u)
                    stack.append(u)
        if len(gone) < 2:
            continue
        bit = 1<<index[v]
        free = set(starts).union(u for u in order if u not in gone and not (dependencies[u]&bit))
        yield (v,), free, len(gone)


def joint_cuts(starts, targets, graph, order, rng):
    # Record which target closures use each value. A value drops out exactly
    # when all its owners are removed together.
    index = {v: i for i,v in enumerate(targets)}
    owners = {v: 1<<index[v] if v in index else 0 for v in order}
    for v in reversed(order):
        _,a,b = graph[v]
        for u in (a,b):
            if u in owners:
                owners[u] |= owners[v]
    used = {v for v in targets if v in graph}
    groups = list(combinations(sorted(used),2))
    shared = Counter(owners.values())
    def priority(g):
        mask = sum(1<<index[x] for x in g)
        return shared[mask], rng.random()
    groups.sort(key=priority,reverse=True)
    triples = [tuple(rng.choice(tuple(sorted(used)), size=3,replace=False).tolist())
               for _ in range(12)] if len(used)>=3 else []
    for group in groups[:28]+triples:
        mask = sum(1<<index[x] for x in group)
        removed = {v for v, bits in owners.items() if not (bits & ~mask)}
        roots = tuple(v for v in group if v in removed)
        if len(roots) < 2 or len(removed) <= len(roots):
            continue
        yield roots, (set(order)-removed).union(starts), len(removed)


def rebuild(puzzle, seeds, network, sweeps=3):
    starts, targets, limit = puzzle
    network.prepare(puzzle,seeds)
    best = min(seeds,key=len)
    graph = to_graph(starts,best)
    hints = {v:i for i,v in enumerate(graph)}
    rng = np.random.default_rng(2601)
    accepted = 0
    for _ in range(sweeps):
        order = schedule(starts,targets,graph,tuple(graph))
        graph = {v:graph[v] for v in order}
        jobs = list(branch_cuts(starts,targets,graph,order))
        jobs.extend(joint_cuts(starts,targets,graph,order,rng))
        if not jobs:
            break
        options = []
        for roots,free,budget in jobs:
            if len(roots)==1 and budget>=4:
                edits=residual_edits(roots[0],free,limit,budget)
                if edits and len(edits)<budget:
                    options.append((budget-len(edits),roots,edits))
        indexed_jobs=[job for job in jobs if all(v in network.ids for v in job[0])]
        for begin in range(0,len(indexed_jobs),64):
            chunk=indexed_jobs[begin:begin+64]
            labels=network.grow([job[1] for job in chunk])
            for row,(roots,free,budget) in zip(labels,chunk):
                if any(int(row[network.ids[v]])>>22 >= budget for v in roots):
                    continue
                edits={}
                for v in roots:
                    network.decode(row,v,edits)
                if len(edits) < budget:
                    options.append((budget-len(edits), roots, edits))
        changed=False
        for gain,roots,edits in sorted(options,key=lambda opt:-opt[0]):
            if any(v not in graph for v in roots):
                continue
            proposal = dict(graph)
            proposal.update(edits)
            try:
                seq = schedule(starts,targets,proposal,tuple(graph))
            except (KeyError,ValueError):
                continue
            if len(seq) >= len(graph):
                continue
            graph={v:proposal[v] for v in seq}
            changed=True
            accepted+=1
            for trial in physical_programs(puzzle,graph,hints):
                if len(trial)<len(best):
                    best=trial
        if not changed:
            break
    return best,accepted,len(network.host_edges)


# ===== search/cofactor.py =====
class CofactorSearch:
    """Use a common two-step dictionary, but check leaf availability per cut."""
    def __init__(self,source,deep=True,full=True):
        module=cp.RawModule(code=source,options=("--std=c++14",))
        self.one=module.get_function("index_one")
        self.two=module.get_function("index_two")
        self.search=module.get_function("search_radix")
        self.factor=module.get_function("factor_offsets")
        self.deep=deep
        self.full=full

    def build(self,vertices,limit):
        leaves=np.array(sorted(set(vertices)),np.int64)
        if len(leaves)>=1024:raise ValueError("Operand packing bound")
        _,_,atoms,atom_codes=make_atoms(leaves,limit)
        self.leaves=leaves.tolist()
        self.atoms=atoms.tolist()
        self.codes=atom_codes.tolist()
        self.dev_atoms=cp.asarray(atoms)
        self.dev_codes=cp.asarray(atom_codes)
        self.n,self.m=n,m=len(leaves),len(atoms)
        self.ids={x:i for i,x in enumerate(self.leaves)}
        self.limit=limit
        from math import isqrt
        small=[p for p in range(2,800) if all(p%i for i in range(2,isqrt(p)+1))]
        self.primes=cp.asarray(small,dtype=cp.uint32)
        lost=cp.zeros(1,cp.int32)
        for level in (1,2):
            ratio=max(8,n//5) if not self.full else max(12,n)
            capacity=1<<(max(32,m*(3 if level==1 else ratio))-1).bit_length()
            while True:
                keys=cp.zeros(capacity,cp.uint64)
                codes=cp.full(capacity,0xffffffff,cp.uint32)
                lost.fill(0)
                if level==1:
                    self.one(((m+255)//256,),(256,),(self.dev_atoms,np.int32(m),keys,codes,np.uint32(capacity-1),lost))
                else:
                    self.two(((m*n+255)//256,),(256,),(self.dev_atoms,self.dev_codes,np.int32(m),
                             cp.asarray(leaves),np.int32(n),np.uint64(limit if self.full else min(limit,0xfffffffff)),
                             keys,codes,np.uint32(capacity-1),lost))
                if not lost.item() and int(cp.count_nonzero(keys))<.82*capacity:
                    break
                capacity*=2
            if level==1:self.table1=(keys,codes,np.uint32(capacity-1))
            else:self.table2=(keys,codes,np.uint32(capacity-1))

    def find(self,jobs,deep=None,indices=False,use_factor=True):
        count=len(jobs)
        if not count:return []
        allowed=np.zeros((count,self.n),np.uint8)
        for j,(_,free,_) in enumerate(jobs):
            allowed[j,[self.ids[v] for v in free if v in self.ids]]=1
        flags=cp.asarray(allowed)
        targets=cp.asarray([x for x,_,_ in jobs],dtype=cp.uint64)
        budgets=cp.asarray([b for _,_,b in jobs],dtype=cp.int32)
        best=cp.full(count,0xffffffffffffffff,cp.uint64)
        desc=cp.full((count,3),0xffffffff,cp.uint32)
        if deep is None:deep=self.deep
        common=(targets,budgets,flags,self.dev_atoms,self.dev_codes,np.int32(self.m),
                np.int32(self.n),np.uint64(self.limit),*self.table1,*self.table2,best,np.int32(deep))
        items=self.m+(len(self.table2[0]) if deep else 0)
        self.search(((items+127)//128,count),(128,),(*common,np.int32(0),desc))
        self.search((1,count),(32,),(*common,np.int32(1),desc))
        fact=cp.full_like(best,0xffffffffffffffff)
        factdesc=cp.full_like(desc,0xffffffff)
        if use_factor:
            fargs=(*common[:-2],self.primes,np.int32(len(self.primes)),fact)
            self.factor(((self.m+127)//128,count),(128,),(*fargs,np.int32(0),factdesc))
            self.factor((1,count),(32,),(*fargs,np.int32(1),factdesc))
        options=[]
        outs=zip(jobs,best.get().tolist(),desc.get().tolist(),fact.get().tolist(),factdesc.get().tolist())
        for job_index,((target,free,budget),packed,parts,fp,fparts) in enumerate(outs):
            factored=(fp>>42)<(packed>>40) and fp!=0xffffffffffffffff
            if factored:packed,parts=fp,fparts
            if packed==0xffffffffffffffff:continue
            mode=(packed>>32)&255
            edits={}

            def generate(op,a,b):
                v=arithmetic(op,a,b)
                if v not in free and v not in edits:edits[v]=(op,a,b)
                return v

            def atom(d):
                code=self.codes[d]
                if code<1024:return self.leaves[code]
                ij,op=divmod(code-1024,4)
                i,j=divmod(ij,1024)
                return generate("+-*/"[op],self.leaves[i],self.leaves[j])

            def term(d):
                if d<0x80000000:return atom(d)
                ij,op=divmod(d^0x80000000,6)
                i,j=divmod(ij,self.n)
                a,b=atom(i),self.leaves[j]
                return generate("+--*//"[op],b,a) if op in (2,5) else generate("+--*//"[op],a,b)

            x,q=term(parts[0]),term(parts[1])
            if factored:
                prod=generate("*",x,q)
                d=term(parts[2])
                variant=(fp>>32)&3
                v=generate("+",prod,d) if variant==0 else (generate("-",prod,d) if variant==1 else generate("-",d,prod))
            elif mode<=5:
                v=generate("+--*//"[mode],x,q) if mode in (2,5) else generate("+--*//"[mode],q,x)
            else:
                prod=generate("*",x,q)
                r=term(parts[2])
                v=generate("+" if prod<target else "-",prod,r)
            if v!=target or any(v<=0 or v>self.limit for v in edits):
                raise ArithmeticError("CUDA cofactor witness failed")
            if len(edits)<budget:
                options.append((job_index,edits) if indices else (budget-len(edits),target,edits))
        return options

    def shifted(self,jobs,head_count=48):
        trials=[]
        result=[]
        def execute():
            if not trials:return
            # Each query has its own allowed leaf set; identify a witness by
            # the query position to handle equal subgoals in different cuts.
            for off in range(0,len(trials),128):
                part=trials[off:off+128]
                qjobs=[(t[0],t[1],t[2]) for t in part]
                # Different cuts can share a numeric subgoal. Group only unique
                # subgoal IDs in each call to retain the matching witness.
                groups=[{}]
                for idx,job in enumerate(qjobs):
                    for group in groups:
                        if job[0] not in group:
                            group[job[0]]=idx;break
                    else:groups.append({job[0]:idx})
                for group in groups:
                    outs=self.find([qjobs[i] for i in group.values()],deep=False,use_factor=False)
                    for gain,mid,ed in outs:
                        _,_,budget,goal,op,a,b=part[group[mid]]
                        edits=dict(ed)
                        if goal not in edits:edits[goal]=(op,a,b)
                        if len(edits)<budget+1:
                            result.append((budget+1-len(edits),goal,edits))
            trials.clear()
        for goal,free,budget in jobs:
            if budget<5:continue
            by_value=sorted(free)
            if len(by_value)>head_count:
                indices=np.unique(np.r_[np.arange(8),np.linspace(8,len(by_value)-1,head_count-8).astype(int)])
                by_value=[by_value[i] for i in indices]
            for x in by_value:
                cases=[]
                if goal>x:cases.append((goal-x,"+",goal-x,x))
                if goal+x<=self.limit:cases.append((goal+x,"-",goal+x,x))
                if x>goal:cases.append((x-goal,"-",x,x-goal))
                if x>1 and goal%x==0:cases.append((goal//x,"*",goal//x,x))
                if x>1 and goal<=self.limit//x:cases.append((goal*x,"/",goal*x,x))
                for mid,op,a,b in cases:
                    if mid not in free and mid!=goal:trials.append((mid,free,budget-1,goal,op,a,b))
            if len(trials)>512:execute()
        execute()
        return result


def optimize_cofactors(puzzle,seeds,engine,sweeps=2):
    starts,targets,limit=puzzle
    original=min(seeds,key=len)
    best=original
    graph=to_graph(starts,original)
    hints={v:i for i,v in enumerate(graph)}
    accepted=0
    for _ in range(sweeps):
        order=schedule(starts,targets,graph,tuple(graph))
        graph={v:graph[v] for v in order}
        engine.build([*starts,*order],limit)
        jobs=[(roots[0],free,budget) for roots,free,budget in branch_cuts(starts,targets,graph,order)
              if budget>=3]
        proposals=engine.find(jobs)
        proposals.extend(engine.shifted(jobs))
        old_length=len(graph)
        for gain,target,edits in sorted(proposals,key=lambda o:-o[0]):
            if target not in graph:continue
            proposal={**graph,**edits}
            try:seq=schedule(starts,targets,proposal,tuple(graph))
            except (ValueError,KeyError):continue
            if len(seq)>=len(graph):continue
            graph={v:proposal[v] for v in seq}
            accepted+=1
            for p in physical_programs(puzzle,graph,hints):
                if len(p)<len(best):best=p
        if len(graph)==old_length:break
    return best,accepted,len(engine.table2[0])


# ===== search/exchange.py =====
from numba import njit


def arithmetic_hypergraph(puzzle, primary):
    """Index existing values and all one-step helpers bridging two distinct pairs."""
    starts, goals, limit = puzzle
    values = list(dict.fromkeys((*starts, *primary)))
    ids = {v: i for i, v in enumerate(values)}
    # Each unordered source pair contributes all legal arithmetic identities.
    pairs = defaultdict(list)
    for i, a in enumerate(values):
        for j in range(i + 1):
            b = values[j]
            if a + b <= limit:
                pairs[a+b].append((i,j,0))
            if a != b:
                if a > b: pairs[a-b].append((i,j,1))
                else: pairs[b-a].append((j,i,1))
            if a <= limit // b:
                pairs[a*b].append((i,j,2))
            if a % b == 0:
                pairs[a//b].append((i,j,3))
            if a != b and b % a == 0:
                pairs[b//a].append((j,i,3))
    n = len(values)
    regular = []
    for z, (op, a, b) in primary.items():
        regular.append((ids[z], ids[a], ids[b], "+-*/".index(op)))
    regular_set = set(regular)
    generators, consumers, offsets = [], [], [0]
    for h, entries in pairs.items():
        if h in ids:
            z = ids[h]
            for i,j,op in entries:
                edge=(z,i,j,op)
                if z != i and z != j and edge not in regular_set:
                    regular.append(edge)
                    regular_set.add(edge)
            continue
        if len({(min(i,j),max(i,j)) for i,j,_ in entries}) < 2:
            continue
        z = len(values)
        values.append(h)
        for i,j,op in entries:
            generators.append((z,i,j,op))
            # Reverse the identity to construct an original node using h.
            if i == j:
                if op == 0 and 2 in ids:consumers.append((i,z,ids[2],3))
                continue
            if op == 0: inv=((i,z,j,1),(j,z,i,1))
            elif op == 1: inv=((i,z,j,0),(j,i,z,1))
            elif op == 2: inv=((i,z,j,3),(j,z,i,3))
            else: inv=((i,z,j,2),(j,i,z,3))
            consumers.extend(inv)
        offsets.append(len(generators))
    return values, ids, n, np.array(regular,np.int32), np.array(generators,np.int32).reshape(-1,4), np.array(consumers,np.int32).reshape(-1,4)


@njit
def unlock(mask, witness, regular, dependent, offsets, queue, tail):
    head = 0
    while head < tail:
        x = queue[head]
        head += 1
        for j in range(offsets[x],offsets[x+1]):
            e = dependent[j]
            z,a,b,_ = regular[e]
            if mask[z]==0 and mask[a]==1 and mask[b]==1:
                mask[z]=1
                witness[z]=e
                queue[tail]=z
                tail+=1


@njit
def used_witness(goals, witness, all_edges, n):
    needed = np.zeros(n,np.bool_)
    stack = list(goals)
    while stack:
        v=stack.pop()
        if needed[v]:continue
        needed[v]=True
        if witness[v]>=0:
            _,a,b,_=all_edges[witness[v]]
            stack.append(a)
            if a!=b:stack.append(b)
    return needed


@njit
def find_exchange(regular, generators, consumers, edges, nbase, size, starts, goals, forbids, cap, limit):
    # Hyperedge satisfaction propagates through an adjacency list. A helper
    # may consequently repair several branches in one change.
    dep=np.concatenate((regular[:,1],regular[:,2]))
    dep_order=np.argsort(dep)
    dep_counts=np.bincount(dep,minlength=nbase)
    offsets=np.zeros(nbase+1,np.int32)
    offsets[1:]=np.cumsum(dep_counts)
    dependents=(dep_order % len(regular)).astype(np.int32)
    queue=np.empty(size,np.int32)
    best=limit+1
    best_w=np.full(size,-1,np.int32)
    best_set=np.zeros(size,np.bool_)
    tried=0
    generated=np.full(size,-1,np.int32)
    scores=np.zeros(size,np.int32)
    for fi in range(len(forbids)):
        mask=np.zeros(size,np.int8)
        witness=np.full(size,-1,np.int32)
        a,b=forbids[fi]
        mask[a]=-1;mask[b]=-1
        tail=0
        for s in starts:
            mask[s]=1;queue[tail]=s;tail+=1
        unlock(mask,witness,regular,dependents,offsets,queue,tail)
        if np.all(mask[goals]==1):
            used=used_witness(goals,witness,edges,size)
            cost=np.sum(used & (witness>=0))
            if cost<best:
                best=cost;best_w=witness.copy();best_set=used
            continue
        generated.fill(-1)
        scores.fill(0)
        for e in range(len(generators)):
            h,x,y,_=generators[e]
            if mask[x]==1 and mask[y]==1:generated[h]=e
        for e in range(len(consumers)):
            z,x,y,_=consumers[e]
            h=x if x>=nbase else y
            other=y if x>=nbase else x
            if mask[z]==0 and mask[other]==1 and generated[h]>=0:
                scores[h]+=1
        for turn in range(cap):
            h=nbase+np.argmax(scores[nbase:])
            if scores[h]==0:break
            scores[h]=0
            reached=mask.copy();wit=witness.copy()
            wit[h]=len(regular)+generated[h];reached[h]=1
            tail=0
            for e in range(len(consumers)):
                z,x,y,_=consumers[e]
                if reached[z]==0 and (x==h or y==h) and reached[x]==1 and reached[y]==1:
                    reached[z]=1;wit[z]=len(regular)+len(generators)+e
                    queue[tail]=z;tail+=1
            # A new original value can expose another consumer of the helper.
            while tail:
                unlock(reached,wit,regular,dependents,offsets,queue,tail)
                tail=0
                for e in range(len(consumers)):
                    z,x,y,_=consumers[e]
                    if reached[z]==0 and (x==h or y==h) and reached[x]==1 and reached[y]==1:
                        reached[z]=1;wit[z]=len(regular)+len(generators)+e
                        queue[tail]=z;tail+=1
            tried+=1
            if not np.all(reached[goals]==1):continue
            used=used_witness(goals,wit,edges,size)
            cost=np.sum(used & (wit>=0))
            if cost<best:
                best=cost;best_w=wit.copy();best_set=used
    return best,best_w,best_set,tried


def exchange_search(puzzle,program,rounds=3):
    starts,targets,limit=puzzle
    graph=to_graph(starts,program)
    hints={v:i for i,v in enumerate(graph)}
    best=program
    total=0
    for step in range(rounds):
        order=schedule(starts,targets,graph,tuple(graph))
        graph={v:graph[v] for v in order}
        vals,ids,n,regular,gens,cons=arithmetic_hypergraph(puzzle,graph)
        if not len(gens):break
        ops=set(order)-set(targets)
        bans=[(ids[v],ids[v]) for v in order if v in ops]
        for v in order:
            a,b=graph[v][1:]
            if v in ops:
                bans.extend((ids[v],ids[p]) for p in set((a,b)) if p in ops)
            if a!=b and a in ops and b in ops:bans.append((ids[a],ids[b]))
        bans=list(dict.fromkeys(bans))
        if not bans:break
        edges=np.concatenate((regular,gens,cons))
        cost,w,used,tries=find_exchange(regular,gens,cons,edges,n,len(vals),np.array([ids[v] for v in starts],np.int32),np.array([ids[v] for v in targets],np.int32),np.array(bans,np.int32),12,len(graph))
        total+=tries
        if cost>=len(graph):break
        graph={}
        for i in np.flatnonzero(used & (w>=0)):
            z,a,b,op=edges[w[i]]
            graph[vals[z]]= ("+-*/"[op],vals[a],vals[b])
        for p in physical_programs(puzzle,graph,hints):
            if len(p)<len(best):best=p
    return best,total


# ===== search/nearest.py =====
class NearestCofactors(CofactorSearch):
    def __init__(self,source):
        super().__init__(source)
        self.nearest=cp.RawModule(code=source,options=("--std=c++14",)).get_function("nearest_terms")

    def lookup_nearest(self,jobs):
        jobs=[j for j in jobs if j[2]>=4]
        if not jobs:return []
        count=len(jobs)
        flags=np.zeros((count,self.n),np.uint8)
        for i,(_,free,_) in enumerate(jobs):
            flags[i,[self.ids[x] for x in free if x in self.ids]]=1
        best=cp.full(count,0xffffffffffffffff,cp.uint64)
        desc=cp.full((count,3),0xffffffff,cp.uint32)
        # The sorted one-step dictionary is covered exhaustively. Striding the
        # hashed two-step dictionary spreads the additional probes across values.
        stride=32
        args=(cp.asarray([j[0] for j in jobs],dtype=cp.uint64),cp.asarray([j[2] for j in jobs],dtype=cp.int32),
              cp.asarray(flags),self.dev_atoms,self.dev_codes,np.int32(self.m),np.int32(self.n),np.uint64(self.limit),
              *self.table1,*self.table2,best,np.int32(stride))
        size=self.m+(len(self.table2[0])+stride-1)//stride
        self.nearest(((size+127)//128,count),(128,),(*args,np.int32(0),desc))
        self.nearest((1,count),(32,),(*args,np.int32(1),desc))
        results=[]
        for (target,free,budget),pack,ds in zip(jobs,best.get().tolist(),desc.get().tolist()):
            if pack==0xffffffffffffffff:continue
            edits={}
            def put(op,a,b):
                v=arithmetic(op,a,b)
                if v not in free:edits.setdefault(v,(op,a,b))
                return v
            def atom(d):
                code=self.codes[d]
                if code<1024:return self.leaves[code]
                pair,op=divmod(code-1024,4)
                a,b=divmod(pair,1024)
                return put("+-*/"[op],self.leaves[a],self.leaves[b])
            def term(d):
                if d<0x80000000:return atom(d)
                ij,op=divmod(d^0x80000000,6)
                i,j=divmod(ij,self.n)
                a,b=atom(i),self.leaves[j]
                return put("+--*//"[op],b,a) if op in (2,5) else put("+--*//"[op],a,b)
            x,q,d=map(term,ds)
            mode=(pack>>32)&3
            v=put(("*","+","-","-")[mode],q,x) if mode==2 else put(("*","+","-","-")[mode],x,q)
            actual=put("+" if v<target else "-",v,d)
            if actual!=target or any(z<=0 or z>self.limit for z in edits):
                raise ArithmeticError("Failed nearest-coefficient identity")
            if len(edits)<budget:results.append((budget-len(edits),target,edits))
        return results


def retained_frontiers(starts,goals,graph,order):
    original=list(branch_cuts(starts,goals,graph,order))
    extras=[]
    for (v,),free,budget in original:
        if budget<4:continue
        required={}
        def ancestors(x):
            if x in free:return frozenset()
            if x not in required:
                _,a,b=graph[x]
                required[x]=ancestors(a)|ancestors(b)|{x}
            return required[x]
        ancestors(v)
        seen=set()
        for x,nodes in required.items():
            left=budget-len(nodes)
            if left>=3 and nodes not in seen:
                extras.append((v,free.union(nodes),left))
                seen.add(nodes)
    return [(root[0],free,budget) for root,free,budget in original if budget>=3],extras


def factor_program(puzzle,program,engine,sweeps=2):
    starts,goals,limit=puzzle
    graph=to_graph(starts,program)
    hints={v:i for i,v in enumerate(graph)}
    best=program
    accepted=0
    for _ in range(sweeps):
        order=schedule(starts,goals,graph,tuple(graph))
        graph={v:graph[v] for v in order}
        for trial in physical_programs(puzzle,graph,hints):
            if len(trial)<len(best):best=trial
        roots,frontiers=retained_frontiers(starts,goals,graph,order)
        if not roots:break
        engine.build([*starts,*order],limit)
        proposals=engine.find(roots)
        proposals+=engine.shifted(roots)
        proposals+=engine.lookup_nearest(roots)
        for k in range(0,len(frontiers),64):
            proposals+=engine.find(frontiers[k:k+64],deep=False,use_factor=False)
        before=len(graph)
        for _,v,edits in sorted(proposals,key=lambda z:-z[0]):
            if v not in graph:continue
            candidate={**graph,**edits}
            try:seq=schedule(starts,goals,candidate,tuple(graph))
            except (ValueError,KeyError):continue
            if len(seq)>=len(graph):continue
            graph={v:candidate[v] for v in seq}
            accepted+=1
            for trial in physical_programs(puzzle,graph,hints):
                if len(trial)<len(best):best=trial
        if len(graph)==before:break
    return best,accepted


# ===== search/reroot.py =====
def invert(value, child, recipe):
    op,a,b=recipe
    if a==b:return None
    other=b if a==value else a
    if op=="+":return "-",child,other
    if op=="*":return "/",child,other
    if op=="-":return ("+",child,b) if a==value else ("-",a,child)
    return ("*",child,b) if a==value else ("/",a,child)


def reroot_jobs(puzzle,graph,depth=4,cap=360):
    starts,goals,_=puzzle
    original=list(graph)
    outgoing=defaultdict(list)
    for z,r in graph.items():
        for a in set(r[1:]):
            if a in graph:outgoing[a].append(z)
    # A pivot is temporarily free. Price the entire remaining target graph;
    # this includes every consumer of the node whose computation is reversed.
    options=[]
    for root in graph:
        stack=[(root,{})]
        while stack:
            v,edits=stack.pop()
            for child in outgoing[v]:
                inverse=invert(v,child,graph[child])
                if inverse is None:continue
                rotated={**edits,v:inverse}
                candidate={**graph,**rotated}
                try:order=schedule((*starts,child),goals,candidate)
                except ValueError:continue
                budget=len(original)-len(order)
                if budget>=2:
                    free=set(starts)
                    for n in order:
                        _,a,b=candidate[n]
                        if a in free and b in free:free.add(n)
                    if len(free)>=len(starts):
                        options.append((child,free,budget,rotated))
                if len(rotated)<depth:
                    stack.append((child,rotated))
    # Drop dominated queries only when their rotation edits are identical.
    options.sort(key=lambda item:(-item[2],-len(item[1]),len(item[3])))
    return options[:cap]


def optimize_reroot(puzzle,seeds,engine,sweeps):
    starts,goals,limit=puzzle
    best=min(seeds,key=len)
    graph=to_graph(starts,best)
    hints={v:i for i,v in enumerate(graph)}
    accepted=0
    examined=0
    for _ in range(sweeps):
        seq=schedule(starts,goals,graph,tuple(graph))
        graph={v:graph[v] for v in seq}
        engine.build([*starts,*seq],limit)
        jobs=[(r[0],f,b,{}) for r,f,b in branch_cuts(starts,goals,graph,seq) if b>=2]
        jobs+=reroot_jobs(puzzle,graph)
        examined+=len(jobs)
        choices=[]
        for begin in range(0,len(jobs),64):
            chunk=jobs[begin:begin+64]
            indexed=engine.find([j[:3] for j in chunk],deep=False,indices=True)
            for i,edits in indexed:
                _,free,budget,rotated=chunk[i]
                choices.append((budget-len(edits),{**rotated,**edits}))
        for gain,edits in sorted(choices,key=lambda o:-o[0]):
            candidate={**graph,**edits}
            try:
                seq=schedule(starts,goals,candidate,tuple(graph))
            except (ValueError,KeyError):continue
            if len(seq)>=len(graph):continue
            graph={v:candidate[v] for v in seq}
            accepted+=1
            for pr in physical_programs(puzzle,graph,hints):
                if len(pr)<len(best):best=pr
        if not choices:break
    return best,accepted,examined


# ===== search/guided.py =====
def guide_neighborhood(graph, root, hub, radius=2):
    neighbours=defaultdict(set)
    for value,(_,a,b) in graph.items():
        neighbours[value].update((a,b))
        neighbours[a].add(value)
        neighbours[b].add(value)
    front={root,hub}
    visited=set(front)
    for _ in range(radius):
        front={v for x in front for v in neighbours.get(x,())}-visited
        visited.update(front)
    return visited


def guided_exchanges(puzzle, program, root, hub, coefficient, method):
    starts, targets, _=puzzle
    best=program
    graph=to_graph(starts,program)
    hints={v:i for i,v in enumerate(graph)}
    champion=graph
    rng=np.random.default_rng((root+hub+coefficient*1009)%2**32)
    seen=set()
    fixed=set(targets)
    for turn in range(8 if method=="share" else 4):
        order=schedule(starts,targets,graph,tuple(hints))
        graph={v:graph[v] for v in order}
        seen.add(frozenset(graph))
        values,ids,n,regular,gen,con=arithmetic_hypergraph(puzzle,graph)
        candidates=[x for x in order if x not in fixed]
        if not len(gen) or not candidates:break
        local=guide_neighborhood(graph,root,hub)
        pairs=[]
        for i,v in enumerate(candidates):
            parents=[p for p in graph[v][1:] if p in graph and p not in fixed]
            # Unrelated vertices consuming the same helper can disappear together.
            for j in (1,2+coefficient%5,int(rng.integers(2,12))):
                if i+j<len(candidates):
                    pairs.append((v,candidates[i+j]))
            pairs.extend((v,p) for p in parents)
            pairs.append((v,v))
        rng.shuffle(pairs)
        pairs=sorted(pairs,key=lambda ab:-(int(ab[0] in local)+int(ab[1] in local)))
        pairs=pairs[:min(len(pairs),max(96,len(candidates)*3))]
        edges=np.concatenate((regular,gen,con))
        inputs=np.array([ids[v] for v in starts],np.int32)
        goals=np.array([ids[v] for v in targets],np.int32)
        options=[]
        arr=np.array([(ids[a],ids[b]) for a,b in pairs],np.int32)
        for part in np.array_split(arr,3):
            if not len(part):continue
            size,w,used,_=find_exchange(regular,gen,con,edges,n,len(values),inputs,goals,part,12,len(graph))
            if size>len(graph):continue
            candidate={}
            for k in np.flatnonzero(used & (w>=0)):
                z,a,b,op=edges[w[k]]
                candidate[values[z]]= ("+-*/"[op],values[a],values[b])
            if frozenset(candidate) not in seen:options.append(candidate)
        if not options:
            graph=champion
            if turn>=3:break
            continue
        graph=min(options,key=len)
        for trial in physical_programs(puzzle,graph,hints):
            if len(trial)<len(best):
                best=trial
                champion=graph
    return best


def local_constant(x,free):
    if x in free:return {}
    for a in sorted(free):
        if x>a and x-a in free:return {x:("+",a,x-a)}
        if x+a in free:return {x:("-",x+a,a)}
        if x%a==0 and x//a in free:return {x:("*",a,x//a)}
        if x*a in free:return {x:("/",x*a,a)}
    return None


def guided_subgoals(value, free, budget, limit, hub, coefficient):
    """Price an explicit affine exterior before solving its interior on the GPU."""
    forms=[(value,{})]
    for x in dict.fromkeys((hub,coefficient)):
        if x<=0 or x>limit:continue
        known=local_constant(x,free)
        if known is None:continue
        for q,op,a,b in ((value-x,"+",value-x,x),(value+x,"-",value+x,x),(x-value,"-",x,x-value)):
            if 0<q<=limit and q!=value and q not in known:
                forms.append((q,{**known,value:(op,a,b)}))
        if x<=1:continue
        floor=value//x
        for q in (floor-1,floor,floor+1,floor+2):
            prod=q*x
            if q<1 or q==value or not 0<prod<=limit:continue
            rest=abs(value-prod)
            tail=dict(known)
            if rest:
                rc=local_constant(rest,free)
                if rc is None:continue
                tail.update(rc)
            if prod not in free:tail[prod]=("*",q,x)
            if rest:tail[value]=("+" if value>prod else "-",prod,rest)
            if q not in tail:forms.append((q,tail))
    return [(q,tail) for q,tail in forms if budget-len(tail)>0]


def focus_gpu(puzzle,program,engine,root,hub,coefficient,method):
    starts,targets,limit=puzzle
    graph=to_graph(starts,program)
    order=schedule(starts,targets,graph,tuple(graph))
    graph={v:graph[v] for v in order}
    hints={v:i for i,v in enumerate(order)}
    cuts=[(v[0],s,k,{}) for v,s,k in branch_cuts(starts,targets,graph,order)]
    if not cuts:return program,0
    nearby=guide_neighborhood(graph,root,hub)
    cuts.sort(key=lambda x:(x[0]!=root,-int(x[0] in nearby),-x[2],x[0]))
    selected=cuts[:2]
    if method=="pivot":
        rotations=reroot_jobs(puzzle,graph,depth=3,cap=160)
        rotations.sort(key=lambda x:(root not in x[3] and x[0]!=root,
                                      -int(hub in x[3]),-x[2],x[0]))
        selected+=rotations[:2]
    best=program
    proposals=[]
    for value,free,budget,rotation in selected:
        if budget<2 or not free:continue
        # Index just the surviving operands. Every stored two-step witness is
        # legal for this cut, including alternate recipes for removed vertices.
        engine.build(sorted(free),limit)
        forms=guided_subgoals(value,free,budget,limit,hub,coefficient)
        for q,tail in forms:
            if q in free:proposals.append((budget-len(tail),{**rotation,**tail}))
            else:
                one=local_constant(q,free)
                if one is not None and len(one)+len(tail)<budget:
                    proposals.append((budget-len(one)-len(tail),{**rotation,**one,**tail}))
        searchable=[(q,t) for q,t in forms if q not in free and budget-len(t)>=2]
        jobs=[(q,free,budget-len(t)) for q,t in searchable]
        for j,ed in engine.find(jobs,deep=True,indices=True):
            tail=searchable[j][1]
            edits={**ed,**tail}
            proposals.append((budget-len(edits),{**rotation,**edits}))
        for gain,_,ed in engine.lookup_nearest([(value,free,budget)]):
            proposals.append((gain,{**rotation,**ed}))
    for _,ed in sorted(proposals,key=lambda z:-z[0]):
        candidate={**graph,**ed}
        try:seq=schedule(starts,targets,candidate,tuple(graph))
        except (ValueError,KeyError):continue
        if len(seq)>=len(graph):continue
        graph={v:candidate[v] for v in seq}
        for trial in physical_programs(puzzle,graph,hints):
            if len(trial)<len(best):best=trial
    return best,len(selected)
