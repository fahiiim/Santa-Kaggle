from collections import deque
import itertools

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

def solve_exact_bfs(seeds, targets, limit=1000000, max_depth=8):
    """Find provably minimal program to produce all targets from seeds using BFS."""
    target_set = set(targets) - set(seeds)
    if not target_set:
        return []
        
    # State: (tuple of available numbers in registers, list of instructions, remaining targets)
    # To avoid huge state space, registers is a frozen set of available numbers
    start_nums = tuple(seeds)
    queue = deque([(start_nums, [], frozenset(target_set))])
    visited = {}
    visited[(frozenset(start_nums), frozenset(target_set))] = 0
    
    while queue:
        nums, instrs, remaining = queue.popleft()
        
        if len(instrs) >= max_depth:
            continue
            
        n_regs = len(nums)
        # Try all pairs of registers
        for i in range(n_regs):
            for j in range(n_regs):
                a, b = nums[i], nums[j]
                
                ops = []
                # +
                if a + b <= limit:
                    ops.append(('+', a + b, i, j))
                # -
                if a > b:
                    ops.append(('-', a - b, i, j))
                # *
                if a * b <= limit and a > 1 and b > 1: # avoid trivial 1*x
                    ops.append(('*', a * b, i, j))
                # /
                if b > 0 and a % b == 0 and b > 1: # avoid trivial x/1
                    ops.append(('/', a // b, i, j))
                elif b > 0 and a % b == 0 and b == 1 and a not in nums:
                    ops.append(('/', a // b, i, j))
                elif a == b and 1 not in nums: # produce 1
                    ops.append(('/', 1, i, j))
                    
                for op, val, reg_a, reg_b in ops:
                    new_remaining = remaining - {val}
                    new_instr = instrs + [(op, reg_a, reg_b, n_regs, val)]
                    
                    if not new_remaining:
                        return new_instr
                        
                    new_nums = nums + (val,)
                    state_key = (frozenset(new_nums), new_remaining)
                    
                    if state_key not in visited or visited[state_key] > len(new_instr):
                        visited[state_key] = len(new_instr)
                        queue.append((new_nums, new_instr, new_remaining))
                        
    return None

if __name__ == '__main__':
    # Test scored_0883: seeds=[10], targets=[6, 9, 11, 13]
    res = solve_exact_bfs([10], [6, 9, 11, 13], 100000, 7)
    if res:
        print(f"scored_0883 solved in {len(res)} steps:")
        for op, a, b, d, val in res:
            print(f"  {op} r{a} r{b} -> {val}")
    else:
        print("No solution found within depth limit")
