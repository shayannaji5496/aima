import heapq
from collections import deque
from abc import ABC, abstractmethod
import sys

class State(ABC):
    @abstractmethod
    def is_goal(self): pass
    @abstractmethod
    def __eq__(self, other): pass
    @abstractmethod
    def __hash__(self): pass

class Problem(ABC):
    def __init__(self, initial_state):
        self.initial_state = initial_state
    @abstractmethod
    def goal_test(self, state): pass
    @abstractmethod
    def actions(self, state): pass
    @abstractmethod
    def result(self, state, action): pass

class TowerOfHanoiState(State):
    def __init__(self, pegs):
        self.pegs = pegs

    def is_goal(self):
        total_disks = sum(len(p) for p in self.pegs)
        return len(self.pegs[-1]) == total_disks

    def __eq__(self, other):
        return isinstance(other, TowerOfHanoiState) and self.pegs == other.pegs

    def __hash__(self):
        return hash(tuple(tuple(peg) for peg in self.pegs))

    def __repr__(self):
        return str(self.pegs)

class TowerOfHanoi(Problem):
    def __init__(self, n_disks):
        initial_state = TowerOfHanoiState([list(range(n_disks, 0, -1)), [], []])
        super().__init__(initial_state)
        self.n_disks = n_disks

    def goal_test(self, state):
        return state.is_goal()

    def actions(self, state):
        actions = []
        for i, src in enumerate(state.pegs):
            if not src: continue
            for j, dest in enumerate(state.pegs):
                if i == j: continue
                if not dest or src[-1] < dest[-1]:
                    actions.append((i, j))
        return actions

    def result(self, state, action):
        from_peg, to_peg = action
        new_pegs = [peg[:] for peg in state.pegs]
        disk = new_pegs[from_peg].pop()
        new_pegs[to_peg].append(disk)
        return TowerOfHanoiState(new_pegs)

class Node:
    def __init__(self, state, parent=None, action=None, path_cost=0):
        self.state = state
        self.parent = parent
        self.action = action
        self.path_cost = path_cost
        self.depth = 0
        if parent:
            self.depth = parent.depth + 1

    def __lt__(self, other):
        return self.path_cost < other.path_cost

    def expand(self, problem):
        children = []
        for action in problem.actions(self.state):
            next_state = problem.result(self.state, action)
            children.append(Node(next_state, self, action, self.path_cost + 1))
        return children

    def get_path(self):
        node, path = self, []
        while node:
            path.append(node)
            node = node.parent
        return list(reversed(path))

def print_result(algorithm_name, node, expanded_nodes):
    if node:
        path = node.get_path()
        print(f"--- {algorithm_name} Solution ---")
        print(f"Steps: {len(path) - 1}")
        print(f"Nodes Expanded: {expanded_nodes}")
        print("-" * 40)
    else:
        print(f"--- {algorithm_name}: No Solution Found ---")

def bfs(problem):
    node = Node(problem.initial_state)
    if problem.goal_test(node.state):
        return node, 0
    
    frontier = deque([node])
    explored = set()
    expanded_count = 0
    
    while frontier:
        node = frontier.popleft()
        explored.add(node.state)
        expanded_count += 1
        
        for child in node.expand(problem):
            if child.state not in explored and child not in frontier:
                if problem.goal_test(child.state):
                    return child, expanded_count
                frontier.append(child)
    return None, expanded_count

def dfs(problem):
    node = Node(problem.initial_state)
    if problem.goal_test(node.state):
        return node, 0
    
    frontier = [node]
    explored = set()
    expanded_count = 0
    
    while frontier:
        node = frontier.pop()
        
        if problem.goal_test(node.state):
            return node, expanded_count

        if node.state not in explored:
            explored.add(node.state)
            expanded_count += 1
            for child in reversed(node.expand(problem)):
                if child.state not in explored:
                    frontier.append(child)
    return None, expanded_count

def dls(problem, limit):
    return recursive_dls(Node(problem.initial_state), problem, limit, set())

def recursive_dls(node, problem, limit, explored_path_hashes):
    node_hash = hash(node.state)
    if node_hash in explored_path_hashes:
        return 'cutoff', 0 
    
    if problem.goal_test(node.state):
        return node, 0
    elif limit == 0:
        return 'cutoff', 0
    else:
        cutoff_occurred = False
        total_expanded = 1
        explored_path_hashes.add(node_hash)
        
        for child in node.expand(problem):
            result, count = recursive_dls(child, problem, limit - 1, explored_path_hashes)
            total_expanded += count
            if result == 'cutoff':
                cutoff_occurred = True
            elif result is not None:
                return result, total_expanded
        
        explored_path_hashes.remove(node_hash)
        return ('cutoff', total_expanded) if cutoff_occurred else (None, total_expanded)

def ids(problem):
    depth = 0
    total_expanded_cumulative = 0
    while True:
        result, count = dls(problem, depth)
        total_expanded_cumulative += count
        if result != 'cutoff':
            return result, total_expanded_cumulative
        depth += 1
        if depth > 50:
            return None, total_expanded_cumulative

def ucs(problem):
    node = Node(problem.initial_state)
    counter = 0
    frontier = [(0, counter, node)]
    explored = set()
    expanded_count = 0
    
    while frontier:
        cost, _, node = heapq.heappop(frontier)
        
        if problem.goal_test(node.state):
            return node, expanded_count
        
        if node.state not in explored:
            explored.add(node.state)
            expanded_count += 1
            
            for child in node.expand(problem):
                if child.state not in explored:
                    counter += 1
                    heapq.heappush(frontier, (child.path_cost, counter, child))
    return None, expanded_count

def heuristic(node, problem):
    goal_peg_index = 2 
    current_pegs = node.state.pegs
    misplaced = 0
    for i, peg in enumerate(current_pegs):
        if i != goal_peg_index:
            misplaced += len(peg)
    return misplaced

def greedy_bfs(problem):
    node = Node(problem.initial_state)
    h_n = heuristic(node, problem)
    counter = 0
    frontier = [(h_n, counter, node)]
    explored = set()
    expanded_count = 0
    
    while frontier:
        _, _, node = heapq.heappop(frontier)
        
        if problem.goal_test(node.state):
            return node, expanded_count
        
        if node.state not in explored:
            explored.add(node.state)
            expanded_count += 1
            
            for child in node.expand(problem):
                if child.state not in explored:
                    counter += 1
                    h_child = heuristic(child, problem)
                    heapq.heappush(frontier, (h_child, counter, child))
    return None, expanded_count

def a_star(problem):
    node = Node(problem.initial_state)
    g_n = node.path_cost
    h_n = heuristic(node, problem)
    f_n = g_n + h_n
    
    counter = 0
    frontier = [(f_n, counter, node)]
    explored = set()
    expanded_count = 0
    
    while frontier:
        _, _, node = heapq.heappop(frontier)
        
        if problem.goal_test(node.state):
            return node, expanded_count
        
        if node.state not in explored:
            explored.add(node.state)
            expanded_count += 1
            
            for child in node.expand(problem):
                if child.state not in explored:
                    counter += 1
                    g_child = child.path_cost
                    h_child = heuristic(child, problem)
                    f_child = g_child + h_child
                    heapq.heappush(frontier, (f_child, counter, child))
    return None, expanded_count

if __name__ == "__main__":
    n = 3
    print(f"Solving Tower of Hanoi with {n} disks...\n")
    problem = TowerOfHanoi(n_disks=n)

    algorithms = [
        ("BFS", bfs),
        ("DFS", dfs),
        ("IDS", ids),
        ("UCS", ucs),
        ("Greedy Best-First", greedy_bfs),
        ("A*", a_star)
    ]

    for name, algo in algorithms:
        try:
            result_node, expanded = algo(problem)
            print_result(name, result_node, expanded)
        except Exception as e:
            print(f"Error in {name}: {e}")