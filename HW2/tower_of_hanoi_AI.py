from abc import ABC, abstractmethod

class State(ABC):
    
    @abstractmethod
    def is_goal(self):
        pass
    
    @abstractmethod
    def __eq__(self, other):
        pass
    
    @abstractmethod
    def __hash__(self):
        pass

    @abstractmethod
    def display(self):
        pass


class Problem(ABC):

    def __init__(self, initial_state):
        self.initial_state = initial_state

    @abstractmethod
    def goal_test(self, state):
        pass

    @abstractmethod
    def actions(self, state):
        pass

    @abstractmethod
    def result(self, state, action):
        pass


class TowerOfHanoiState(State):
    def __init__(self, pegs):
        self.pegs = pegs

    def is_goal(self):
        return len(self.pegs[-1]) == sum(len(peg) for peg in self.pegs)

    def __eq__(self, other):
        return isinstance(other, TowerOfHanoiState) and self.pegs == other.pegs

    def __hash__(self):
        return hash(tuple(tuple(peg) for peg in self.pegs))

    def display(self):
        print(self.pegs)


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
            if not src:
                continue
            for j, dest in enumerate(state.pegs):
                if i == j:
                    continue
                if not dest or src[-1] < dest[-1]:
                    actions.append((i, j))
        return actions

    def result(self, state, action):
        from_peg, to_peg = action
        new_pegs = [peg[:] for peg in state.pegs]
        disk = new_pegs[from_peg].pop()
        new_pegs[to_peg].append(disk)
        return TowerOfHanoiState(new_pegs)
    

if __name__ == "__main__":
    problem = TowerOfHanoi(n_disks=3)
    state = problem.initial_state
    state.display()

    print("Possible actions:", problem.actions(state))

    new_state = problem.result(state, (0, 2))
    new_state.display()