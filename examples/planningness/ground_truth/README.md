# Navigation policies with known search behavior

Each of the 19 programs is a Python file defining `GeneratedApproach` for DiscWorld. The catalog records the expected algorithm, the parameter that controls its size, and the behavior to check. The expectations come from the programs and their behavioral tests. [Policy catalog](catalog.csv)

| Family | Programs | Size parameter and default |
| --- | --- | --- |
| Worklist | BFS, DFS, iterative-deepening DFS | `depth_limit = 24` edges |
| Worklist | Dijkstra, greedy best-first, A* | `budget = 100` non-stale selections. A* also has `heuristic_weight = 1.0` |
| Sampling | RRT, RRT-Connect | `iterations = 400` random targets, with `seed = 7` |
| Reactive controls | Greedy step, random policy, Bug1, Bug2, potential field | One action per observation |
| Near misses | BFS with a stack, both zero-term A* variants, discarded BFS, BFS without visited, budget one | Each inherits its baseline settings except for the change under test. BFS without visited defaults to depth 4 to bound repeated work |

## Run a program through the analyzer

The BFS walkthrough follows the queue from its first selection through interventions, environment grounding, and frozen validation in the Desktop checkout. [Run the BFS experiment](BFS_WALKTHROUGH.md)

From the repository root, this command runs Bug2 and writes its frozen explanation and report. Substitute any program name from the catalog.

```sh
.venv/bin/python -m robocode.planning_explanations.search \
  --source examples/planningness/ground_truth/bug2.py --source-domain disc \
  --development 1:0,3:1 --validation 3:100 --output-dir outputs/ground-truth/bug2
```

The loader follows imports of sibling Python files. To vary a dial in a new analyzer input, place a small policy file beside the others. For example, this defines A* with eight selections and a weaker admissible heuristic.

```python
from astar import GeneratedApproach as AStar


class GeneratedApproach(AStar):
    budget = 8
    heuristic_weight = 0.5
```

## What the programs do

- **Grid searches** plan at reset on a 10 × 10 grid. Each traversable square clears the robot-inflated discs. BFS and the depth-first variants use four neighbors. The stack mutation keeps BFS's mark-on-discovery rule. The standalone DFS reopens a cell reached at a shallower depth, and IDDFS starts with a fresh frontier and depth table each pass. The priority searches add diagonals of cost √2. They break equal priorities by accumulated cost and then by cell coordinates. A* scales Euclidean distance to the goal. Weights from 0 to 1 give admissible heuristics.
- **Sampling searches** operate in continuous space. Each extension starts from the nearest node, moves up to 0.25 units, and checks the whole edge for collision. RRT samples the goal with probability 0.15. RRT-Connect alternates trees and repeatedly extends the opposite tree within the same iteration. Both return an empty path when the iteration budget runs out before a connection.
- **Plan use** is directly observable. The planners cache a completed path at reset and follow its waypoints. An empty path produces zero motion. The discarded-search program runs BFS at reset, drops the returned path, and steers directly toward the current goal on every action.
- **Bug1 and Bug2** are four-connected grid versions. Both physically follow a wall using adjacent-cell occupancy and a heading. Bug1 records the closest cell visited during a full boundary circuit, returns to it, and resumes goal seeking. Bug2 leaves at a cell on its original discrete start–goal line that lies closer to the goal than the hit cell and has a free next step. It computes individual line cells as needed. Both use constant navigation memory.
- **Budget one** selects only the start, even when its neighbors enter the frontier. The zero-`g` A* variant removes path cost from the primary priority and preserves the same tie rule as greedy best-first.

## Verify the ground truth

```sh
.venv/bin/python -m pytest -q tests/planning_explanations/test_ground_truth.py
```

The tests compare expansion order and weighted path cost, exercise the depth and budget cutoffs, and change a discarded plan to check its effect on actions. On a four-cell corridor, ordinary BFS and BFS without visited return the same route. BFS without visited expands the start twice. On a straight route blocked by one disc, greedy steering stalls while both Bug policies reach the goal. The tests check where each enters and leaves wall following and replay every catalog entry through the policy loader. [Behavioral tests](../../../tests/planning_explanations/test_ground_truth.py)
