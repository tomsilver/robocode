# Running the BFS ground-truth experiment

The experimental input is `bfs.py` and its imported siblings. The first row of `catalog.csv` supplies the expected result for comparison. The analyzer receives the source and simulator observations. It does not read the catalog.

## 1. Select the source and the analyzer

Run these blocks in one shell in the Desktop checkout. The policy, analyzer, and generated report will all come from this checkout.

```sh
cd "$HOME/Desktop/robocode"
export PYTHONPATH="$PWD/src"
bfs_src=examples/planningness/ground_truth/bfs.py
bfs_out=outputs/ground-truth/bfs-plan-use
```

## 2. Establish the expected behavior

```sh
.venv/bin/python -m pytest -q \
  tests/planning_explanations/test_ground_truth.py::test_fifo_and_lifo \
  'tests/planning_explanations/test_ground_truth.py::test_depth_dial_and_shallower_revisits[bfs]' \
  'tests/planning_explanations/test_ground_truth.py::test_policy_loader_preserves_actions[bfs]'
```

These tests check breadth-first order and unique expansion on a branching grid, the depth cutoff on a known route, and agreement between plain and instrumented actions. The default depth limit is 24 edges. The cutoff test uses a four-edge route that fails at limit three and succeeds at limit four.

## 3. Follow one policy episode

1. `DiscWorld.reset((obstacle_count, seed))` returns the robot position, goal and discs. The runner constructs `GeneratedApproach` and calls `reset(state, info)` once.
2. The inherited `WaypointPolicy.reset` calls `GridPolicy.plan`. It maps the robot and goal to cells in a 10 × 10 grid, builds the free-cell predicate and calls `GeneratedApproach.find_path(start, goal, free)` if both endpoint cells are free.
3. `find_path` starts with `deque([start])`. At `while frontier`, `take` calls `popleft()`. The policy tests the selected cell for the goal, then checks the depth limit. Below the limit it inspects the four cardinal neighbors, records depth and parent on first discovery, and appends each new free cell. On success, `path_to` follows parent links back to the start.
4. `GridPolicy.plan` converts the route to cell centers and appends the exact physical goal. `reset` stores the waypoints in `self.path`. The runner then alternates `get_action(state)` and `DiscWorld.step(action)`. Each action steers toward the next waypoint. Search runs at initialization. [BFS loop](bfs.py) · [Grid conversion and controller](navigation.py)

To see the queue before its first five selections on development case `1:0`, run this optional trace.

```sh
.venv/bin/python - <<'PY'
from itertools import islice
from pathlib import Path
from robocode.planning_explanations.search.policy_domains import DiscWorld
from robocode.planning_explanations.search.policy_runner import (
    PolicyProgram, local_modules, observe_episode,
)

source = Path("examples/planningness/ground_truth/bfs.py")
program = PolicyProgram(source.read_text(), modules=local_modules(source))
episode = observe_episode(program, DiscWorld(), (1, 0))
run = next(r for r in episode.calls[0].runs
           if program.sites[r.site]["function"] == "GeneratedApproach.find_path")
for _, frame in islice(run.capture.frames(), 5):
    head = frame["frontier"][0]
    print(head, frame["depth"][head], list(frame["frontier"]))
PY
```

The selected cells begin `(1,1), (2,1), (0,1), (1,2), (1,0)` at depths `0, 1, 1, 1, 1`.

## 4. Run discovery, freeze, and held-out validation

```sh
.venv/bin/python \
  -m robocode.planning_explanations.search \
  --source "$bfs_src" --domain disc \
  --development 1:0,3:1,5:2 --validation 3:100,15:101,20:102 \
  --output-dir "$bfs_out"
```

The case format is `obstacle_count:seed`. This is the repository's standard baseline split. The single command calls the following stages.

| Stage | What happens on BFS |
| --- | --- |
| Load | `run_policy_suite` uses `local_modules` to include `grid_search.py` and `navigation.py`. `PolicyProgram` compiles the plain and instrumented versions. |
| Discover and run Check 1 | `discover_policy` calls `observe_episode` on development cases. It compares actions and proposes explanations for recorded loop states. It replays the ordinary traces, then applies matching edits to the live queue or depth table and the reference search. The edits test whether a candidate predicts the changed execution. |
| Check physical meaning and plan use | Check 2 compares the actual input with the grid root, seeks one physical witness per allowed move and compares the grid and task goal labels on observed states. The plan-use analysis tests the effects of changing the stored plan. |
| Freeze and validate | The CLI saves the surviving development explanations, selection, and available interpretation and readout rules in `bfs/frozen.json` before running the validation cases. `validate_policy` replays the frozen explanations and applicable probes. `save_policy_report` writes the results. |

## 5. Compare the report with ground truth

```sh
cat "$bfs_out/summary.md"
sed -n '1,60p' "$bfs_out/bfs/report.md"
```

Look in **Preselected explanations** for `fifo`, four neighbors, goal test on selection, and first-discovery updates. Under **Search parts, per validation episode**, look for one search at reset and zero re-expansions. The baseline tried 60 explanations for the frontier loop. Two matched ordinary development traces and one survived the development probes. It passed Check 1 on all three validation cases.

| Validation case | Distinct expanded cells including start | Effort beyond start | Max expanded depth | Solved |
| --- | ---: | ---: | ---: | --- |
| `3:100` | 79 | 78 | 14 | Yes |
| `15:101` | 56 | 55 | 14 | Yes |
| `20:102` | 49 | 48 | 16 | Yes |

An independent count of actual `neighbors(current, CARDINAL)` calls during plain policy reset gave the same three expansion counts, with every cell unique. The 0.81% mean planning rate reflects one searching reset per episode followed by many action calls.

Under **Environment grounding**, the candidate has physical witnesses for the four cardinal moves. Its goal cell covers a larger region than the task accepts. On held-out seed 100 the robot enters cell (8, 8) at step 112 while the task goal label is false. Check 2 rejects that grid interpretation. Check 1 still recognizes BFS and the plan-use analysis measures its effect on actions.

The **followed-plan share** is 100% in each held-out episode. Under **Search → stored plan → later action**, inspect case `3:100`. Removing cell `(1, 2)` from the frontier changes the route to the same goal. At action call 5, installing the predicted route alone reproduces the edited action, and restoring the original route restores the ordinary action. The 117 action calls in that episode follow this verified plan.

## 6. Reproduce the result from the frozen bank

```sh
.venv/bin/python \
  -m robocode.planning_explanations.search \
  --source "$bfs_src" --domain disc --frozen "$bfs_out/bfs/frozen.json" \
  --output-dir outputs/ground-truth/bfs-plan-use-replay

.venv/bin/python - "$bfs_out/bfs/report.json" outputs/ground-truth/bfs-plan-use-replay/bfs/report.json <<'PY'
import json
import sys
from pathlib import Path

original, replay = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
assert original["fingerprint"] == replay["fingerprint"]
assert original["validation"] == replay["validation"]
print("Frozen bank and held-out evidence match.")
PY
```

The frozen bank determines the validation cases and limits. The comparison reads both reports as JSON and checks all held-out evidence. The discovery audit is available in the original run.

For a depth experiment, keep the layouts fixed, give each `depth_limit` variant its own source and output directory, and run discovery for each source. These baseline runs reached expanded depths 14–16, so they do not exercise the default cutoff of 24. If the baseline informs changes to the checker, select new validation seeds before evaluating those changes.
