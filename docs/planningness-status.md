# Planningness scorer status

The original scorer review was on 27 November 2026. The linked RRT experiments from 22 December 2026 used the earlier paired-execution protocol. “The abstract tree plan” here means the method described in [abstract-tree-analyzer.md](abstract-tree-analyzer.md), especially its formal model and method-comparison table.

The analyzer tests whether a policy performs search, measures its effort and separately tests whether its result affects actions. Check 2 requires a matching root, one real segment per abstract action and a search goal that corresponds to the task's goal. [Method](trace-and-intervention-pipeline.md#6-check-2-tests-what-the-search-means-in-the-environment)

Cross-call attribution and RRT support extend the original best-first-search formulation. Explanation proposals come from enumeration and numerical fitting; the method's agent proposer is not implemented.

**How it currently works**

1. **Record policy execution.** Run `GeneratedApproach.reset()` and `get_action()`, recording every `while`, outermost `for`, self-recursive function, and recognized library search call. Imported sibling Python modules are included. A simulated clock makes deadline-driven code reproducible; plain, counting, and analyzed executions must produce identical actions. [Recorder](../src/robocode/planning_explanations/search/policy_runner.py)
2. **Fit explanations on development episodes.** Infer variable bindings and search ingredients from recorded values. Supported families are 2-D grid searches (A*, Dijkstra, FIFO/LIFO variants) and RRT/RRT-Connect over 2–16-dimensional points. Replay the abstract engine against each recorded checkpoint. [Discovery](../src/robocode/planning_explanations/search/policy_discovery.py)
3. **Intervene, select, and freeze.** Grid probes drop/clear frontier entries, raise costs, or induce detours. RRT probes move a tree node. Reject explanations that fail the checks; select the survivor with greatest development mean effort per run. Freeze explanations and plan-readout rules before held-out execution. Default limits include 6,000 candidates and eight probed runs per part per episode. [Grid checks](../src/robocode/planning_explanations/search/policy_verify.py), [RRT checks](../src/robocode/planning_explanations/search/policy_rrt_plans.py)
4. **Validate and test use.** Repeat matching and sampled probes on held-out episodes without refitting. For cached plans, compare four policy copies: ordinary, search-edited, changed-plan-only, and search-edited with the original plan restored. A witness requires the plan to carry the action change; replays last at most 32 action calls on the ordinary observations. [Causal checks](../src/robocode/planning_explanations/search/policy_causality.py)

**Single-tree RRT.** A nonempty simulator segment must realize a newly admitted directed edge. A missing abstract goal binding leaves the interpretation unresolved.

**RRT-Connect.** A physical segment can witness a newly admitted edge in either tree, facing away from the start or toward the opposing root. A connected path is unnecessary for that witness.

**Check 2 goal agreement.** For a point-target task the search goal must equal the projected task target on each planning call. For a predicate task the abstract and native goal labels must agree on observed states. Either form of goal agreement can be checked in an episode that ends short of the goal. [Assumption A29](abstract-tree-analyzer.md#environment-grounding)

In the KinDER reachability example the search exhausts its frontier and exposes four witnessed moves. Its explanation has no goal predicate, so Check 2 is unresolved. The carry search has a goal cell. A witnessed disagreement with the simulator task predicate rejects that interpretation. [KinDER regression](../tests/planning_explanations/test_search_policy.py)

**What the score means**

There is no completed universal scalar named `planningness`: that report field remains `None`. The useful outputs are planning rate, effort per searching decision, depth, causal-use evidence, and task success. [Report definitions](../src/robocode/planning_explanations/search/policy_report.py)

For a grid run, `M = max(distinct expanded cells − 1, 0)`. For RRT, `M = nodes added during the loop`, excluding pre-existing nodes. A searching decision is a policy call containing a supported run with `M > 0`; reset counts as a call. Per episode:

- `planning_rate = searching decisions / all calls`
- `prev_planning_score = sum(M) / all calls`
- `followed_plan_share` reports witnessed plan following, with a separate maximum including unresolved cases.

**Effort is not gated on proven plan use.** A policy that searches and discards its result can have positive `prev_planning_score`. Immediate action sensitivity also receives attributed effort without the full cached-plan mediation test. Detected unknown searches withhold totals and expose explained-only lower bounds. Rates and scores average episodes equally; per-decision statistics pool decisions. Grid cells and RRT nodes are different units, even though accounting can sum them. [Accounting](../src/robocode/planning_explanations/search/policy_discovery.py)

**Where alignment stops**

| Requirement | Current status |
| --- | --- |
| Development proposals, frozen explanations, held-out checks and interventions | Implemented, with bounded candidate and probe budgets. |
| Abstract execution predicts the next state independently | Mostly true for grids; legacy tagged-heap tie handling reads the next snapshot. RRT conditions on observed targets, growth/blocking outcomes, and partial-step endpoints. |
| Predict the policy’s output | Full grid-path readouts predict the edited plan. Smoothed grid and RRT readouts only constrain it to the edited tree path, then use the observed plan in mediation tests. |
| Environment consistency | Checks the root and task goal at the planner's abstraction and requires one executed witness per action across runs of each frozen explanation. |
| Explicit reactive explanation | Missing. “No search” uses bounded worklist heuristics; recursive DFS without backtracking and some hidden deterministic worklists can still receive false zeros. |
| Method’s single planningness score | Adapted into separate effort and use metrics; explanations are selected per part, and RRT uses a different effort unit. |

The implementation evidence is in [grid replay](../src/robocode/planning_explanations/search/policy_verify.py), [RRT replay](../src/robocode/planning_explanations/search/policy_rrt.py), [readouts](../src/robocode/planning_explanations/search/policy_causality.py), and [worklist detection](../src/robocode/planning_explanations/search/policy_worklist.py).

**What remains, in priority order**

1. **Complete the validity contract.** Extend automatic physical interpretation to more representation families and remove tie peeking. Explicitly distinguish fully predictive explanations from RRT’s conditional replay and partial plan readouts.
2. **Broaden causal coverage:** support plans with four or more coordinates, choices between candidate plans, and effects beyond cached planar movement. The current plan reader accepts only 2-D points and 3-D poses; unsupported plans can therefore show zero followed-plan share despite real planning.

   - [ ] **Test plan use across search retries.** On the three held-out IDDFS seeds, all 19 edits to individual DFS passes left the final stored route identical. Try a different neighbor order across all retries in one planning call, with the same start, goal, and obstacles. If this produces a different route, use the existing plan-only and restoration checks to test whether it caused a different action. Attribute a witness to the whole call. If every edit yields the original route, keep plan use unresolved.

3. **Broaden search coverage:** handle opaque tree objects, hidden deterministic worklists, recursive search, library internals, changing RRT parameters, and connect phases with different step rules. Add domain adapters beyond the existing planar environment assumptions.
4. **Strengthen evaluation:** replace the three default held-out episodes with the proposed independent, stratified suite; the existing design document records author exposure to one current seed. Increase probe coverage and report uncertainty. Keep grid and RRT effort separate when comparing policies.
5. **Synchronize documentation.** Update historical scope statements when the supported representations and environmental assumptions change.

The [grounding tests](../tests/planning_explanations/test_policy_grounding.py) exercise goal disagreement, multi-step action witnesses, separate trials and missing evidence.
