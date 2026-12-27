# rsi-programmer

BSD-3-Clause software, copyright Capsize LLC (see [LICENSE](LICENSE)).

## P0 RETRACTION (2026-12-27) — `cc61bca` PROCEED is retracted

The "Spark 1.3 LLM PROCEED" checkpoint below (`cc61bca`: 73/90
accepts, cost ratio 1.108) is **retracted as LLM evidence**. See
`docs/RETRACTION_2026-12-27_inversion_standin.md`.
`rsi_programmer/llm_proposer.py` makes zero LLM calls;
`artifacts/inversion-sealed-20261126/full/run_sealed.py` ran a
classical stand-in: `probe.enumerate_programs` at 300,000 tried
(6x arm `d`'s 50,000) on A6–A8, direct
`LlmBankGenerator._s1_deck() + _s2_deck() + _s3_deck()` lookup on
S1–S3 while arm `d` was hardcoded to skip statement tasks,
`"model": "spark-1.3"` stamps with synthetic `len(prompt)//4`
tokens, and 109.3 s vs. 10.7 s total CPU (10.25x) behind the
1.108 nine-shared-task ratio. Do not cite 73/90 or 1.108 as an
LLM result. The repository is frozen as a negative-result
research archive (all 11 preregistered neural/SNN/evolutionary
tracks failed matched-CPU controls). Reusable artifacts: the
sealed evaluation judge (`llm_judge.py`, `llm_repair.py`,
`cost_ledger.py`; see `docs/SEALED_EVAL_EXTRACTION.md`) and the
`c306986` reference baseline. Preserve all history and negative
evidence; never delete it.

## Commands

- `just setup` — create `.venv`, install requirements, configure a local
  spikeforge source checkout (pass its absolute checkout root as the
  positional argument: `just setup /path/to/spikeforge`).
- `just test` — full unittest suite, run from the repo root.
- `just train` — canonical training run (seed 0, 50 epochs, writes
  `weights/`).

## Conventions

- One class per file, full type hints, 79-column lines. When a limit is
  reached, split the module instead of growing past it.
- `rsi_programmer/lineage.py` is the only sqlite store: a record of
  missions and intent entries. Its schema already carries authority and
  fence terms, and other artefacts persist outside it (weight files via
  `torch.save`, JSON manifests and reports). It replaces the rover
  mission stack the training loops were extracted from; keep training
  runnable without depending on it.
- The engine decides success: a synthesised program counts only when an
  independent semantic checker holds on held-out rows.
  `probe.validate_graph` is structural only (field, type and reference
  shape; it takes no rows). Semantics come from
  `construction_check.check_graph`, `benchmark_v2_runner`'s
  `validate_graph_exact`, sandboxed execution (`sandbox.SandboxRunner`,
  `headless.HeadlessLoop`), the donor `qualify()` gates and dual-backend
  Python/CURLEE held-case acceptance. Learner-reported scores alone
  prove nothing.
- Never commit `weights/*.pt`, lineage databases, or `.venv/`.

## Research tracks

Owner direction (2026-11-01): keep three tracks in this repository and
concentrate new development on the original programmer objective. The current
scope is in `tracks/README.md`; the staged plan is in
`tracks/programmer/README.md`.

- Programmer owns typed program construction, search, graph-execution
  learning, independent checking and bounded learner-improvement research.
  Use the current ANN controller for useful-program trials. Retain completed
  SNN comparisons as evidence; a spiking architecture is not a prerequisite
  for success and another model-family comparison is not the current task.
  A restricted arithmetic construction controller is implemented; its early
  development results do not establish a cost advantage. Restricted Python
  and CURLEE source backends and their first execution checks are implemented.
- Sensing preserves timed sensor/audio prediction and adaptation. Sound
  Companion preserves the native supervised sound-learning application.
  Keep their outcomes separate from programmer capability claims.
- Runtime paths and historical evidence remain stable during this logical
  split. Update `tracks/manifest.json` when adding test modules. Run the
  affected tracks for shared changes; focused track passes do not replace
  existing aggregate or release gates.
- The deployed learner must make its own programming choices and learn
  without an LLM teacher. A pretrained coding model would change that
  research scope and requires an explicit owner decision.
- Owner direction (2026-11-25): RSI Inversion. The programmer track
  proposer is now an LLM: Spark 1.3 background workers supervised by
  the harness. The ANN/SNN construction line is closed (see
  tracks/programmer/feedback-construction-results.md and
  tracks/programmer/scaling-sealed-results.md). Judge infrastructure
  stays the acceptance authority. Research question is now whether
  LLM proposals become verified CURLEE better than enumeration.
  Sensing and Sound Companion tracks are untouched.
- Python and CURLEE execution require independent backend qualification.
  The arithmetic graph sandbox does not establish arbitrary-Python
  isolation, and a CURLEE proof covers only its declared modeled property.

Owner priority (2026-11-01): establish results early. Use bounded development
trials and report actual solve rates and costs before expanding infrastructure.
Retain failed and negative trials. Do not spend
hours on setup while deferring the first learning measurement. The final task
set stays sealed while development choices are made.

Owner correction (2026-11-01): the primary outcome is actual programming in
Python and CURLEE. Do not substitute ANN/SNN comparisons or arithmetic-IR
benchmarks for generated target-language code that checks and executes.
Model comparisons and speed against enumeration are secondary diagnostics,
not prerequisites for target-language work. Preserve their results. Report
the supported language constructs explicitly; arithmetic-only source does
not establish branches, loops, arrays, libraries or general program repair.

Further owner clarification (2026-11-01): demonstrate real programs that
perform useful tasks. Arithmetic wrappers do not meet that requirement.
The first utility experiment learns a composition from 13 integer-list
operations and emits a standalone Python JSON-file CLI plus a bounded CURLEE
processing routine. The emitter supplies primitive implementations, loop
contracts and CLI plumbing. Describe this as library-composition synthesis;
do not claim the learner invented those implementations or can write
arbitrary source. Prioritize additional useful task results over model-family
comparisons or extended setup. Preserve failures and independent execution
checks. CURLEE source remains in its local-only repository; use its existing
resource guard for compiler execution and never modify or publish it here.

Implementation checkpoint (2026-11-01): `statement_*` now constructs a typed
statement tree from individual loop, condition, update and return tokens.
The execution-context development recipe has four of six tasks accepted by
actual Python and CURLEE runs; see `tracks/programmer/statement-results.md`.
Keep the two failures and earlier negative trials visible. Its CLI plumbing,
initial accumulator and source lowering remain supplied code. Do not claim
arbitrary programming, formal compiler qualification or a cost advantage.
The next capability checks are bounded counterexample-guided resynthesis,
new statement structures and useful fragment transfer. Keep held evaluation
rows outside repair/query feedback and preserve the sealed final set.

Subsequent implementation checkpoint (2026-11-01): bounded query-only
resynthesis repaired neither failure. Three condition contexts mined from
four independently qualified programs allowed neural hole filling to repair
both tasks; all six programs passed 40 held Python and CURLEE cases each.
See `tracks/programmer/repair-results.md`. Donor retention and transfer tasks
must remain separately identified. Context mining is classical; neural
context scoring was slower, and the classical hole-search control was much
faster. Do not claim a cost advantage, general programming, learned
abstraction discovery or recursive self-improvement from these results.
Keep actual held rows out of feedback. Check source and recorded executions
before promoting donors; preserve provenance, failed trials and controls.

## Audit checkpoints

Branch-composition checkpoint (2026-11-01): the integrated route accepts
all 11 development tasks, with 40 actual held Python and CURLEE cases per
task. A host-supplied grammar copies two qualified branches and enumerates
add/sub variants; neural token scores choose a shared Int argument. A
positive counter already present in training was separately qualified as
a donor; do not count it as unseen-function success. See
`tracks/programmer/branch-results.md`. The initial condition-first
classical control misses one task; the stronger composition-first control
accepts all 11 on fresh IR rows and is faster in this small experiment.
Controls are held-IR only, while the primary programs have actual target
executions. Do not claim neural superiority, matched-total-cost advantage,
general programming, learned abstraction discovery or recursive
self-improvement. These eleven tasks have been repeatedly used in
development. Next freeze unseen-function evaluation and total-cost
accounting before expanding capacity. Keep the existing sealed set,
all negative trials, donor provenance and held/query separation intact.

Context-repair checkpoint (2026-11-01): bounded visible-query resynthesis
repairs minimum retention and retains maximum and the earlier six
utilities. All eight pass 40 held Python and CURLEE cases each: 8/11 tasks
accepted. See `tracks/programmer/context-repair-results.md`. Three tasks
remain unsolved. Models stay fixed during repair; this is conditioning on
counterexamples, not neural weight adaptation or recursive improvement.
Classical and untrained controls are held-IR checks only; classical also
accepts 8/11. Do not claim a matched-total-cost advantage. The unchanged
package/test sources pass the programmer fast track (100 modules,
669 test definitions by AST count as of 2026-11-06, including the
audit follow-through and execution-feedback modules); other lanes
and tracks were not rerun, and remote CI remains pending. Next test bounded
composition of qualified branch fragments, preserving all failures,
provenance, controls and separation of held data from feedback.

Context-growth checkpoint (2026-11-01): condition filling in the qualified
minimum context constructs maximum, with 40 held Python and CURLEE cases
passing. The retained-model route keeps six old utilities and transfers
maximum, but selects a wrong minimum program: 7/11 accepted. The original
minimum remains separately qualified; never promote the wrong attempt.
See `tracks/programmer/context-growth-results.md`. Controls are held-IR
checks only; primary programs have actual target-language execution.
Classical search accepts 8/11 and constructs maximum much faster. The
next bounded check is visible-query repair of donor retention, preserving
this failure and keeping every held row outside feedback.

Component-transfer checkpoint (2026-11-01): loop-body contexts and wider
search alone still produced 0/5 new programs. A component-preserving
curriculum produced the minimum-with-zero-ceiling program, with 40 actual
Python and CURLEE cases passing. It solves 1/5 new tasks and retains 4/6
earlier utilities; do not replace the previously qualified model. Its
algorithmic components occur inside other teacher functions. This is
component transfer, not algorithm invention or general programming. See
`tracks/programmer/component-results.md`. The new minimum is a qualified
donor; a subsequent maximum candidate fits observed examples only and
requires held target-language execution. Retain all failures, controls,
provenance and the sealed final set.

Stateful development checkpoint (2026-11-01): the qualified frozen learner
solved 0/5 new stateful tasks. Supplied grammar controls passed 40 Python
and CURLEE cases per task; those controls are never neural successes or
library donors. One broader 1,151-function execution curriculum still
solved 0/5 and retained only 5/6 earlier utilities, so do not promote it.
See `tracks/programmer/stateful-results.md`. Preserve the failures. The
maximum and capped-sum tasks share identical initial examples; separate
that ambiguity from construction failure using bounded visible queries.
Keep held rows outside feedback and leave the sealed final set untouched.
The subsequent three-query trial produced no programs for either model.
Its 37-input query pool excluded all 73 prior held inputs. Construction and
transfer of state-dependent updates remain the next gap; broader typed
holes and loop-state features are proposals, not established fixes.

Frozen transfer checkpoint (2026-11-01): the preregistered 18-function bank
accepts 11/18 trained, 14/18 classical and 11/18 untrained programs in both
Python and CURLEE. Every emitted program ran on all 20 held cases per
language. Full measured controller CPU costs are 71.614, 21.127 and 26.600
seconds respectively, including fresh fitting where applicable. Historical
creation of the shared donor library is excluded. See
`tracks/programmer/frozen-transfer-results.md`. No training or cost benefit
is established. Preserve all failures and the original sealed arithmetic
final set. Any solver changes informed by this bank make it development
evidence and require a new frozen bank for subsequent final claims.

List-output development checkpoint (2026-11-01): the first array-statement
ANN constructs 0/3 tasks, as does its untrained control. Three supplied
controls pass 20 Python and CURLEE cases each after qualifying a structural
output-bound invariant. These controls are never neural successes or
donors. The initial guard stop and compiler rejection are retained. See
`tracks/programmer/array-results.md`. The grammar supports one input loop,
conditions and at most two append nodes; source lowering, CLI plumbing and
contracts remain supplied. Partial-program execution features and a wider
search also construct 0/3 for both trained and untrained controllers. The
broader trial reproduces the preceding parameters; retain all three
failures. A fourth supplied two-append control passes 20 cases in both
languages, including 512 outputs from 256 inputs. Qualified neural fragment
transfer or a structural curriculum change remain proposals. No supplied
control is a neural donor.

Owner direction (2026-11-02): measure progress toward general programming
through broader unseen task families, transfer across new combinations,
retention and reduced task-specific host assistance. A growing count of
hand-shaped special cases is insufficient. Do not send Mattermost messages.

Unattended campaign checkpoint (2026-11-02): the first runner campaign
completed both development recipes at 0/3 and stopped NO_MEASURED_GAIN
without opening its audit. See `tracks/programmer/campaign-runner.md`.
The current adapter only supports bounded integer-list programs. Automatic
curriculum invention, fragment-library growth and broader types remain
unimplemented; do not claim this runner establishes generality growth.
Its separate supplied-control checker smoke passes two actual Python and
CURLEE cases, including 512 outputs from 256 inputs, and rejects a wrong
expected output. This is never a neural success or donor. Resource-aborted
full regressions remain incomplete. Preserve checkpoint/source hashes,
sealed audit separation, runtime weight exclusions and memory guards.

Edit-value checkpoint (2026-11-02): frozen-model diagnostics show all three
supplied array witness paths pruned by token or beam ranking; this does not
prove every equivalent solution was pruned. Sixteen teachers are genuinely
nested, while 351 have multiple conditions; preserve that corrected metric.
One goal-conditioned ANN trained on completed successful/failed rollouts
passes 1/6 fresh functions, equal to untrained/classical and incumbent
routes, and 0/3 original rechecks. Actual Python and CURLEE runs qualify the
accepted programs on 20 cases each; the wrong incumbent filter stops after
case nine. There are 89 actual executions per backend. See
`tracks/programmer/edit-value-results.md`. No learner promotion, learning
benefit, retention of scalar abilities or broader-family gain is established.
The first harness failure and all failed constructions remain recorded.
The evaluated bank requires replacement for any subsequent final claim
informed by these outcomes. Do not continue parameter sweeps as progress.

Execution-feedback checkpoint (2026-11-06): the sealed hard-bank run
(`artifacts/construction-hard-final-20261106/report.json`) fails both
prongs of its frozen kill criterion. Feedback (expert iteration on
checker-scored rollouts) averages 18.7/300 solves vs imitation 28.7,
untrained 0 and streaming 63.3, and loses the equal-CPU comparison to
streaming by ~47x with fit and rollout generation charged. Rollout
acceptance was ~1 in 1,200 per round, so the feedback loop reached a
fixed point after one round; seed 2 stopped on zero acceptance. See
`tracks/programmer/feedback-construction-results.md`. Per the frozen
criterion the ANN-construction hypothesis at accessible scale is closed
and is not tuned further. The failed sampled-bank calibration, the
level-8 enumeration-prefix caveat and all per-seed costs are retained
in the result doc. The 300 eval tasks are now development data.

D0 diagnostics checkpoint (2026-11-06): development diagnostics after
the feedback closure (`tracks/programmer/d0-diagnostics-results.md`).
The corpus's stratum-8 pool is a single shape family (`x <op>` earliest
level-7 nodes, first 2,900 enumeration triples); the sealed seed-0
model, reproduced bit-for-bit, solves 20% of unseen identities in that
family but 1/64 on shape-broad stratum-8 sampling. The amortization
hypothesis is dead on its premise and its bank is not built. Rollout
acceptance at 100 epochs is 44.5%/25.3%/72.3% per stratum on training
tasks, so the sealed loop's ~1/1,200 sparsity was substantially its
30-epoch reset recipe; the sealed verdict stands as preregistered.
The binding constraint is shape-level generalization (5.3%/0%/1.6%
broad vs 47% on train tasks). Next diagnostic varies training-set
size (never varied; fixed at 1,200) on shape-broad development data.

D1 diagnostics checkpoint (2026-11-06): training-set size is a live
lever on shape-broad development data. Nested pools of 1,200 vs 4,800
tasks give 2 vs 24 solves on 300 unseen broad tasks at beam width 8;
at width 32 the 4,800-task model solves 51/300 vs streaming's 42/300
at lower eval CPU (fit 1,758 s still loses any 300-task total-cost
comparison). See `tracks/programmer/d1-diagnostics-results.md`. This
is single-seed development evidence for designing a preregistered
test, not a capability claim, and it does not disturb any sealed
verdict. Next: a 19,200-task third scaling point on the same dev
split, then a preregistered sealed test at a declared volume.

D2 diagnostics checkpoint (2026-11-06): the 19,200-task fit solves
62/300 unseen broad tasks at width 8 and 105/300 at width 32 vs
streaming 50/300 (paired width-32 discordance 70 learned-only vs 15
streaming-only). Scaling points at width 8: 2 (1,200 tasks), 24
(4,800), 62 (19,200). Dev arithmetic picks the 4,800-task width-32
operating point (smallest break-even volume, ~7,300 tasks) for a
preregistered sealed test at declared volume 12,000 on a fresh
shape-broad bank; design and kill criterion are frozen in
`tracks/programmer/scaling-sealed-design.md`. See
`tracks/programmer/d2-diagnostics-results.md`. Streaming counts at a
0.5 s CPU cap carry several-task jitter (42 vs 50 observed on
identical tasks); retain that caveat in the sealed result.

Scaling-bank checkpoint (2026-11-06): the preregistered sealed scaling
test on a fresh shape-broad bank (4,800 train / 12,000 eval, corpus
sha256 `2bff2fd8...`) FAILS its frozen kill criterion: credited solves
at equal total CPU 1,626.7 learned (mean, 3 seeds) vs 1,880 streaming,
untrained 0; raw solves 1,662.3 vs 2,293. Streaming solves only
stratum 6 (2,293/4,000); the learned arm alone reaches strata 7/8
(540 mean solves). See `tracks/programmer/scaling-sealed-results.md`.
Per the criterion the data-scaling route is closed with no retest at
larger volume, wider beam, or larger train pool. The earlier
"ANN-construction hypothesis closed" statement above should be read
as scoped to its own preregistered recipe, as these later checkpoints
were separately preregistered hypotheses.

Inversion dev-diagnostic checkpoint (2026-11-25): the RSI Inversion
epic (LLM proposer, RSI judge, dual-backend Python/CURLEE
acceptance) FAILS its frozen proceed/kill bar on 30/30 dev tasks:
best arm c 28 accepts incl. 16 deep tasks streaming scores zero
on, strict b-vs-a repair delta, untrained 0, but cost per shared
accept 5.605 vs M=3. Merged verdict KILL; counts a/b/c/d/e =
19/28/28/4/0. See `tracks/programmer/inversion-dev-results.md`
and `artifacts/inversion-dev-20261125/`. Per the frozen protocol
the route is closed: no Phase 7 sealed test, no retest without a
new epic. The sealed 90-task bank was never touched.

Cost-lever sealed checkpoint (2026-11-26) — RETRACTED 2026-12-27
(see P0 retraction at top; the run used a classical stand-in, no
LLM was called): follow-up epic
with python-first gating + near-miss repair PASSES its
frozen bar on the sealed 90-task bank: a/b/c/d/e =
46/73/73/9/0, deep reach 41 streaming-0 tasks, exact
per-task cost ratio 1.108 vs M=3 on 9 shared tasks,
repair delta +27. Zero final timeouts. The dev-trial
even-spread approximation is retired: `cpu_by_task`
is now persisted and the ratio recomputes from the
artifact. See `tracks/programmer/lever-sealed-design.md`
and `artifacts/inversion-sealed-20261126/`.

When publication is authorized, publish completed fixes and review evidence
as the work progresses, including during long test runs. Push meaningful
checkpoints and tag published snapshots. Record the exact completed tests,
partial runs, and pending checks in each checkpoint. Update issue status
with the evidence available; keep unresolved findings open. Publish again
at validation milestones instead of holding all evidence for the final run.

Owner update (2026-10-18): commit and push completed changes without waiting
for remote CI. Run affected local checks and state pending CI accurately;
fix actual failures without weakening tests.

## Sound Companion

Owner correction: the creature's purpose is to learn and remember sounds
with the SNN. The SNN must choose its action label; keep the previous
example matcher as a comparison control. Do not replace neural learning
with example matching or route actions through the control. A separate
rejection guard may suppress an unsupported neural choice, and must be
described as such. Preserve evaluation-only recordings, retain old taught
examples for replay, and compare both backends on the same fresh sounds.
