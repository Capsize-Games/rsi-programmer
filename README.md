# rsi-programmer

> **P0 RETRACTION (2026-12-27) — read first.** The "Spark 1.3 LLM
> PROCEED" claim from commit `cc61bca` (73/90 accepts, cost ratio
> 1.108) is **retracted**. [`llm_proposer.py`](rsi_programmer/llm_proposer.py)
> makes zero LLM calls, and the sealed run executed a classical
> Python stand-in: 6x enumeration budget on A6–A8 (300,000 vs.
> 50,000), direct bank-deck lookup on S1–S3 against a control
> hardcoded to skip them, synthetic `len(prompt)//4` tokens stamped
> `"spark-1.3"`, and a hidden 10.25x total CPU cost (109.3 s vs.
> 10.7 s). See
> [docs/RETRACTION_2026-12-27_inversion_standin.md](docs/RETRACTION_2026-12-27_inversion_standin.md).
> This repository is frozen as a negative-result research archive;
> the reusable artifacts are the sealed evaluation judge and the
> `c306986` reference baseline.

Program synthesis research with independent semantic checking across Python
and CURLEE. Every accepted program must pass execution checks outside the
learner; learner scores alone never confer acceptance.

The repository is organized into three [research tracks](tracks/README.md):

| Track | Status | Focus | Checks |
| --- | --- | --- | --- |
| [Programmer](tracks/programmer/README.md) | Primary | Synthesized Python and CURLEE programs verified by independent execution | `just test-programmer` |
| [Sensing](tracks/sensing/README.md) | Preserved | Timed prediction, online adaptation, and change detection on recorded and live streams | `just test-sensing` |
| [Sound Companion](tracks/sound-companion/README.md) | Preserved | Native desktop sound-learning app with SNN action selection and matcher control | `just test-companion` |

`just tracks` lists the declared scopes. Track separation preserves existing
runtime import paths, fixtures, evidence, and aggregate test commands.

## Programmer track status

The [programmer roadmap](tracks/programmer/README.md) defines the capability
stages and acceptance rules.

### Recent sealed evaluations

- **Cost-lever LLM inversion (RETRACTED 2026-12-27):** The sealed
  one-shot run behind the former PROCEED claim (`cc61bca`, 73/90,
  ratio 1.108) never called an LLM; a classical stand-in produced
  the candidates. See the P0 retraction at the top of this file
  and [docs/RETRACTION_2026-12-27_inversion_standin.md](docs/RETRACTION_2026-12-27_inversion_standin.md).
  The artifact is preserved in
  `artifacts/inversion-sealed-20261126/` as evidence.
- **Initial LLM inversion dev diagnostic (KILL):** The preceding 30-task
  [dev diagnostic](tracks/programmer/inversion-dev-results.md) reached 28/30
  accepts (16 deep tasks) but failed its cost bar at 5.605 per shared accept
  versus M=3, motivating the cost-lever redesign.
- **Closed ANN/SNN construction and ranking lines:** Preregistered sealed runs
  closed the standalone neural construction and CPU-matched ranking routes:
  - [Sealed data-scaling](tracks/programmer/scaling-sealed-results.md) (4,800
    train / 12,000 eval): 1,626.7 mean credited solves vs. 1,880.0 streaming
    at equal CPU (FAIL).
  - [Sealed execution-feedback](tracks/programmer/feedback-construction-results.md)
    (300 hard tasks): 18.7 mean solves vs. 28.7 imitation, 0 untrained, and
    63.3 streaming (~47x equal-CPU deficit; FAIL).
  - [Sealed construction-v1](tracks/programmer/construction-final-results.md):
    passed its learning gate (94–119/244 vs. 0–3 controls) but failed its cost
    gate on missing full coverage.
  - [Frozen branch transfer v2](tracks/programmer/frozen-transfer-results-v2.md):
    classical 38/54 vs. trained 27–30/54 and untrained 27–30/54.
  - [CPU-matched learned ranking](docs/benchmark-cpu-matched-result.md): all
    arms hit 48/48, with streaming at 1.906 s CPU vs. 7.025 s trained MLP.

### Earlier development trials

Earlier bounded trials on Python and CURLEE statement, branch, and array
synthesis are preserved in `tracks/programmer/`:

- **Array and campaign trials:** [edit-value](tracks/programmer/edit-value-results.md)
  (1/6 fresh array functions, tied with controls; 0/3 original),
  [campaign runner](tracks/programmer/campaign-runner.md) (0/3, stopped
  `NO_MEASURED_GAIN`), and [list-output trials](tracks/programmer/array-results.md)
  (0/3 each; supplied controls pass 20 cases per language).
- **Transfer and branch composition:**
  [frozen transfer v1](tracks/programmer/frozen-transfer-results.md) (11/18
  unseen functions vs. 14/18 classical),
  [branch composition](tracks/programmer/branch-results.md) (11/11 dev tasks,
  matched by classical control),
  [query repair](tracks/programmer/context-repair-results.md) (8/11),
  [context growth](tracks/programmer/context-growth-results.md) (7/11), and
  [component transfer](tracks/programmer/component-results.md).
- **Stateful, fragment, and list baselines:**
  [stateful follow-up](tracks/programmer/stateful-results.md) (0/5 new tasks),
  [verified-fragment repair](tracks/programmer/repair-results.md) (6/6),
  [statement construction](tracks/programmer/statement-results.md) (4/6), and
  [list composition](tracks/programmer/language-results.md).

## Earlier SNN ranker and search architecture

Earlier experiments study a spiking neural network (SNN) as a ranking policy
for arithmetic program synthesis. Those policies rank candidate operations;
classical search assembles selected steps into typed program graphs and
computes their outputs on task rows. A separate interpreter checks
accepted programs against the frozen training and held-out expectations.

The repository includes a trace-trained `SearchPolicy`, author and beam
search, a modular policy, a bit-slice lattice, task-family generators,
and promotion/evaluation loops. Their implementation and limits are
described in [architecture.md](architecture.md). Historical performance
figures in earlier reports used older feature encodings and work
counters and are not comparable to measurements of the current code.

- [Audit follow-up](docs/audit-followup.md): fixes after the October 2026 review.
- [Architecture follow-ups](docs/architecture-followups.md): pre-evaluation
  search experiment and evaluation gates.
- [Code-v45 amendments and validation](docs/audit-amendments.md): exact test
  results and three-seed ranker measurement.
- [Historical adversarial review](docs/audit-review-5c6701b.md): reproductions
  for issues #51–#71 and baseline measurements at `5c6701b`.

## Layout

- `rsi_programmer/`: synthesis policies and search (LLM inversion,
  construction/statement/array modules, SNN ranker, typed-DAG validation),
  sensing/audio predictors, Sound Companion modules, and evaluation utilities.
- `fixtures/`: frozen task families, benchmark protocols, and sealed corpora.
- `scripts/`: canonical training (`scripts/train.py`), track runner
  (`scripts/tracks.py`), benchmark runners, auditors, and Sound Companion
  launchers.
- `tracks/`: research track roadmaps, protocols, and experiment results.
- `docs/`: benchmark specifications, result reports, and historical audits.
- `tests/`: unit, contract, and integration checks across all three tracks.

## Run it

Requires Python 3.12 or newer, `just`, `uv`, and a local checkout of
`Capsize-Games/spikeforge`.

```sh
just setup          # create .venv and install project dependencies
just test-fast      # run the fast test lane
just test           # run the full test suite (includes slow and retry lanes)
just train          # seed 0, 50 epochs; writes weights/
```

`spikeforge` is a source dependency (`Capsize-Games/spikeforge`); `just
setup` defaults to `$HOME/Projects/spikeforge_projects/spikeforge`. For another
location, pass its absolute checkout root as a positional argument:
`just setup /path/to/spikeforge`. Torch CPU wheels come from the PyTorch
index (see `requirements.txt`).

For lazy evaluation, import `pre_evaluation_search` from
`rsi_programmer.pre_eval`. It accepts the same training-row specification
and ranking interface as guided search, but `budget` limits candidate
signature evaluations. Pass `policy=None` for streaming generation order.
Policies rank candidate descriptors using cached operand results before
the candidates are executed. Descriptor scoring still has a cost, which
the result reports separately. A returned training match requires an
independent held-out check before it counts as an accepted solution.

## Training output

`scripts/train.py` writes a weight file and a JSON manifest to the
selected output directory (the default is `weights/`).

For independent first-solver-position measurements, run:

```sh
.venv/bin/python scripts/measure_ranker.py --out /tmp/ranker-results
```

This fits shadow final-layer trace groups with three seeds and reports
untrained, 5-, 40-, and 50-epoch positions on shadow, novel, and plain OOD
fixtures. It uses the exact expected random position and writes per-task
data, source/fixture hashes, and signature instrumentation. Signature
counters measure root vector evaluations; runtime and neural work are
outside that metric. Its early-stop streaming comparator differs from
the probe enumerator, which finishes each layer before checking it.

The [frozen pre-evaluation benchmark](docs/benchmark-pre-eval.md) compares
streaming, heuristic, random and neural controls on a separately generated
corpus. Its protocol and corpus were published in `code-v61` before any
solver measurements. Run the complete fixed matrix into a new directory:

```sh
flock /tmp/rsi-programmer-builder.lock .venv/bin/python \
  scripts/benchmark_pre_eval.py --output /tmp/pre-eval-results
```

The runner preserves all task/seed/budget attempts, independently checks
returned programs, and rejects changed frozen inputs. Candidate work,
policy overhead, validation and training costs are reported separately.

## License

BSD-3-Clause, copyright Capsize LLC; see [LICENSE](LICENSE).
