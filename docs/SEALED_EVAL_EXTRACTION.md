# Sealed-eval extraction: standalone API surface

Scope: the five modules a downstream harness (`headlesscode`,
`capsize-conductor`, or a future real-LLM driver in this repo)
can import to reuse the sealed evaluation discipline without the
retracted stand-in proposer. This document describes the code as
it exists; signatures were read from the modules listed.

Non-negotiable split discipline, enforced in code:

- Repair-facing code may only call `LlmJudge.judge_visible` and
  `LlmJudge.counterexamples(scope="visible"|"query")`.
  `counterexamples(scope="held")` raises `SealedHeldError`.
- Only a final acceptance stage may call `LlmJudge.judge_final`;
  it raises `SealedHeldError` when the judge was constructed
  without held rows (`held=None`).
- Verdict `counterexamples` carry row values only for
  visible/query stages. Final verdicts record counts and the
  first mismatching index, never held row values.
- `ProposerAdapter` makes no network/LLM calls. A real client
  plugs in as the `candidate_fn` callable (below) and must return
  genuine usage; never synthesize `len(text)//4` tokens again.

## `rsi_programmer/llm_judge.py` — `LlmJudge`

Constructor (all keyword-only after `workdir`):

```python
LlmJudge(workdir: Path, *, tasks, visible, query, held,
         expected_compiler_sha: str,
         compiler: Path = DEFAULT_COMPILER,
         wall_s: float = 5.0, cpu_s: int = 5,
         curlee_timeout: float = CURLEE_TIMEOUT_S)  # 30.0
```

`tasks`/`visible`/`query`/`held` are `Mapping[str, ...]` keyed by
task id; rows are lists whose last element is the expected output
(pair rows `[x, y, expected]`, list rows `[inputs..., expected]`
per the bank's shape). Construction hashes `compiler`
(`DEFAULT_COMPILER =
/home/joe/Projects/curlee/build/linux-debug/curlee`, overridable)
and raises `ValueError` on a missing binary or sha mismatch
against `expected_compiler_sha`. CURLEE runs go through
`GUARD_SCRIPT` (`/home/joe/Projects/curlee/scripts/run_limited.py`)
when present (`uses_guard` property).

Entry points:

- `judge_visible(task_id, kind, text, proposal=None)
  -> (verdict, commands)` — visible+query rows; repair-safe.
- `judge_final(task_id, kind, text, proposal=None)
  -> (verdict, commands)` — sealed held rows; raises
  `SealedHeldError` if held was not supplied. Acceptance stage
  only.
- `counterexamples(task_id, kind, text, scope="visible")
  -> list[list[Any]]` — failing rows; `scope="held"` raises.
- `cluster(task_id, proposals) -> (kept, dropped, cost)` —
  dedup by visible `(op, sig)`, keep cheapest.
- `LlmJudge.wrong_control(task, visible_rows) -> (kind, text)` —
  static deliberately-wrong candidate; a correct judge rejects it
  (the negative control every qualification must pass).
- Properties: `compiler_sha`, `compiler_path`, `uses_guard`;
  attribute `ledger: CostLedger` (pre-seeded with
  `EXCLUDED_COSTS` declared).

`kind` is `"graph"` (JSON typed DAG, also checked against the
witness polynomial identity) or `"statement"` (token text parsed
by `statement_syntax`). A candidate is accepted only when valid
(structural gate + CURLEE check with the pinned compiler) AND
correct on every evaluated row in both sandboxed Python and
CURLEE within i64 bounds. Timeouts are verdicts
(`taxonomy == ["timeout"]`), never exceptions.

Verdict schema (JSON-safe): `task_id`, `kind`, `stage`
(`"visible"|"final"`), `accepted`, `valid`, `python_correct`,
`curlee_correct`, `identity_ok` (bool or `None` when an earlier
gate stopped that backend), `rows_checked`, `mismatches`,
`first_mismatch`, `taxonomy` (fixed vocabulary: structural,
denied_reference, budget, curlee_lower, curlee_check,
python_mismatch, python_error, execution_mismatch,
curlee_mismatch, curlee_error, identity_mismatch,
identity_error, int64_range, timeout), `detail`, `signature`
(`{"op", "sig"}` or `None`), `counterexamples`, `compiler`
(`{"path", "sha256", "guard"}`), `range_note`, `costs`
(per-phase cpu/wall), `tokens`, `proposal_cpu`.
Module constants: `INT64_MIN/MAX`, `CURLEE_FUEL`,
`CURLEE_TIMEOUT_S`, `JUDGE_PHASES`, `RANGE_NOTE`,
`EXCLUDED_COSTS`, `SealedHeldError(ValueError)`.

Dependencies: `candidate_store`, `probe`, `sandbox`
(`SandboxRunner`), `statement_syntax`, `target_source`,
`cost_ledger`, `program_cost`, `llm_proposer.ProposerAdapter`
(gate only).

## `rsi_programmer/llm_repair.py` — `RepairLoop`

Constructor:

```python
RepairLoop(adapter: ProposerAdapter, judge, *,
           visible, query, fragments=None,
           max_rounds=R_MAX,            # 3
           query_cap=QUERY_REVEAL_CAP,  # 3
           token_cap=TOKEN_CAP,         # 4000
           cpu_cap=CPU_CAP_S,           # 5.0
           ledger=None)
```

Single entry point:

```python
repair(task_id, kind, candidate_fn, *, params=None) -> dict
```

`candidate_fn` is the plug-in point for a real LLM client:

```python
CandidateFn = Callable[
    [int, "str | None", list[dict[str, Any]]],
    tuple[str, Mapping[str, int], float]]
# candidate_fn(round_no, prompt_or_None, history_rounds)
#   -> (candidate_text, token_usage, cpu_seconds)
```

Round 0 calls `candidate_fn(0, None, [])`. Later rounds pass the
versioned repair prompt (JSON: template version/sha, instruction,
visible rows, fragments, previous candidate + sha, sanitized
diagnostics, failing batch, revealed query rows) and the round
history. Repair continues only for value-mismatch verdicts
(`VALUE_MISMATCH_TAXONOMIES`); it stops on accept, repeated-hash
loop, round cap, or token/CPU cap. Query rows are revealed only
after a candidate passes all visible rows, up to `query_cap` per
task. The loop never receives held rows; use
`assert_disjoint_from_held(revealed, held)` to audit a logged
reveal set against held keys (`row_key(row)` is the canonical
row identity).

Return dict: `task_id`, `kind`, `status` (`accepted`, `round_cap`,
`loop`, `not_near_miss`, `cost_cap`), `accepted`,
`accepted_round`, `single_shot_accepted`/`single_shot`
(round-0 outcome, recoverable from the same artifact), `rounds`
(each with candidate text/sha, spec, proposal, prompt, sanitized
verdict, revealed count), `revealed_query_rows`,
`revealed_count`, `totals` (`prompt_tokens`,
`completion_tokens`, `cpu_seconds`), `cost_ledger`,
`template_version`, `template_sha256`. Helpers:
`template_sha256()`, `row_key()`, `assert_disjoint_from_held()`.
Constants: `R_MAX`, `QUERY_REVEAL_CAP`, `TOKEN_CAP`, `CPU_CAP_S`,
`BOUNDARY_BATCH_N`, `PROMPT_TEMPLATE_VERSION`, `REPAIR_TEMPLATE`,
`KINDS`. The loop records proposals through
`ProposerAdapter.propose` (provenance only — no LLM call) and
charges proposal CPU to its `CostLedger` under
`candidate_evaluation`.

## `rsi_programmer/cost_ledger.py` — `CostLedger`

```python
CostLedger(cost_definition=COST_DEFINITION, excluded=None)
phases -> PHASES  # fixed tuple of 9 phase names
measure(phase)    # context manager: time a synchronous region
record(phase, cpu, wall)
run(phase, command) -> int   # subprocess, incl-children CPU
declare_excluded(description)
phase_stats(phase) -> dict   # n/total/mean/stdev/min/max CPU
totals() -> {"measured_total_cpu_seconds", "measured_total_wall_seconds"}
amortized(volume) -> dict    # per-request CPU at a declared volume
to_dict(volume=None) -> dict # artifact JSON shape
write_json(path, volume=None) -> Path
CostLedger.from_legacy(legacy) -> CostLedger  # frozen-summary ingest
```

`PHASES`: `donor_library_creation`, `fit`, `mining`,
`qualification`, `oracle_labelling`, `search`, `emission`,
`backend_execution`, `candidate_evaluation`. CPU is process CPU
including completed child descendants (`RUSAGE_SELF` +
`RUSAGE_CHILDREN` via `program_cost.CostClock`); largest child
RSS is a maximum, not an aggregate. Anything not measured must
be named via `declare_excluded` — an undeclared omission is the
failure mode behind the retracted 1.108 ratio (totals were
109.3 s vs. 10.7 s while the headline ratio used 9 shared tasks).
Depends only on `program_cost`.

## `rsi_programmer/llm_fragments.py` — `FragmentLibrary`

```python
FragmentLibrary(ledger: CostLedger | None = None)
add_entry(source, kind, family, provenance, evidence,
          mined=False) -> dict   # the stored entry
mined_contexts(donors) -> list[dict]
version_hash() -> str            # freeze id over entries
entries() -> list[dict];  __len__;  ledger property
```

An entry exists only for a program accepted by
`judge_final` on sealed held rows. `evidence` is re-checked at
insertion: stored source byte-matches the judged candidate, the
pinned CURLEE compiler hash is identical before/after
re-execution, a `wrong_control` candidate is rejected, and every
held case re-executes in both backends. `provenance` must carry
`PROVENANCE_KEYS` (`task`, `arm`, `model`, `prompt_hash`,
`artifact`). `kind` in `KINDS` (`graph`, `statement`), `family`
in `FAMILIES` (`A6`–`A8`, `S1`–`S3`). Construction cost is charged
to `donor_library_creation`. Entry ids are deterministic
16-hex over kind+source; duplicates raise `ValueError`.
`mined_contexts` attaches classical condition contexts from
`statement_fragments.mine` and records that provenance instead of
claiming learned discovery.

## `rsi_programmer/statement_fragment_library.py` — `qualify`

```python
qualify(root: Path) -> dict
# {"donors": [name...], "fragments": mine(donors),
#  "report_sha256": ..., "compiler_proof_sha256": ...}
```

Re-qualifies unchanged donor evidence under a root containing
`report.json`, `curlee-execution.json`, `held-inputs.json`, and
per-donor `python/clean_readings.py` + `curlee/process.curlee`
files. Raises `ValueError` unless the compiler proof is stable
(before/after hashes equal), the wrong-expected control was
rejected with `curlee run: result 1`, sources byte-match
regenerated Python/CURLEE, hashes match, and every case
re-executes (`oracle` expected == Python record == CURLEE
record, `result 0`). Returns the donor names plus classically
mined fragments — reuse is recorded as classical, never as
learned abstraction discovery.

## Wiring a real LLM client (the intended reuse)

1. Build `LlmJudge` with held rows held by the acceptance stage
   only; give `RepairLoop` the same judge (it can only reach
   visible/query).
2. Implement `candidate_fn(round_no, prompt, history)` around a
   real model API: round 0 builds a prompt from
   `ProposerAdapter.build_prompt(spec)`; later rounds send the
   repair prompt verbatim. Return the model's raw text with its
   own reported token usage and measured CPU/wall. Do not
   estimate tokens from character counts.
3. Accept only on `judge_final` verdicts; promote to
   `FragmentLibrary` only through `add_entry` evidence checks.
4. Ledger every phase with `CostLedger`; declare exclusions.
   Report total CPU per arm, not only shared-task ratios.
