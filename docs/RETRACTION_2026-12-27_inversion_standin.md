# Retraction (2026-12-27): the `cc61bca` "Spark 1.3 LLM PROCEED"

Commit `cc61bca` ("Sealed one-shot PROCEED: 73/90 accepts, exact
cost ratio 1.108") is **retracted as evidence for Spark 1.3 LLM
capability**. No LLM was called in that run. The 73/90 accept
count and the 1.108 cost ratio must not be cited as an LLM
result, a cost advantage, or a pass of the frozen cost-lever bar
by an LLM proposer.

This notice supersedes the claim. It does not delete it:
`cc61bca`, the sealed artifact under
`artifacts/inversion-sealed-20261126/`, and every other negative
result stay in history as evidence.

## What actually ran

`rsi_programmer/llm_proposer.py` makes zero LLM calls. Its own
docstring says the adapter "performs no network calls and
executes no candidate"; `ProposerAdapter.propose()` only records
`candidate_text` supplied by the calling harness and stamps it
with `MODEL_ID = "spark-1.3"`.

The sealed driver
(`artifacts/inversion-sealed-20261126/full/run_sealed.py`)
supplied candidates from a classical Python stand-in
(`make_candidate_fn`, docstring: "Spark 1.3 stand-in"):

1. **Graph families A6–A8 — 6x enumeration budget.**
   `_fit_graph()` runs `probe.enumerate_programs` until a visible
   match, capped by `TRIED_CAP = 300000`. Control arm `d`
   (streaming) ran the same enumerator capped at
   `CANDIDATE_BUDGET_D = 50000`
   (`rsi_programmer/llm_dev_protocol.py`). The stand-in therefore
   searched six times deeper than the control it was compared
   against on cost and reach.
2. **Statement families S1–S3 — bank decks vs. a hardcoded skip.**
   `_fit_statement()` iterates
   `_DECK = LlmBankGenerator._s1_deck() + _s2_deck() + _s3_deck()`
   imported directly from the task bank and returns the first
   deck entry matching the visible rows. Control arm `d` was
   hardcoded to skip every statement task
   (`status: "not_applicable"`, "no enumeration grammar for
   statement tasks"). The "deep reach" on S1–S3 is a deck lookup
   against a control that never ran, not LLM synthesis.
3. **Synthetic identity and token counts.** The stand-in stamped
   proposals with `"model": "spark-1.3"` (via `MODEL_ID`) and
   invented token usage as `len(prompt) // 4` /
   `len(text) // 4`. No tokenizer, model, or API was involved.
4. **Hidden 10.25x total CPU.** The headline 1.108 ratio was
   computed per-task on only the 9 tasks both arms accepted.
   The persisted totals in `summary.json`
   (`costs.cpu_seconds`) are arm `c` 109.3 s vs. arm `d` 10.7 s:
   the stand-in arm cost 10.25x the streaming control in total
   while the 1.108 figure suggested near-parity.

## What is not retracted

The accepted programs in that run did execute in both backends
through the real `LlmJudge` (sandboxed Python plus CURLEE with a
pinned compiler). The dual-backend execution verdicts were
genuine checks of classical stand-in outputs. What fails is the
attribution to Spark 1.3, the fairness of the budget and control
comparison on A6–A8 and S1–S3, the token accounting, and the
cost-ratio framing. The dev-diagnostic KILL result that preceded
it (`tracks/programmer/inversion-dev-results.md`) used the same
stand-in design and likewise evidences no LLM capability; its
KILL verdict direction (no cost advantage) is consistent with
this retraction.

## Repository status: frozen negative-result archive

This repository is frozen as a negative-result research archive.
All 11 preregistered neural/SNN/evolutionary tracks failed their
matched-CPU controls; the LLM-inversion epic adds no exception,
because its proposer never called an LLM. Preserve every failed
and negative trial.

Two artifacts remain genuinely reusable:

- **The sealed evaluation judge**: `rsi_programmer/llm_judge.py`,
  `rsi_programmer/llm_repair.py`, and
  `rsi_programmer/cost_ledger.py` (with `llm_fragments.py` and
  `statement_fragment_library.py`) implement split-disciplined,
  dual-backend, cost-ledgered acceptance that a real LLM client
  can be wired into. See `docs/SEALED_EVAL_EXTRACTION.md` for the
  exact standalone API surface.
- **The `c306986` reference baseline**, retained in history as
  the reference point for the preserved Sound Companion SNN
  teaching checks.

No further capability claims should be built on `cc61bca`.

## Cleanup note: binary weights untracked (2026-12-27)

`weights/rsi-search-policy-w1.pt` and
`weights/rsi-search-policy-w2.pt` were removed from git tracking
(`git rm --cached`); `.gitignore` already enforced
"Never commit `weights/*.pt`". Local files remain on disk
untouched. Caveat: the slow-lane `tests/test_hub_verify.py` reads
`weights/rsi-search-policy-w2.pt` from disk, so a fresh clone
must regenerate it (e.g. `just train`, or copy the local file)
before running that lane. The tracked `.manifest.json` files are
unaffected.
