# Sequential replication on additional models

`src/run_replications.py` runs the complete existing E1–E5 pipeline for each
requested model, one stage and one model at a time. It reuses the frozen
synthetic, GoEmotions, team-v2 and AI-pilot input files. It does not regenerate
shared annotations or replace historical Qwen results. Model access must already
be approved on Hugging Face, and credentials are discovered by the existing
Hugging Face login mechanism. Tokens do not appear in runner arguments or state.

From the repository root, inspect the plan without running anything:

```bash
.venv/bin/python frustration/src/run_replications.py \
  --models google/gemma-2-9b-it --list
```

Run a downloaded, pinned Gemma snapshot:

```bash
.venv/bin/python frustration/src/run_replications.py \
  --models google/gemma-2-9b-it \
  --revision 11c9b309abf73637e4b6f9a3fa1e92e615547819 \
  --offline --batch 2 --jobs 2
```

`--offline` requires complete cached tokenizer and model files. Omit it if a
download is needed. `--revision` accepts the exact approved snapshot commit and
requires a single model argument. The loader receives the revision through
`FRUSTRATION_MODEL_REVISION`. Confirm the revision in the preflight report before
interpreting results. To run several available models sequentially, supply their
names after `--models` without `--revision`, or run each pinned model separately.
An access failure stops the pipeline and is recorded; it never marks the other
experiments complete.

The 25-stage plan includes technical preflight, synthetic and GoEmotions
activation caching, all-layer synthetic E1/E2/E3 and headline statistics,
synthetic E4a/E4b/E4c and E5a/E5b, team-v2 caching and probe/direction analyses,
team-v2 E4a/E4b/E4c and E5a/E5b, joint-affect prediction, the three rubric-review
stages, and both figure collections. It retains the original permutation,
split-half and bootstrap counts. Layer 14 and the original absolute layer grids
are reused; they are not retuned or interpreted as the same relative depth in
different architectures. The preflight records model-specific chat adaptation,
final-state conventions, numerical checks and token-parity audit.

Each model writes under its own activation/results folder, with state at
`frustration/runs/replications/<model-slug>.json`. Each stage records its command,
selected runtime settings, code and input SHA-256 values, output SHA-256 values,
attempt count, times, status and log path. Logs are under the ignored
`frustration/logs/replications/<model-slug>/` directory. Existing artifacts alone
are insufficient for resume: matching completed state and matching content
hashes are required. Large activation caches are hashed too. Rerunning the same
command resumes by default; `--no-resume` reruns every requested stage.

Use `--stages` for an explicit subset when inspecting or repairing a stage. A
subset cannot certify the whole model as complete; nonrequested stages retain
their own states. For example:

```bash
.venv/bin/python frustration/src/run_replications.py \
  --models google/gemma-2-9b-it --stages preflight cache_synthetic
```

Required input artifacts must exist. A nonzero subprocess exit, missing required
output, input mismatch or interrupted process does not count as success. Resume
reruns failed/interrupted stages. The controller stops at the first failure and
the stage log contains its detailed output. A workspace-wide lock prevents two
runner instances from launching overlapping model work. Manually launched model
processes are outside that lock and must be serialized by the operator.

The tracker keeps historical unscoped R/T/U/F IDs. Replicas use IDs such as
`gemma-2-9b-it:R03`, plus explicit runner-stage rows and scoped R14/R15 overall
milestones. `TRACKER_MODEL` scopes scripts that do not include a model in their
run configuration. A full successful pass verifies every stage before completing
the model milestone. Human annotation/rating forms remain independent pending
work; automatic execution does not turn AI labels or ratings into human gold.

Probe workers use shared-memory threads rather than copying all activation
caches into 20 processes. Defaults are `FRUSTRATION_N_JOBS=2` and
`FRUSTRATION_BLAS_THREADS=1`. The runner also caps model batches through
`FRUSTRATION_BATCH_SIZE`. Larger batches should first pass numerical and memory
checks on the selected model. Model-loading processes are released between
stages.

Run the isolation and resume checks without loading an LLM:

```bash
.venv/bin/python -m unittest discover -s frustration/tests \
  -p 'test_replication_runner.py' -v
```
