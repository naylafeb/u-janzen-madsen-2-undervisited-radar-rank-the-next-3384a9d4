# Breakout Radar

Small, deterministic, offline Python breakout forecaster for the make.fun
Undervisited Radar competition. MIT licensed; Python 3.13 standard library only.

## Execution

The official contract is **files, not stdin/stdout**:

```sh
python3 main.py
```

Reads each `/input/<id>.in`, writes `/output/<id>.out` as
`{"ranked":["g123",...]}` plus a newline. Standard input is unused; normal runs
emit no stdout/stderr. At most ten unique eligible IDs are returned, ranked
strongest first. Visits must be strictly below 25,000. Duplicate IDs are omitted.
Malformed JSON/UTF-8 and empty snapshots produce an empty list. Invalid numerical
fields are safely defaulted; records lacking usable visits/history are skipped.
Names, creators and snapshot dates never influence inference. IDs only break ties.

An explicit-path convenience mode uses the identical reader/ranker/writer:

```sh
python3 main.py snapshot.in answer.out
```

Only `main.py` and `model.json` are needed at runtime. There are no dependencies,
network requests, subprocesses, environment-dependent execution or runtime fitting.

## Method

1. Estimate platform conditions from the median established-game weekly log trend.
   A strong platform decline (below -0.017 daily log growth, with at least twelve
   established histories) returns no picks. This gate was fixed on development
   snapshots, not the held-out weeks.
2. Remove pre-release zero padding using release age. Compute robust Theil-Sen
   log trends over full and recent histories. Compare the last three versus seven
   days and the last seven versus the preceding days; measure acceleration,
   growth relative to lifetime daily velocity, trend residuals, maximum jumps,
   and recent peak-to-last-day decline.
3. Form a thirty-day exponential forecast with capped growth, a robust current
   level, favorites/visits and session-length persistence adjustments. Shrink
   extrapolation for short launch histories instead of trusting one strong day.
4. Combine seventeen features using standardized ridge regression trained on
   log thirty-day final visits from the public practice outcomes. Features also
   include history coverage, game age, visits/day, age-relative current activity,
   engagement/growth interaction and platform trend. Robust levels, residuals and
   jump penalties resist isolated viral spikes.
5. Sort the resulting log-outcome ranking score, keep only scores above -0.5,
   and return at most ten. This is **not a calibrated breakout probability**.
   The threshold favors useful uncertain candidates rather than asserting that
   every point forecast reaches 100,000 visits.

The snapshot provides only aggregate favorites and session length: historical
engagement increases or retention consistency cannot actually be observed.
Likewise, future-only latent breakouts are not reliably identifiable. No IDs,
names, creators, dates, outcome lookups or public answers are embedded in the model.

## Reproduce validation

From this repository, set `KIT` to the already-unpacked official kit:

```sh
python3 -B -m unittest -v tests
python3 -B validate.py "$KIT"          # frozen-model metrics
python3 -B validate.py "$KIT" --fit    # reproducible development-only fit
python3 -B qa.py "$KIT"                # Linux bwrap + unshare + Node required
node "$KIT/cli/makefun.mjs" grade-local --kit "$KIT" --bot "$PWD" --driver docker
node "$KIT/cli/makefun.mjs" check --kit "$KIT" --repo "$PWD"
```

`qa.py` mounts one real case at `/input/<id>.in`, mounts `/output`, closes stdin,
clears environment variables, isolates the network namespace and runs the actual
no-arguments entrypoint twice under a two-second timeout and 1 GiB address-space
limit. It verifies byte identity, eligibility, uniqueness, list length and silent
execution; invokes the untouched official checker for every case, then the
untouched official house scorer. It also compares output bytes with an independent
Python interpreter using explicit paths. Artifacts stay in git-ignored `.qa/`.
It is a fallback harness, **not** make.fun's pinned production sandbox.

### Data separation

All fitting data are the kit's genuine public outcomes, never fabricated data.
The eight earliest-dated practice snapshots (p11, p07, p01, p08, p03, p04, p05,
p12; through 2026-03-31) provide 1,539 eligible training records and 43 breakouts.
Two expanding-time development folds train on the first four/six weeks and
validate on the next two weeks. Ridge penalties 1, 4, 16, 64 and score thresholds
-1.5, -1, -0.5, 0 were compared. The selected penalty 16, threshold -0.5 obtained
mean forward-validation score **0.743329**. An earlier logistic candidate's best
forward score was 0.671007. The final regression was then fitted to all eight
development weeks and frozen before holdout evaluation.

The four later practice snapshots p09, p02, p06 and p10 (2026-04-14 through
2026-09-28) were excluded from fitting and hyperparameter selection. This small
holdout is evidence, not a claim about hidden performance. No tuning followed it.
Synthetic scenario fixtures are correctness tests only, never training examples.

### Measured results

| Set | Correct / picks | Precision | Breakouts caught / available | False positives | Mean official formula score | Passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development (in-sample) | 25 / 35 | 71.43% | 25 / 43 | 10 | 0.759368 | 7 / 8 |
| Chronological holdout | 11 / 20 | 55.00% | 11 / 25 | 9 | 0.713821 | 4 / 4 |
| All practice | 36 / 55 | 65.45% | 36 / 68 | 19 | 0.744185 | 11 / 12 |

Practice passes use the official 0.4 bar. No-breakout weeks: **3/3** correctly
returned empty, including **1/1** on holdout. The lower-activity weeks with real
breakouts p01/p02/p03 returned 2/3/3 picks; this is not an always-empty policy.
Across the nine breakout practice weeks, 9/9 met 0.2, 8/9 met 0.4, and 6/9 met
0.6. These are bar sensitivity checks, not the hidden test distribution.

| Case | Picks | Caught / breakouts | Score |
| --- | ---: | ---: | ---: |
| ex1 | 1 | 1 / 1 | 1.0000 |
| p01 | 2 | 1 / 2 | 0.3869 (fails 0.4) |
| p02 | 3 | 2 / 2 | 0.7039 |
| p03 | 3 | 2 / 3 | 0.7654 |
| p04 | 5 | 3 / 5 | 0.7227 |
| p05 | 5 | 2 / 4 | 0.5531 |
| p06 | 7 | 3 / 7 | 0.4791 |
| p07 | 10 | 8 / 15 | 0.7105 |
| p08 | 10 | 9 / 14 | 0.9364 |
| p09 | 10 | 6 / 16 | 0.6722 |
| p10 | 0 | 0 / 0 | 1.0000 |
| p11 | 0 | 0 / 0 | 1.0000 |
| p12 | 0 | 0 / 0 | 1.0000 |

The **untouched official checker and house scorer** produced
`{"passed":0,"score":92,"tests_passed":12,"tests_total":13}`.
The `passed` field means every case passed, so its zero is expected for p01's miss.
Both 26-run offline batches produced deterministic, eligible, silent file output.
Longest measured wall time including interpreter and namespace startup across
both verification batches was **0.178 seconds** (rounded upward), versus the
two-second cap. Sandbox runs used Python 3.12.3;
outputs matched Python 3.14.9 on all thirteen cases. Python 3.13 is the target,
but was not installed locally; exact pinned-runtime/container validation remains
unverified. Source uses only standard-library APIs available in Python 3.13.

Thirteen unit tests pass on both local Python versions, covering all ten mission
scenarios plus order/tie stability, duplicate IDs, list cap, invariant names/dates,
mount paths and an entrypoint import/unsafe-call audit.

### Official tooling and limitations

`grade-local --driver docker` verified the kit's 52 listed files and public packs,
then could not start: `spawnSync docker ENOENT`. The fallback above uses the actual
checker/scorer but cannot provide a production-equivalent `result_sha256` or
resource-equivalence guarantee. Bubblewrap's built-in loopback setup was refused
by this host; `unshare --net` plus bubblewrap succeeded with network isolation.

The official strict-transcript-form `check --kit ... --repo ...` exited 0:
**5 passed, 0 failed, 16 skipped, 5 checked at submission**. License, entrypoint,
source-only status, size and open-window checks passed. The transcript gate ran
none of its checks locally; recording seal, authorship, witness, run-record and
repository ownership/publication remain site-side checks, not certified here.

The recording was left running as requested. No submission or GitHub push was
performed. Final recording seal, transcript/ownership checks and hidden grading
remain site-side tasks; a local source check cannot certify them.
