# Reproducing the RSI experiments

Start with the [installation instructions](../README.md#install). A Git clone, the locked environments, public benchmark inputs, and access to compatible model endpoints are sufficient to generate new results. The commands below create their own outputs. Model availability, provider behavior, and sampling can affect the numbers.

## Prepare inputs

```bash
uv run --locked rsi prepare all
uv run --locked rsi check --data all
```

To prepare a subset, use commands such as `uv run --locked rsi prepare tokenizer IFB TAU` and `uv run --locked rsi check --data IFB TAU`. The tokenizer supports long reflection requests. During experiments the runner reads its verified vocabulary from the local cache.

| ID | Benchmark and quality metric | Evolve | Selection | Test | Extra tasks per round |
| --- | --- | ---: | ---: | ---: | ---: |
| IFB | IFBench strict prompt accuracy | 120 | 54 | 120 | 70 |
| ALF | ALFWorld success rate | 512 | 128 | 274 | 90 |
| HQA | HotpotQA fullwiki exact match | 500 | 100 | 1,000 | 90 |
| TAU | τ²-Bench English text reward | 60 | 30 | 60 | 30 |
| APP | AppWorld task goal completion | 90 | 57 | 585 | 50 |

The split names refer to the [experiment assignments](../manifests/frozen/v3/). Each row records its upstream source. The runner checks split hashes and disjoint groups. Keep the assignments and their order fixed.

- IFB downloads the task table and NLTK resources. ALF extracts the assigned games and installs the domain logic.
- HQA builds a SQLite FTS5 index of Wikipedia abstracts. Allow several gigabytes of disk space and time to index the corpus. If the archive mirror is unavailable, place the matching archive at `data/resources/HQA/enwiki-20171001-abstracts.tar.bz2` and rerun `rsi prepare HQA`. The expected digest is in [sources/data.json](../sources/data.json).
- TAU extracts the required files into the ignored `external/benchmarks/tau2-bench/data/` directory and verifies each asset.
- APP uses `environments/app/.venv` to unpack the official application and task bundles.

## Model endpoints

Use [the template](../.env.example) and supply credentials in a local file. Select another file with `--env-file PATH`. The runner reads it when starting a batch.

| Setting | Behavior |
| --- | --- |
| `task_model` and `MODEL_0` | Task agent, simulator, and evaluator. The reference ID is `qwen3.8-27b`. |
| `improver_model` and `MODEL_OPT` | Search proposals and reflection. The reference ID is `gpt-6.1-sol`. |
| `MAX_CONCURRENCY_0` and `MAX_CONCURRENCY_OPT` | Per-endpoint capacities shared by batches under the same Linux user and checkout on a machine. |
| `TASK_CONTINUOUS_USAGE_0` | Set to `false` if the provider does not accept `continuous_usage_stats`. Final token usage is still needed. |
| `TASK_USAGE_MODE_0` | Defaults to `cumulative`. Use `delta` only for incremental usage records. |
| `REFLECTION_TOKEN_LIMIT_FIELD_OPT` | Choose `max_tokens` or `max_completion_tokens` according to the endpoint. |
| `REFLECTION_CONTEXT_WINDOW_OPT` | Set a lower context limit when required by the deployed model. |

The provider must support streaming Chat Completions with usage reporting and the requested sampling and reasoning settings. Some tasks also need tool calls or structured JSON. Set model IDs consistently in the file and [experiment protocol](../configs/experiment.toml). The configured model IDs are reference settings and do not confer API access.

Task slots are `0,2,3,4,5,6`. Reflection slots are `OPT,OPT_spare`. CLI slot lists take precedence over `TASK_SLOTS` and `REFLECTION_SLOTS` in the environment file. Slot 4 additionally sends the protocol's thinking flag. Use `--parallel-cells` to limit simultaneous method–benchmark combinations and `--workers` to cap native task processes. Inspect active batches with `uv run --locked rsi pool status`.

## Run the experiment matrix

The full matrix can consume substantial API credits. Start with the [IFBench example](../README.md#run-ifbench) to check endpoint compatibility. Each group runs 10 static evaluations and 20 searches with their final tests.

| Group | Search seed | Task execution seed |
| --- | ---: | ---: |
| S01 | 11 | 101 |
| S02 | 22 | 102 |

### Optional shared H0 measurements

For comparisons across methods, precompute H0 once per group so the methods share the same realized observations. Complete these commands before starting the corresponding matrix. They make model calls.

```bash
set -e
for group in S01 S02; do
  suffix=$(printf '%s' "$group" | tr '[:upper:]' '[:lower:]')
  for split in evolve selection; do
    uv run --locked rsi run --method H0 --group "$group" --split "$split" \
      --id "h0-$split-$suffix" --task-slots 0
  done
done
```

The runner recognizes these exact IDs. You can append `--benchmark IFB` for a single domain. It checks that the source, group, seeds, and split match. An incomplete or mismatched cache may need to be resumed or moved aside before starting a new comparison.

- **Evolve** uses matching local H0 observations where available and measures missing tasks on demand. The search records its choice in `search/evolve-h0.json`. A search that started without an archive continues on demand if an archive appears later.
- **Selection** compares the frozen shortlist against H0. It can reuse a completed local H0 selection run. Otherwise the search measures H0 on its own selection split. Selection measurements contain scores and token accounting.
- **Test** evaluates the deployed harness on the assigned test tasks. If no candidates reach selection, the runner evaluates H0 directly. No archived test summary is required.

If you skip precomputation, different searches may pay for separate H0 calls and observe different model responses even with the same seed. Include any shared baseline costs separately when reporting a total budget.

### Launch the two groups

```bash
uv run --locked rsi run --group S01 --id main-s01 --task-slots 0 --reflection-slots OPT
uv run --locked rsi run --group S02 --id main-s02 --task-slots 0 --reflection-slots OPT
```

For a smaller comparison, repeat the filters. This command includes H0 for a paired difference in the matrix.

```bash
uv run --locked rsi run --group S01 --id paired-ifb --benchmark IFB \
  --method H0 --method GEPA-P --task-slots 0 --reflection-slots OPT
```

## Search and evaluation

Each round samples ten proposal tasks and the extra tasks shown in the table above, without replacement within the round. The extra tasks stay hidden until the proposal is fixed. Methods in the same benchmark and seed group use the same round samples. An experiment stops at 70 unique proposals or six consecutive rounds without improvement, subject to method-specific stopping rules.

| Stage | Minimum total quality | Maximum mean episode tokens |
| --- | --- | --- |
| Initial ten tasks | Paired parent score minus 2 | 103% of paired parent cost |
| Combined sample | Paired H0 score minus 2 | 103% of paired parent cost |
| Selection | H0 score minus 2 | H0 cost |

Thresholds are inclusive. The quality allowance applies to the sum of scores across tasks. AFlow also checks whether a graph change caused the savings. HarnessMM fits grouped routers while excluding the current expansion tasks. See [the search implementation](../rsi_efficiency/search.py) and [paired criteria](../rsi_efficiency/evolution.py).

Selection chooses the lowest-cost eligible candidate, breaking ties by quality. If the shortlist is nonempty and none passes, the test still evaluates a ranked candidate. It first considers candidates matching or exceeding H0 quality and picks the cheapest. If all score below H0, it picks the highest quality, then the lowest cost. Inspect `selected`, `selection_winner`, and `fallback_h0` together in `search/deployment.json`.

## Read and resume a run

- `runs/<id>/matrix.json` contains the status and split summaries for the batch. Compare `quality` and `mean_total_tokens` on completed test splits. A completed H0 in the same batch enables `delta_vs_h0`.
- `runs/<id>/run.json` and `provenance.json` record source hashes, configuration, seeds, and model metadata. Each group, method, and benchmark has a separate folder with `manifest.json`, `selected.json`, and `summary.json`.
- Search cost and stopping information appear in `search/search.json`. A formal episode counts the settled trajectory, including the TAU user and evaluator when applicable. Confirmed usage also tracks charges for discarded attempts. Keep search cost separate from deployed test cost.

Resume a batch with the original ID, source tree, protocol, and compatible endpoint settings.

```bash
uv run --locked rsi run --id main-s01 --resume
```

Completed tasks are checked against their recorded execution and usage. Failed integrity checks require investigation. If TAU grading is pending and the original trajectory is intact, use `uv run --locked rsi regrade PATH_TO_EPISODE` on the directory containing `grading-request.json`. This retries grading without repeating the dialogue.
