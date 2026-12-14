# RSI-Efficiency

Measure how much inference a task harness uses and how well it solves the task. This repository compares seven methods on five benchmarks using a fixed evaluation protocol. For each method and benchmark, it reports mean quality and mean tokens per complete episode.

The release includes the experiment runner, model and search settings, task assignments, benchmark adapters, and tests. It downloads public inputs separately. You can run a search from an empty `runs/` directory.

| Method | IFBench | ALFWorld | HotpotQA | τ²-Bench | AppWorld |
| --- | :---: | :---: | :---: | :---: | :---: |
| H0 | ✓ | ✓ | ✓ | ✓ | ✓ |
| Caveman | ✓ | ✓ | ✓ | ✓ | ✓ |
| GEPA-P | ✓ | ✓ | ✓ | ✓ | ✓ |
| ACE | ✓ | ✓ | ✓ | ✓ | ✓ |
| RRSI | ✓ | ✓ | ✓ | ✓ | ✓ |
| AFlow | ✓ | | ✓ | | |
| HarnessMM | | ✓ | | ✓ | ✓ |

H0 runs the reference harness. Caveman adds a fixed instruction to task calls. The remaining five methods search for a harness before testing it. The [reproduction guide](docs/reproduction.md) covers the two seed groups, search rules, optional baseline reuse, recovery, and output files.

## Install

Use a Git clone on Linux. Run the commands from the repository root. The runner records the current Git revision and source hashes for each experiment.

- Install Git, [uv](https://docs.astral.sh/uv/), and Python 3.12. The locked dependencies include native extensions. A C/C++ toolchain, Make, CMake, and Python development headers may be needed if wheels are unavailable.
- For AFlow and RRSI, install Bubblewrap (`bwrap`) and libseccomp on a host that permits unprivileged user namespaces.
- For HarnessMM, install Node.js 20 or newer.
- AppWorld uses a separate Python environment because its dependencies require Pydantic 1. The runner selects that interpreter automatically.

```bash
uv sync --locked
uv sync --project environments/app --locked
uv run --locked rsi check
uv run --locked rsi list
```

The last two commands verify and list the 30 configured method–benchmark combinations. Neither command needs an API key or benchmark download. You can omit the second sync when you do not use AppWorld.

## Check the installation without model calls

Download the public tokenizer vocabulary once. The command verifies its SHA-256 checksum and uses `.cache/tiktoken/` by default. You can set `TIKTOKEN_CACHE_DIR` to a writable directory before preparing and running.

```bash
uv run --locked rsi prepare tokenizer
uv run --locked pytest -q tests/test_prompt_search.py -k first_search_without_baselines
uv run --locked pytest -q tests/test_run_resume.py -k empty_shortlist
```

These tests simulate model responses. They exercise search without saved H0 runs, fresh test evaluation when no candidate survives, and recovery. To run the full suite, install the system tools above and run `uv run --locked pytest -q`. Native integration tests that need unprepared benchmarks are skipped. Use `uv run --locked ruff check .` for linting.

## Run IFBench

First prepare the public tasks and NLTK resources. The command verifies the pinned input files.

```bash
uv run --locked rsi prepare IFB
uv run --locked rsi check --data IFB
cp -n .env.example .env
```

Edit `.env` locally. Set `BASE_URL_0`, `API_KEY_0`, and `MODEL_0` for a task endpoint. Search also requires `BASE_URL_OPT`, `API_KEY_OPT`, and `MODEL_OPT` for a reflection endpoint. Use a base URL ending in `/v1` or a full Chat Completions URL. The template contains placeholder URLs and empty credentials.

The reference model IDs are defined in [configs/experiment.toml](configs/experiment.toml). Access to these models depends on your provider. To run a different model, update the corresponding protocol field and the matching model ID in `.env` together. Report model substitutions when comparing results. See [endpoint requirements](docs/reproduction.md#model-endpoints) for streaming and token accounting.

**The following commands make model calls and can incur charges.** The first runs the full IFBench test split. The second exercises one search round without selection or test.

```bash
uv run --locked rsi run --method H0 --benchmark IFB --group S01 --id ifb-h0 --task-slots 0
uv run --locked rsi run --method GEPA-P --benchmark IFB --group S01 --id ifb-check \
  --validate-proposal --task-slots 0 --reflection-slots OPT
```

Read the results in `runs/ifb-h0/matrix.json`. Each new batch needs a unique ID. To continue an interrupted batch, use `uv run --locked rsi run --id ifb-h0 --resume`.

## Repository layout

| Path | Contents |
| --- | --- |
| [rsi_efficiency/](rsi_efficiency/) | CLI, task execution, search, grading, and accounting |
| [configs/](configs/) | Experiment settings, prompts, and method templates |
| [manifests/frozen/v3/](manifests/frozen/v3/) | Ordered task IDs, groups, splits, source paths, and checksums |
| [sources/](sources/) | [Public inputs](sources/data.json), [upstream revisions](sources/upstream.json), and [source bindings](sources/bindings.json) |
| [external/](external/) | Selected third-party code and configuration |
| [tests/](tests/) | Simulated runs, recovery tests, and benchmark integrations |

Keep `.env`, `data/`, `runs/`, and `reports/` local. Run folders can contain prompts, model responses, API usage records, and benchmark content. The repository excludes these folders from version control.

## License

The original code in this repository is available under the [Apache License 2.0](LICENSE). Third-party code and assets retain their own terms. See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and links to the bundled license files.
