# Rethinking a GFP and AAV Protein Design Benchmark with PACMAN

This repository accompanies our paper accepted at the [NeurIPS 2026 Workshop on AI for Drug Discovery: Bridging the Translation Gap (AI4DD)][ai4dd].

It contains the PACMAN implementation and scripts to reproduce the paper’s GFP and AAV benchmark experiments, figures, and tables. To get started, see [Benchmark files](#benchmark-files) and [Reproduce the main results](#reproduce-the-main-results).

[ai4dd]: https://ai4dd-neurips2026.github.io/

## Prerequisites

The scripts use Bash, `uv`, and Python 3.11–3.13. From the repository root, create the environment and install the locked dependencies:

```bash
uv sync --locked --python 3.13
```

The timing benchmark also needs `lscpu` and GNU `time` at `/usr/bin/time`. Exporting the method figure requires `drawio` and `pdftocairo`.

## Benchmark files

PACMAN uses the GFP and AAV benchmarks from GGS commit `033c543`. Obtain the
landscapes and checkpoints separately. Local paths are relative to the PACMAN
repository root.

| Dataset | File | Upstream source | Local path |
|---|---|---|---|
| GFP | Measured landscape | [GFP landscape CSV](https://github.com/kirjner/GGS/blob/033c543c44aa76655e4868bb71e5713c962401ea/data/GFP/ground_truth.csv) | `data/landscapes/GFP/ground_truth.csv` |
| GFP | CNN oracle | [GFP checkpoint](https://github.com/kirjner/GGS/blob/033c543c44aa76655e4868bb71e5713c962401ea/ckpt/GFP/mutations_0/percentile_0.0_1.0/cnn_oracle.ckpt) | `data/oracles/GFP/cnn_oracle.ckpt` |
| AAV | Measured landscape | [AAV landscape CSV](https://github.com/kirjner/GGS/blob/033c543c44aa76655e4868bb71e5713c962401ea/data/AAV/ground_truth.csv) | `data/landscapes/AAV/ground_truth.csv` |
| AAV | CNN oracle | [AAV checkpoint](https://github.com/kirjner/GGS/blob/033c543c44aa76655e4868bb71e5713c962401ea/ckpt/AAV/mutations_0/percentile_0.0_1.0/cnn_oracle.ckpt) | `data/oracles/AAV/cnn_oracle.ckpt` |

Use the `config.yaml` already included in each `data/oracles/` subdirectory.

[ggs]: https://github.com/kirjner/GGS/tree/033c543c44aa76655e4868bb71e5713c962401ea

## Create the starting pools

Recreate all four starting pools from the released measured landscapes with the
upstream [GGS `SequenceDataset`](https://github.com/kirjner/GGS/blob/033c543c44aa76655e4868bb71e5713c962401ea/ggs/data/sequence_dataset.py) implementation:

```bash
bash scripts/make_pools.sh
```

This overwrites `data/pools/<task>/base_seqs.csv`.

To create one pool:

```bash
uv run --locked python -m pacman.ggs.make_pools --task gfp_medium
```

## Run one experiment cell

Run

```bash
uv run --locked python -m pacman.run pacman \
    --task gfp_medium \
    --proposal-count 32768 \
    --seed 0
```

`--task` is required and accepts `gfp_medium`, `gfp_hard`, `aav_medium`, or `aav_hard`.

PACMAN options and defaults are:

- `--proposal-count 32768`
- `--prefilter-count 256`
- `--seed 0`
- `--substitutions 1 2 3`
- `--substitution-weights geometric` or `uniform`
- `--output-dir outputs/main/<task>`
- `--parent-source consensus` or `best`
- `--sampling local` or `independent`
- `--prefilter marginal` or `none`
- `--ranker association` or `random`

Each experiment cell writes `library.csv`, `scored_library.csv`, and `metrics.csv`
directly inside its output directory. The scored library contains the same 128
selected sequences as the library plus their oracle scores.

## Measured landscape


```bash
uv run --locked python -m pacman.run landscape \
    --protein GFP \
    --output outputs/landscapes/GFP.csv
```

The output contains one row per distinct sequence. Repeated measurements are collapsed by their exact sequence using the median.

## Reproduce the main results

The two ablation studies for Appendix Figures 5 and 6 run separately.

```bash
bash scripts/run_reproduction.sh
```

Its seven parts can also be run independently:

```bash
bash scripts/make_pools.sh
bash scripts/run_experiments.sh
bash scripts/run_landscapes.sh
bash scripts/run_benchmarks.sh
bash scripts/make_numbers.sh
bash scripts/make_figures.sh
bash scripts/make_tables.sh
```

## Construction benchmark

Run the four default constructions with GNU `time`:

```bash
bash scripts/run_benchmarks.sh
```

Each task runs single-threaded and writes elapsed wall time and maximum resident
memory to `outputs/benchmarks/<task>.txt`. The timed boundary includes Python
startup, starting-pool loading, and construction of the 128-sequence library;
CNN scoring is excluded.

## Paper numbers

After the main runs, controls, landscapes, and construction benchmarks exist,
compute the values cited in the paper with:

```bash
bash scripts/make_numbers.sh
```

This writes `outputs/numbers.json` and `outputs/numbers.md` with the same values rounded and ordered by paper section.

## Tables

Each manuscript table has its own module and can be generated independently. For example:

```bash
uv run --locked python -m pacman.tables.table1_results
```

To generate all four:

```bash
bash scripts/make_tables.sh
```

## Figure 5: proposal-count ablation


```bash
bash scripts/run_proposal_count_ablation.sh
```

To plot an already completed grid:

```bash
uv run --locked python -m pacman.figures.appendix_figure5_proposal_count_ablation \
    --input-dir outputs/proposal_count \
    --output outputs/figures/appendix_figure5_proposal_count_ablation.pdf
```

## Figure 6: substitution-count ablation


```bash
bash scripts/run_substitution_count_ablation.sh
```

## Outputs


- `main/<task>/`: the four default experiment cells.
- `controls/<task>/<variant>/`: the 16 seed-0 method-control cells.
- `proposal_count/<task>/<count>/`: proposal-count experiment cells.
- `substitutions/<task>/{exact,geometric,uniform}/<count>/`: substitution experiment cells.
- `landscapes/{GFP,AAV}.csv`: exact-identity-median landscape evaluations.
- `benchmarks/<task>.txt`: single-threaded construction time and peak memory.
- `numbers.json`: full-precision values computed from the completed reproduction.
- `numbers.md`: paper-ordered, rounded checklist of the computed values.
- `figures/`: generated PDFs.
- `tables/`: generated LaTeX tables.


## Clean generated output

Cleanup requires an explicit target:

```bash
uv run --locked python -m pacman.run clean figures
uv run --locked python -m pacman.run clean controls
uv run --locked python -m pacman.run clean substitutions
uv run --locked python -m pacman.run clean benchmarks
uv run --locked python -m pacman.run clean all
```

Use `--output-dir` to clean a different output directory inside this package.

## Files

- `src/pacman/run.py`: single-cell PACMAN, landscape-evaluation, and cleanup commands.
- `src/pacman/ggs/data/sequence_dataset.py`: upstream GGS data implementation from commit `033c543`.
- `src/pacman/ggs/make_pools.py`: recreate one starting pool from a measured landscape.
- `scripts/make_pools.sh`: recreate the four starting pools.
- `scripts/run_experiments.sh`: four main cells and sixteen seed-0 controls.
- `scripts/run_landscapes.sh`: GFP and AAV landscape evaluation.
- `scripts/run_benchmarks.sh`: benchmark the four default constructions with GNU `time`.
- `scripts/make_numbers.sh`: compute the JSON and Markdown paper-number audit.
- `scripts/make_figures.sh`: render the seven non-ablation manuscript figures.
- `scripts/make_tables.sh`: render the four manuscript tables.
- `scripts/run_reproduction.sh`: run the seven main reproduction steps in order.
- `scripts/run_proposal_count_ablation.sh`: proposal-count experiment grid.
- `scripts/run_substitution_count_ablation.sh`: substitution experiment grid.
- `src/pacman/figures/`: one module per figure plus shared rendering helpers.
- `src/pacman/tables/`: one module per table plus shared LaTeX helpers.
- `src/pacman/benchmark.py`: construct one default library without CNN scoring.
- `data/pools/` holds the four starting pools generated by `scripts/make_pools.sh`.
- `data/landscapes/` holds the measured landscapes obtained from GGS.
- `data/oracles/` holds the PACMAN oracle configurations and downloaded checkpoints.
- `pyproject.toml` and `uv.lock`: dependency definition and locked resolution.
