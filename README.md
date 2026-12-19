# lrdbench

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20937726.svg)](https://doi.org/10.5281/zenodo.20937726)
[![PyPI](https://img.shields.io/pypi/v/lrdbench.svg)](https://pypi.org/project/lrdbench/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://github.com/drc-sciml-research-lab/lrdbench/actions/workflows/tests.yml/badge.svg)](https://github.com/drc-sciml-research-lab/lrdbench/actions/workflows/tests.yml)
[![Docs](https://github.com/drc-sciml-research-lab/lrdbench/actions/workflows/docs.yml/badge.svg)](https://github.com/drc-sciml-research-lab/lrdbench/actions/workflows/docs.yml)
[![Package](https://github.com/drc-sciml-research-lab/lrdbench/actions/workflows/package.yml/badge.svg)](https://github.com/drc-sciml-research-lab/lrdbench/actions/workflows/package.yml)
[![Documentation](https://readthedocs.org/projects/lrdbench/badge/?version=latest)](https://lrdbench.readthedocs.io/)

**A reproducible benchmark framework for evaluating long-range dependence estimators on canonical, contaminated, and observational time series.**

**Project site:** [drc-sciml-research-lab.github.io/lrdbench](https://drc-sciml-research-lab.github.io/lrdbench/) (GitHub Pages).

**Versioned documentation:** [lrdbench.readthedocs.io](https://lrdbench.readthedocs.io/) (Read the Docs).

Release version: `2.2.0`. Releases are archived on Zenodo — cite the concept DOI
[`10.5281/zenodo.20937726`](https://doi.org/10.5281/zenodo.20937726) (it always resolves to the
latest archived version) or use `CITATION.cff`.

**Version 2.2:** `2.2.0` adds exact `AR1` and `ARFIMA1d0` generators, sequential `compound`
contamination (plus `basis` selection for `polynomial_trend`), `lrdbench.fgn_bootstrap`
Durbin–Levinson unknown-mean fGn MLE utilities, and `ci_method: "asymptotic"` support for
`ModifiedLocalWhittle` and `WaveletAbryVeitch`, building on `2.1.0` (canonical seed policy 3, exact
generator simulation defaults, portable JSON estimate caching v4, and output contract `1.2.0`). The
repository also retains the audited confirmation results and rebuilt manuscript sources merged in
[PR #3](https://github.com/drc-sciml-research-lab/lrdbench/pull/3) (`2.0.0`). Review the
[migration notes](docs/migration.md) before comparing results with earlier releases (`2.0.0` or
`1.2.1`). Start with the [audited confirmation guide](docs/confirmation_benchmark.md) for the
current experiment, reproduction paths and publication status. The full raw results archive still
awaits public deposition; the software DOI does not identify that archive.

`lrdbench` is a research-oriented benchmarking framework for studying the behaviour of long-range dependence (LRD) estimators across three distinct settings:

- **ground-truth mode** for canonical synthetic time series with declared target truth;
- **stress-test mode** for synthetic time series under controlled contamination;
- **observational mode** for biomedical or user-provided time series without benchmark truth.

The framework is designed to support:

- rigorous comparison of classical and new LRD estimators;
- bundled temporal, spectral, geometric, wavelet, aggregation, and data-driven estimator families;
- uncertainty-aware benchmarking, including empirical interval coverage where applicable;
- robustness analysis under explicit constant offsets, internal steps, heavy-tailed noise, outliers, and polynomial trends;
- experimental data-driven baselines, including Random Forest, SVR, CNN, and LSTM estimators;
- transparent failure analysis and validity-rate reporting;
- manifest-driven, provenance-complete, reproducible benchmark execution.

---

## Why this project exists

The framework makes the following parts of an LRD-estimation experiment explicit:

- canonical synthetic processes with known targets;
- contamination-induced estimator instability;
- uncertainty quantification and interval coverage;
- observational biomedical time series with no benchmark truth;
- extensible enrolment of new estimators under a common interface.

The aim is to make the assumptions, implementation choices and evidence behind a comparison inspectable.

It is especially intended to support the careful evaluation of the hypothesis that many classical second-order LRD estimators behave well in their intended stationary finite-variance regime, but become unstable, miscalibrated, or non-identifiable under nonstationarity, heavy-tailed fluctuations, artefacts, and other out-of-regime conditions.

---

## Scope

`lrdbench` is a **research benchmark framework**. It is **not**:

- a clinical decision system;
- a diagnostic tool;
- a guarantee of “true LRD” in arbitrary empirical signals;
- a universal ranking oracle for all estimators in all regimes.

Benchmark results must always be interpreted in light of:

- the declared benchmark mode;
- the target estimand;
- the source specification;
- the contamination design;
- the metric definitions;
- the aggregation and leaderboard rules.

See [`RESEARCH_USAGE.md`](RESEARCH_USAGE.md) for the full policy.

---

## Core features

### Benchmark modes
- **Ground-truth mode**
  - bias, MAE, RMSE
  - empirical coverage
  - interval width
  - validity rate
  - runtime and efficiency

- **Stress-test mode**
  - estimate drift
  - degradation ratios
  - validity collapse
  - coverage collapse
  - robustness leaderboards

- **Observational mode**
  - instability across windows
  - preprocessing sensitivity
  - resampling variability
  - failure analysis
  - stability leaderboards

### Supported data sources
- 9 built-in synthetic generators:
  - `fGn`
  - `fBm`
  - `ARFIMA` (ARFIMA(0,d,0))
  - `ARFIMA1d0` (exact stationary mixed ARFIMA(1,d,0))
  - `AR1` (exact stationary Gaussian AR(1) short-memory null)
  - `MRW`
  - `fOU`
  - `NonstationaryLRD` (LRD under controlled nonstationarity)
  - `multi_timescale` (short-memory superposition of AR(1) timescales; an apparent-LRD null)
- 7 built-in contamination operators (`polynomial_trend`, `outliers`, `level_shift`,
  `constant_offset`, `step_change`, `heavy_tail_noise`, and sequential `compound`) plus 5
  preprocessing/correction operators
- custom CSV and inline-table datasets

### Reporting
- HTML reports
- Markdown reports
- CSV exports
- Parquet result stores
- JSON metadata exports
- LaTeX tables for publication workflows

### Extensibility
- pluggable estimator interface
- manifest-driven benchmark runs
- explicit estimator metadata and estimand declarations
- run-local supervised training for built-in ML/NN baseline estimators
- registry-based component enrolment

### Bundled estimators
- temporal Hurst-proxy methods: `RS`, `DFA`, `DMA`, `AbsoluteMoment`, `Variance`,
  `VarianceResidual`
- spectral long-memory methods: `GPH`, `Periodogram`, `WhittleMLE`,
  `ModifiedLocalWhittle`
- geometric and wavelet Hurst-proxy comparators
- spectral-exponent and timescale methods: `PeriodogramBeta` (`β`), `ACFDecay` (`τ`)
- LRD discriminators (decision estimand `lrd_class`): `ThresholdHurstDiscriminator`,
  `LowFreqSpectralDiscriminator`, `ScaleCrossoverDiscriminator`, `ICModelSelectDiscriminator`
- experimental data-driven baselines: `MLRandomForest`, `MLSVR`, `MLCNN`, `MLLSTM`

See [`docs/bundled_estimators.md`](docs/bundled_estimators.md) and
[`docs/estimator_status.md`](docs/estimator_status.md) for names, targets, and interpretation
status.

---

## Design principles

`lrdbench` is built around a few non-negotiable principles:

1. **Explicit estimands**  
   Every estimator must declare the quantity it is intended to estimate.

2. **Mode-aware evaluation**  
   Truth-based metrics are not used where truth does not exist.

3. **Failure transparency**  
   Invalid outputs, crashes, and missing uncertainty are recorded explicitly.

4. **Provenance preservation**  
   Every benchmark result is traceable to a manifest, source, estimator configuration, and software version.

5. **Reproducibility first**  
   A benchmark run should be reproducible from a single manifest plus the relevant package version and data sources.

---

## Installation

### Core installation

```bash
pip install lrdbench
```

### First run

After installing with reporting support, run the smallest packaged benchmark:

```bash
pip install "lrdbench[reports]"
lrdbench run smoke_ground_truth
```

From a repository checkout, the same quickstart is available as:

```bash
pip install -e ".[reports]"
python examples/quickstart_pure.py
```

The command prints the run identifier, result store, HTML report path, and output validation
command. See the [quickstart tutorial](docs/tutorials/quickstart.md) for the full walkthrough.

### Preview before running

Use `--dry-run` when you want to inspect the benchmark grid before fitting estimators or writing
outputs:

```bash
lrdbench run smoke_ground_truth --dry-run
```

The preview prints the benchmark mode, materialised record count, enrolled estimator count, total
fit jobs, clean/contaminated split for stress tests, and global seed. This is the recommended first
step before launching public-medium, custom, or data-driven suites.

### Data-driven smoke benchmark

The RF/SVR data-driven smoke suite uses optional scikit-learn dependencies:

```bash
pip install "lrdbench[ml,reports]"
lrdbench run smoke_data_driven
```

From a repository checkout:

```bash
pip install -e ".[ml,reports]"
lrdbench run configs/suites/smoke_data_driven.yaml
python examples/data_driven_baseline_benchmark.py
```

Data-driven estimators are trained from the manifest-declared `ml_training` block and should be
interpreted relative to that synthetic training distribution. See
[`docs/data_driven_estimators.md`](docs/data_driven_estimators.md).

---

## Repository layout

- `src/lrdbench/` — distributable Python library, CLI, and packaged suite configs (`configs/suites/`, `configs/contracts/`).
- `tests/`, `examples/`, `notebooks/`, `docs/` — test suite, runnable scripts, Jupyter tutorials, and MkDocs sources.
- `paper/` — JOSS software manuscript sources (`paper/paper.md`, `paper/paper.bib`, reproducible figures).
- `benchmark_experiment/` — archived confirmation study evidence and audit exports (retained in Git; excluded from PyPI wheels and source distributions).

---

## Community, support, and code of conduct

Contributions, third-party estimator proposals, and bug reports are welcome. See
[`CONTRIBUTING.md`](CONTRIBUTING.md), follow the
[`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), and open questions or issues on the
[GitHub issue tracker](https://github.com/drc-sciml-research-lab/lrdbench/issues).

---

## Citation

If you use `lrdbench` in academic work, cite [`CITATION.cff`](CITATION.cff) or the Zenodo concept
DOI [`10.5281/zenodo.20937726`](https://doi.org/10.5281/zenodo.20937726), and review
[`docs/citation.md`](docs/citation.md) for metadata to report alongside published benchmarks.
