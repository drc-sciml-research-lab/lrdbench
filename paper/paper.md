---
title: 'lrdbench: A reproducible, mode-aware Python framework for benchmarking long-range dependence estimators'
tags:
  - Python
  - time series
  - long-range dependence
  - Hurst exponent
  - benchmarking
  - uncertainty quantification
  - reproducibility
authors:
  - name: Davian R. Chin
    orcid: 0009-0003-9434-3919
    corresponding: true
    affiliation: 1
affiliations:
  - name: Department of Biomedical Engineering, University of Reading, United Kingdom
    index: 1
    ror: 05v62cm79
date: 8 December 2026
bibliography: paper.bib
---

# Summary

Estimating long-range dependence (LRD), self-similarity, and power-law scaling via the Hurst exponent $H$, fractional memory parameter $d$, or spectral slope $\beta$ is central across hydrology, neurophysiology, physics, and econometrics [@hurst1951; @mandelbrot1968; @beran1994; @linkenkaerhansen2001]. Yet estimator comparisons remain fragile because temporal, spectral, geometric, and wavelet methods target subtly different mathematical objects, rely on distinct scale or bandwidth windows, and degrade unevenly under trends, jumps, heavy tails, and short-memory crossovers [@taqqu1995; @alessio2002; @morris2019].

`lrdbench` is an open-source, manifest-driven Python framework (MIT license, installable via `pip install lrdbench`) built on NumPy [@harris2020_numpy] and SciPy [@virtanen2020_scipy] for reproducible benchmarking of LRD and scaling estimators. Release `2.2.0` bundles 27 estimators across seven families (temporal, spectral, geometric, wavelet, timescale, discrimination, and optional data-driven baselines), nine exact or controlled synthetic generators, seven contamination operators, five empirical/oracle correction operators, 35 catalogued metrics, and 25 packaged suites. Crucially, `lrdbench` enforces three distinct evaluation modes—`ground_truth`, `stress_test`, and `observational`—so truth-based accuracy metrics are never applied where no ground truth exists.

# Statement of need

Published comparisons of LRD estimators routinely suffer from four methodological pitfalls:

1. **Estimand conflation:** Scale-domain proxies ($H$), semiparametric memory parameters ($d$), low-frequency spectral exponents ($\beta$), exponential autocorrelation timescales ($\tau$), and binary LRD classification scores are frequently pooled into single accuracy tables without accounting for model-dependent mappings [@beran1994; @taqqu1995].
2. **Idealized testbeds and silent failure masking:** Benchmarking exclusively on clean fractional Gaussian noise (fGn) overlooks polynomial trends, level shifts, outliers, and short-memory ARMA crossovers, while clipping out-of-range slopes hides numerical breakdowns.
3. **Missing uncertainty evaluation:** Estimator rankings rarely audit whether bootstrap or asymptotic confidence intervals achieve nominal coverage or collapse away from white noise.
4. **Truth-free overclaiming:** Empirical recordings (such as EEG/MEG) lack known $H$; using benchmark comparisons to assert "true LRD" in observational data confuses estimator stability with causal identification.

`lrdbench` addresses these gaps for statisticians, computational neuroscientists, physicists, and method developers by turning benchmark protocols into deterministic, schema-validated YAML manifests with explicit failure accounting and machine-readable output contracts. By design, `lrdbench` is a methodological audit instrument—not a clinical diagnostic tool or a universal estimator oracle.

# State of the field

Existing scientific software falls into two disjoint groups: single-ecosystem estimator libraries and general-purpose benchmark or simulation runners. Specialized Python packages such as `fathon` [@bianchi2020_fathon], `MFDFA` [@gorjao2022_mfdfa], and `nolds` [@scholzel2019_nolds] provide fast DFA, multifractal, or rescaled-range estimators, while `antropy` [@vallat2025_antropy], `EntropyHub` [@flood2021_entropyhub], `NeuroKit2` [@makowski2021_neurokit2], `NeuroDSP` [@cole2019_neurodsp], `specparam` [@donoghue2020], and `pyhctsa` [@moore2026_pyhctsa] target broader complexity, entropic, aperiodic spectral, or feature-extraction workflows. Conversely, Julia's `LongMemory.jl` [@veravaldes2025_longmemory] implements estimation and forecasting for fractional models without a contamination harness, and generic frameworks such as `benchopt` [@moreau2022_benchopt], `rsimsum` [@gasparini2018_rsimsum], and `SimDesign` [@chalmers2020_simdesign] lack fractional-process generators and LRD-specific estimand guards.

| Package | Multi-family LRD estimators | Exact LRD & null generators | Paired contamination & correction | Mode-aware estimand guards | Interval coverage & failure taxonomy | CLI manifests & plugins |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `lrdbench` | Yes (27, 7 families) | Yes (9) | Yes (7 + 5) | Yes | Yes | Yes |
| `fathon` [@bianchi2020_fathon] | DFA/MFDFA/DCCA/HT | No | No | No | No | No |
| `MFDFA` [@gorjao2022_mfdfa] | MFDFA | Minimal | No | No | No | No |
| `nolds` [@scholzel2019_nolds] | R/S, DFA | Minimal (`fbm`) | No | No | No | No |
| `NeuroKit2` / `NeuroDSP` | Fractal/aperiodic | Basic | No | No | No | No |
| `LongMemory.jl` [@veravaldes2025_longmemory] | Parametric/spectral | Yes | No | No | Asymptotic SE | No |
| `benchopt` / `rsimsum` / `SimDesign` | User-supplied | User-supplied | User-supplied | No | Monte Carlo only | Generic |

Extending an array-level estimator library with YAML manifest schemas, canonical seed hashing, paired parent–descendant contamination tracking, mode-enforced evaluators, and public output contracts would invert those libraries' lightweight, single-purpose scope. Instead, `lrdbench` supplies the reproducible benchmarking harness and integrates external packages directly through its third-party plugin interface.

# Software design

`lrdbench` implements a staged pipeline driven by a validated `BenchmarkManifest` (\autoref{fig:arch}):

![Pipeline architecture and extension contracts of `lrdbench` (`v2.2.0`).\label{fig:arch}](figures/architecture.pdf){ width=100% }

Five design principles govern the architecture:

1. **Explicit estimands and conservative status labels:** Every estimator declares a `target_estimand` (`hurst_scaling_proxy`, `long_memory_parameter`, `spectral_exponent_beta`, `timescale_tau`, or `lrd_class`) and an implementation maturity label (`baseline`, `approximate`, `experimental`, or `reference-grade`; none is promoted to `reference-grade` yet). Legacy manifest names such as `ModifiedLocalWhittle` (ordinary Gaussian local Whittle) and `WaveletJensen` (two-band heuristic) are preserved for backwards compatibility with explicit documentation warnings.
2. **Mode-aware validation:** `validation.py` enforces metric admissibility so truth-requiring metrics (`bias`, `mae`, `rmse`, `coverage`, `roc_auc`) raise validation errors in `observational` mode, whereas truth-free diagnostics (`validity_rate`, `instability`, `preprocessing_sensitivity`, `pairwise_estimator_disagreement`) remain admissible.
3. **Failure transparency without silent clipping:** Estimators return immutable `EstimateResult` records. Slopes are left unclipped with out-of-range diagnostics, and short or ill-conditioned fits emit `valid=False` categorized into four taxonomy codes (`insufficient_signal`, `estimator_exception`, `missing_uncertainty`, `invalid_fit`).
4. **Canonical provenance and portable caching:** `seeding.py` implements Seed Policy 3 via SHA-256 hashing of type-tagged canonical UTF-8 JSON frames invariant to mapping key order. Exact generators use $O(n \log n)$ Davies–Harte sampling [@davies1987] for `fGn`, `fBm`, `ARFIMA`, `ARFIMA1d0`, and `NonstationaryLRD`, plus exact continuous `fOU` [@cheridito2003], stationary `AR1`, `MRW`, and `multi_timescale` nulls. Execution supports thread or spawn process pools, sharding, and atomic RFC-8259 JSON estimate caches (`v4`, replacing pickle). All exports conform to `public_output_contract.json` (`v1.2.0`), checked by `lrdbench validate-output`.
5. **Modular extensibility:** New estimators implement `BaseEstimator` (`spec` and `fit`) and enroll via `LRD_BENCH_ESTIMATOR_PLUGIN` / `LRD_BENCH_ESTIMATOR_PLUGIN_PATH` without modifying core code, aided by `lrdbench.testing` smoke assertions. Optional `[reports]`, `[parquet]`, `[ml]`, and `[nn]` extras isolate heavier `scikit-learn` and `PyTorch` baselines.

A reproducible benchmark requires only three CLI steps:

```bash
lrdbench run public_small_stress_contamination --dry-run
lrdbench run public_small_stress_contamination
lrdbench validate-output reports/public_small/<run_id>
```

Running the bundled stress-test and observational pipelines (\autoref{fig:bench}) illustrates why mode-aware diagnostics matter. On synthetic fGn ($n = 1024$, $H \in \{0.3, 0.5, 0.7, 0.85\}$), the interior Mallat pyramid `WaveletAbryVeitch` (`db4`) estimator [@abry1998; @veitch1999] maintains identical MAE (`0.051`) under clean and quadratic polynomial trend conditions while degrading to `0.118` under a midpoint step change, whereas `Higuchi` [@higuchi1988] (`0.037` to `0.357`), `DFA` [@peng1994; @kantelhardt2001] (`0.047` to `0.235`), `ModifiedLocalWhittle` [@robinson1995] (`0.052` to `0.402`), `GPH` [@geweke1983] (`0.119` to `0.729`), and `RS` (`0.064` to `0.228`) drift substantially. On four 10-second `OpenNeuro ds002691` EEG segments [@delorme2020_ds002691], mean unclipped proxies span `0.84` (`RS`) to `1.22` (`GPH`) with perturbation shifts (`PSens`) up to `0.058`, exposing `0.99` stationary boundary clamping in `ModifiedLocalWhittle`.

![Reproducible stress-test and truth-free observational comparison across six classical estimators (`R/S`, `DFA`, `GPH`, `ModifiedLocalWhittle`, `Higuchi`, and `WaveletAbryVeitch`).\label{fig:bench}](figures/illustrative_benchmark.pdf){ width=100% }

# Research impact statement

`lrdbench` provides the execution and auditing backbone for an ongoing methodological research programme on LRD inference under misspecification. Notably, the audited `v2.0.0` confirmation campaign archived directly in the repository spans 66,000 independent clean parents, 4,767,000 clean and contaminated point fits across 21 estimator pipelines, and 278,860,500 bootstrap-statistic attempts (the software concept DOI `10.5281/zenodo.20937726` identifies software releases rather than external raw data deposits). Ongoing companion manuscripts—an expanded ADEMP simulation benchmark across 32 classical pipelines and a theoretical analysis of scale-energy "variance trap" obstructions—build directly on the exact generators, `compound` contaminations, and Durbin–Levinson parametric fGn bootstrap utilities added through `v2.2.0`.

Beyond those studies, `lrdbench` is distributed on PyPI, archived on Zenodo, documented on Read the Docs and GitHub Pages, and verified across Python 3.11 and 3.12 by CI pipelines running strict `ruff` linting, strict `mypy` type checking (`disallow_untyped_defs`), documentation link/contract audits, wheel installation tests, and 668 automated `pytest` cases (89.5% statement and 77.3% branch coverage across `src/lrdbench/`).

# AI usage disclosure

Generative AI coding and writing assistants (including OpenAI Codex and large language model tools) were used to assist with code refactoring, unit-test scaffolding, documentation updates, and drafting portions of this manuscript; the repository history also retains 18 historical commits attributed to `Codex <codex@localhost>` during the `v2.0.0` remediation campaign prior to introducing strict human-attribution commit hooks. All architectural design decisions, mathematical derivations, estimand rules, and scientific claims were authored and verified by the human author, who validated every module through strict static typing, independent numerical/covariance checks, full test-suite execution, and manual editorial review, and assumes full responsibility for the published software and manuscript.

# Acknowledgements

This research received no specific grant from public, commercial, or not-for-profit funding agencies. The author thanks the maintainers of NumPy, SciPy, pandas, Matplotlib, PyWavelets, scikit-learn, and PyTorch, as well as the OpenNeuro `ds002691` contributors for releasing CC0 EEG recordings.

# References
