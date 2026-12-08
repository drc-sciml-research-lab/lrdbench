"""Generate reproducible vector and raster figures for the lrdbench JOSS manuscript."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from lrdbench.manifest import manifest_from_mapping
from lrdbench.output_contract import validate_output_contract
from lrdbench.runner import BenchmarkRunner

REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"

NAVY = "#163A5F"
TEAL = "#1B6B7A"
AMBER = "#D97706"
CRIMSON = "#B91C1C"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"
BORDER_GREY = "#CBD5E1"


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    *,
    edge: str = NAVY,
    face: str = LIGHT_BG,
    title_color: str = NAVY,
    lw: float = 1.3,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.45,rounding_size=1.1",
        linewidth=lw,
        edgecolor=edge,
        facecolor=face,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2.0,
        y + h - 2.2,
        title,
        ha="center",
        va="top",
        fontsize=8.6,
        fontweight="bold",
        color=title_color,
        zorder=3,
    )
    ax.text(
        x + w / 2.0,
        y + h - 4.7,
        body,
        ha="center",
        va="top",
        fontsize=7.3,
        color="#1E293B",
        linespacing=1.28,
        zorder=3,
    )


def _arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, color: str = SLATE) -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=4.5,head_width=2.8",
        linewidth=1.35,
        color=color,
        zorder=4,
    )
    ax.add_patch(arr)


def generate_architecture_figure() -> None:
    """Render the lrdbench pipeline and extension-contract diagram."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.2, 5.2), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    ax.text(
        50,
        50.1,
        "lrdbench Architecture: Manifest-Driven Execution, Mode Enforcement & Extension Contracts",
        ha="center",
        va="top",
        fontsize=10.8,
        fontweight="bold",
        color=NAVY,
    )

    row1_y, box_h, box_w = 34.0, 11.4, 21.0
    xs = [2.0, 27.0, 52.0, 77.0]

    _draw_box(
        ax,
        xs[0],
        row1_y,
        box_w,
        box_h,
        "1. Manifest & Validation",
        "YAML / dict specification\nMode-aware metric rules\nEstimand compatibility checks",
        edge=NAVY,
    )
    _draw_box(
        ax,
        xs[1],
        row1_y,
        box_w,
        box_h,
        "2. Seed Policy 3",
        "Type-tagged JSON + SHA-256\nMapping-order invariance\nDeterministic child streams",
        edge=NAVY,
    )
    _draw_box(
        ax,
        xs[2],
        row1_y,
        box_w,
        box_h,
        "3. Data Materialisation",
        "9 exact synthetic generators\nObservational CSV / inline\nProvenance & TruthSpec logs",
        edge=TEAL,
        title_color=TEAL,
    )
    _draw_box(
        ax,
        xs[3],
        row1_y,
        box_w,
        box_h,
        "4. Perturbation Grid",
        "7 contamination operators\n5 empirical/oracle corrections\nPaired clean_record_id links",
        edge=TEAL,
        title_color=TEAL,
    )

    for i in range(3):
        _arrow(ax, xs[i] + box_w + 0.55, row1_y + box_h / 2.0, xs[i + 1] - 0.55, row1_y + box_h / 2.0)

    # Connector from Stage 4 bottom down and back left to Stage 5 top
    mid_y = 29.7
    x_right = xs[3] + box_w / 2.0
    x_left = xs[0] + box_w / 2.0
    ax.plot(
        [x_right, x_right, x_left],
        [row1_y - 0.45, mid_y, mid_y],
        color=SLATE,
        linewidth=1.35,
        zorder=4,
    )

    row2_y = 14.8
    _arrow(ax, x_left, mid_y, x_left, row2_y + box_h + 0.48, color=SLATE)

    _draw_box(
        ax,
        xs[0],
        row2_y,
        box_w,
        box_h,
        "5. Optional ML Prep",
        "Run-local ml_training grid\nRF, SVR, CNN, LSTM baselines\nSHA-256 artefact indexing",
        edge=SLATE,
        title_color=SLATE,
    )
    _draw_box(
        ax,
        xs[1],
        row2_y,
        box_w,
        box_h,
        "6. Execution Engine",
        "27 built-ins + env plugins\nPortable JSON v4 cache\nThread & process pools",
        edge=NAVY,
    )
    _draw_box(
        ax,
        xs[2],
        row2_y,
        box_w,
        box_h,
        "7. Mode-Aware Evaluator",
        "35 metrics across 3 modes\nEstimator, paired & block CIs\n4-code failure taxonomy",
        edge=TEAL,
        title_color=TEAL,
    )
    _draw_box(
        ax,
        xs[3],
        row2_y,
        box_w,
        box_h,
        "8. Outputs & Contract",
        "HTML / CSV / Parquet / LaTeX\nWeighted leaderboards\nPublic Contract v1.2.0",
        edge=NAVY,
    )

    for i in range(3):
        _arrow(ax, xs[i] + box_w + 0.55, row2_y + box_h / 2.0, xs[i + 1] - 0.55, row2_y + box_h / 2.0)

    # Extension strip at bottom
    ext_y, ext_h, ext_w = 1.6, 8.6, 29.8
    ext_xs = [2.0, 35.1, 68.2]
    _draw_box(
        ax,
        ext_xs[0],
        ext_y,
        ext_w,
        ext_h,
        "Estimator Contract (BaseEstimator)",
        "Explicit target_estimand & maturity status;\nunclipped slopes & explicit valid=False",
        edge=AMBER,
        face="#FFFBEB",
        title_color="#92400E",
        lw=1.15,
    )
    _draw_box(
        ax,
        ext_xs[1],
        ext_y,
        ext_w,
        ext_h,
        "Zero-Fork Plugin Discovery",
        "LRD_BENCH_ESTIMATOR_PLUGIN(_PATH)\nwraps external libs (fathon, MFDFA, nolds)",
        edge=AMBER,
        face="#FFFBEB",
        title_color="#92400E",
        lw=1.15,
    )
    _draw_box(
        ax,
        ext_xs[2],
        ext_y,
        ext_w,
        ext_h,
        "Verification & Audit Tooling",
        "lrdbench.testing author smoke checks\n& lrdbench validate-output schema audit",
        edge=AMBER,
        face="#FFFBEB",
        title_color="#92400E",
        lw=1.15,
    )

    # Subtle upward dashed pointers from extension strip to Execution Engine & Evaluator
    _arrow(ax, ext_xs[0] + ext_w * 0.65, ext_y + ext_h + 0.45, xs[1] + box_w * 0.35, row2_y - 0.45, color=AMBER)
    _arrow(ax, ext_xs[1] + ext_w * 0.45, ext_y + ext_h + 0.45, xs[1] + box_w * 0.65, row2_y - 0.45, color=AMBER)
    _arrow(ax, ext_xs[2] + ext_w * 0.35, ext_y + ext_h + 0.45, xs[3] + box_w * 0.40, row2_y - 0.45, color=AMBER)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(FIG_DIR / "architecture.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_illustrative_benchmark_figure() -> dict[str, object]:
    """Run deterministic stress-test and observational vignettes and plot Figure 2."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    estimators = [
        {
            "name": "WaveletAbryVeitch",
            "family": "wavelet",
            "target_estimand": "hurst_scaling_proxy",
            "supports_ci": True,
            "params": {"wavelet": "db4", "n_bootstrap": 0},
        },
        {
            "name": "GPH",
            "family": "spectral",
            "target_estimand": "hurst_scaling_proxy",
            "supports_ci": True,
            "params": {"n_bootstrap": 0},
        },
        {
            "name": "ModifiedLocalWhittle",
            "family": "spectral",
            "target_estimand": "hurst_scaling_proxy",
            "supports_ci": True,
            "params": {"n_bootstrap": 0},
        },
        {
            "name": "DFA",
            "family": "temporal",
            "target_estimand": "hurst_scaling_proxy",
            "supports_ci": False,
            "params": {"n_bootstrap": 0, "detrend_order": 1},
        },
        {
            "name": "RS",
            "family": "temporal",
            "target_estimand": "hurst_scaling_proxy",
            "supports_ci": True,
            "params": {"n_bootstrap": 0},
        },
        {
            "name": "Higuchi",
            "family": "geometric",
            "target_estimand": "hurst_scaling_proxy",
            "supports_ci": True,
            "params": {"input_representation": "increments", "n_bootstrap": 0},
        },
    ]

    labels_pretty = {
        "WaveletAbryVeitch": "Wavelet AV (db4)",
        "GPH": "GPH (H = d + 0.5)",
        "ModifiedLocalWhittle": "Local Whittle",
        "DFA": "DFA (order 1)",
        "RS": "R/S",
        "Higuchi": "Higuchi (inc.)",
    }
    order = ["WaveletAbryVeitch", "ModifiedLocalWhittle", "GPH", "DFA", "Higuchi", "RS"]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        stress_manifest = manifest_from_mapping(
            {
                "manifest_id": "joss_illustrative_stress_v1",
                "name": "joss_illustrative_stress",
                "mode": "stress_test",
                "source": {
                    "type": "generator_grid",
                    "generators": [
                        {
                            "family": "fGn",
                            "params": {"H": [0.3, 0.5, 0.7, 0.85], "n": [1024], "sigma": [1.0]},
                            "replicates": 8,
                        }
                    ],
                },
                "contamination": {
                    "include_clean": True,
                    "operators": [
                        {
                            "name": "polynomial_trend",
                            "params": {"order": [2], "strength": [1.0], "basis": ["cumulative"]},
                        },
                        {
                            "name": "step_change",
                            "params": {"shift": [1.5], "position": [0.5]},
                        },
                    ],
                },
                "estimators": estimators,
                "metrics": [
                    "bias",
                    "mae",
                    "estimate_drift",
                    "relative_degradation_ratio",
                    "validity_rate",
                    "runtime",
                ],
                "leaderboards": [
                    {
                        "name": "illustrative_stress",
                        "mode": "stress_test",
                        "component_metrics": ["mae", "estimate_drift", "validity_rate", "runtime"],
                        "weights": {"mae": 0.4, "estimate_drift": 0.3, "validity_rate": 0.2, "runtime": 0.1},
                        "ranking_rule": "weighted_rank",
                        "tie_break_rule": "best_primary_metric",
                    }
                ],
                "report": {"formats": ["csv"], "export_root": str(tmp_path / "stress_out")},
                "seeds": {"global_seed": 20261208},
                "execution": {"max_workers": 1, "cache_read": False, "cache_write": False},
            }
        )
        stress_out = BenchmarkRunner(discover_plugins=False).run(stress_manifest, base_dir=tmp_path)
        assert stress_out.result_store_path is not None
        assert validate_output_contract(stress_out.result_store_path) == []

        stress_store = Path(stress_out.result_store_path)
        rec_df = pd.read_csv(stress_store / "raw" / "records.csv")
        est_df = pd.read_csv(stress_store / "raw" / "estimates.csv")
        truth_df = pd.read_csv(stress_store / "raw" / "truths.csv")
        truth_primary = truth_df[truth_df["target_estimand"] == "hurst_scaling_proxy"][
            ["record_id", "target_value"]
        ].drop_duplicates("record_id")
        merged = est_df.merge(rec_df[["record_id", "annotations_json"]], on="record_id").merge(
            truth_primary, on="record_id"
        )
        merged["condition"] = merged["annotations_json"].map(
            lambda s: json.loads(s).get("contamination_operator", "clean")
        )
        merged["abs_err"] = np.abs(merged["point"] - merged["target_value"])
        mae_table = (
            merged.groupby(["estimator_name", "condition"])["abs_err"].mean().unstack("condition")
        )

        # Panel (b): Observational vignette on 4 bundled CC0 OpenNeuro ds002691 segments
        csv_dir = REPO_ROOT / "configs" / "suites" / "data" / "openneuro_ds002691_pilot" / "csv"
        channels = ["E1", "E8", "E16", "E24"]
        series_entries = [
            {
                "record_id": f"ds002691_sub001_{ch}",
                "path": str(csv_dir / f"openneuro_ds002691_sub-001_task-internalattention_{ch}_seg-0001.csv"),
                "value_column": "value",
                "time_column": "time_seconds",
                "sampling_rate": 250.0,
                "missing_policy": "error",
            }
            for ch in channels
        ]
        obs_manifest = manifest_from_mapping(
            {
                "manifest_id": "joss_illustrative_obs_v1",
                "name": "joss_illustrative_obs",
                "mode": "observational",
                "source": {"type": "csv_series_index", "series": series_entries},
                "estimators": estimators,
                "metrics": [
                    "validity_rate",
                    "runtime",
                    "instability",
                    "preprocessing_sensitivity",
                    "cross_estimator_dispersion",
                    "pairwise_estimator_disagreement",
                ],
                "preprocessing": {"sensitivity_mode": "perturbations"},
                "leaderboards": [
                    {
                        "name": "illustrative_obs",
                        "mode": "observational",
                        "component_metrics": ["instability", "preprocessing_sensitivity", "validity_rate"],
                        "weights": {"instability": 0.4, "preprocessing_sensitivity": 0.4, "validity_rate": 0.2},
                        "ranking_rule": "weighted_rank",
                        "tie_break_rule": "best_primary_metric",
                    }
                ],
                "report": {"formats": ["csv"], "export_root": str(tmp_path / "obs_out")},
                "seeds": {"global_seed": 20261208},
                "execution": {"max_workers": 1, "cache_read": False, "cache_write": False},
            }
        )
        obs_out = BenchmarkRunner(discover_plugins=False).run(obs_manifest, base_dir=tmp_path)
        assert obs_out.result_store_path is not None
        assert validate_output_contract(obs_out.result_store_path) == []

        obs_store = Path(obs_out.result_store_path)
        obs_est = pd.read_csv(obs_store / "raw" / "estimates.csv")
        obs_metrics = pd.read_csv(obs_store / "tables" / "per_stratum_metrics.csv")
        psens_series = (
            obs_metrics[obs_metrics["metric_name"] == "preprocessing_sensitivity"]
            .groupby("estimator_name")["value"]
            .mean()
        )

    # Render Figure 2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.35), dpi=300, sharey=True)
    y_pos = np.arange(len(order))
    bar_h = 0.24

    clean_vals = [float(mae_table.loc[name, "clean"]) for name in order]
    poly_vals = [float(mae_table.loc[name, "polynomial_trend"]) for name in order]
    step_vals = [float(mae_table.loc[name, "step_change"]) for name in order]

    ax1.barh(y_pos - bar_h, clean_vals, height=bar_h, color=NAVY, label="Clean fGn")
    ax1.barh(y_pos, poly_vals, height=bar_h, color=AMBER, label="Quadratic trend (order 2)")
    ax1.barh(y_pos + bar_h, step_vals, height=bar_h, color=CRIMSON, label="Step change (shift = 1.5)")

    for i, (cv, pv, sv) in enumerate(zip(clean_vals, poly_vals, step_vals, strict=True)):
        ax1.text(cv + 0.006, i - bar_h, f"{cv:.3f}", va="center", fontsize=7.0, color=NAVY)
        ax1.text(pv + 0.006, i, f"{pv:.3f}", va="center", fontsize=7.0, color="#92400E")
        ax1.text(sv + 0.006, i + bar_h, f"{sv:.3f}", va="center", fontsize=7.0, color=CRIMSON)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([labels_pretty[n] for n in order], fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Mean Absolute Error (MAE on H)", fontsize=9.0, fontweight="bold")
    ax1.set_title(
        "(a) Ground-truth vs. stress-test mode (fGn, n = 1024)",
        fontsize=9.5,
        fontweight="bold",
        color=NAVY,
        pad=8,
    )
    ax1.set_xlim(0.0, max(max(poly_vals), max(step_vals)) * 1.18)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, fontsize=7.6, framealpha=0.92)

    # Panel (b): Observational mode raw segment points + mean +/- preprocessing sensitivity
    ax2.axvspan(0.0, 1.0, color="#EFF6FF", alpha=0.55, zorder=0, label="Nominal H in (0, 1)")
    ax2.axvline(0.5, color=SLATE, linestyle=":", linewidth=1.0, zorder=1)
    ax2.axvline(1.0, color=SLATE, linestyle="--", linewidth=0.9, zorder=1)

    for i, name in enumerate(order):
        pts = obs_est.loc[obs_est["estimator_name"] == name, "point"].to_numpy(dtype=float)
        mean_pt = float(np.mean(pts))
        psens = float(psens_series.get(name, 0.0))
        jitter = np.linspace(-0.14, 0.14, pts.size)
        ax2.scatter(
            pts,
            np.full_like(pts, i) + jitter,
            color=TEAL,
            alpha=0.75,
            s=28,
            zorder=3,
            label="EEG segments (n=2500)" if i == 0 else None,
        )
        ax2.errorbar(
            mean_pt,
            i,
            xerr=psens,
            fmt="D",
            color=NAVY,
            ecolor=AMBER,
            elinewidth=2.0,
            capsize=3.5,
            markersize=5.2,
            zorder=4,
            label="Mean ± PSens shift" if i == 0 else None,
        )
        ax2.text(
            max(float(np.max(pts)), mean_pt + psens) + 0.025,
            i,
            f"mean={mean_pt:.2f}, PSens={psens:.3f}",
            va="center",
            fontsize=7.0,
            color="#1E293B",
        )

    ax2.set_xlabel("Unclipped scaling proxy H (no truth available)", fontsize=9.0, fontweight="bold")
    ax2.set_title(
        "(b) Observational mode (OpenNeuro ds002691, sub-001)",
        fontsize=9.5,
        fontweight="bold",
        color=NAVY,
        pad=8,
    )
    ax2.set_xlim(0.18, 1.78)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, fontsize=7.6, framealpha=0.95)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "illustrative_benchmark.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "illustrative_benchmark.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "stress_mae": {
            name: {
                "clean": round(float(mae_table.loc[name, "clean"]), 4),
                "polynomial_trend": round(float(mae_table.loc[name, "polynomial_trend"]), 4),
                "step_change": round(float(mae_table.loc[name, "step_change"]), 4),
            }
            for name in order
        },
        "observational": {
            name: {
                "mean": round(float(obs_est.loc[obs_est["estimator_name"] == name, "point"].mean()), 4),
                "min": round(float(obs_est.loc[obs_est["estimator_name"] == name, "point"].min()), 4),
                "max": round(float(obs_est.loc[obs_est["estimator_name"] == name, "point"].max()), 4),
                "psens": round(float(psens_series.get(name, 0.0)), 4),
            }
            for name in order
        },
    }
    return summary


if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    generate_architecture_figure()
    summary = generate_illustrative_benchmark_figure()
    print(json.dumps(summary, indent=2))
