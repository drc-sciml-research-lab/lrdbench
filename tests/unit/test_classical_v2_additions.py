"""Unit tests for classical_v2 generator, contamination, asymptotic SE, and fGn bootstrap additions."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.linalg import cholesky, solve_triangular, toeplitz
from scipy.special import polygamma

from lrdbench.contaminations import (
    CompoundContamination,
    ConstantOffsetContamination,
    OutliersContamination,
    PolynomialTrendContamination,
)
from lrdbench.defaults import (
    build_default_contamination_registry,
    build_default_generator_registry,
)
from lrdbench.estimators.spectral import ModifiedLocalWhittleEstimator
from lrdbench.estimators.temporal import DFAEstimator
from lrdbench.estimators.wavelet import WaveletAbryVeitchEstimator
from lrdbench.fgn_bootstrap import (
    fit_unknown_mean_fgn,
    profiled_fgn_unknown_mean_nll,
    sample_fitted_fgn,
)
from lrdbench.generators import AR1Generator, ARFIMA1d0Generator, ARFIMAGenerator, FGNGenerator
from lrdbench.generators._signal import (
    arfima_1_d_0_autocovariance,
    arfima_autocovariance,
    fgn_autocovariance,
    simulate_ar1,
    simulate_arfima_one_d_zero,
)
from lrdbench.schema import EstimatorSpec
from lrdbench.seeding import derive_seed
from lrdbench.validation import truth_for


def test_ar1_generator_registry_truths_and_covariance() -> None:
    reg = build_default_generator_registry()
    assert "AR1" in reg.list()
    gen = reg.get("AR1")
    assert isinstance(gen, AR1Generator)

    rec_pos_a = gen.generate(
        record_id="ar1_pos", params={"n": 256, "phi": 0.8, "sigma": 1.5}, seed=42, manifest_id="m"
    )
    rec_pos_b = gen.generate(
        record_id="ar1_pos", params={"n": 256, "phi": 0.8, "sigma": 1.5}, seed=42, manifest_id="m"
    )
    assert np.array_equal(rec_pos_a.values, rec_pos_b.values)
    assert rec_pos_a.truth is not None and rec_pos_a.truth.target_value == pytest.approx(0.5)
    assert truth_for(rec_pos_a, "lrd_class") is not None
    assert truth_for(rec_pos_a, "lrd_class").target_value == pytest.approx(0.0)  # type: ignore[union-attr]
    tau_pos = truth_for(rec_pos_a, "timescale_tau")
    assert tau_pos is not None and tau_pos.target_value == pytest.approx(-1.0 / math.log(0.8))

    rec_neg = gen.generate(
        record_id="ar1_neg", params={"n": 256, "phi": -0.5, "sigma": 1.0}, seed=42, manifest_id="m"
    )
    tau_neg = truth_for(rec_neg, "timescale_tau")
    assert tau_neg is not None and tau_neg.target_value is None

    rng = np.random.default_rng(12345)
    for phi, sigma in ((-0.5, 1.2), (0.8, 1.5)):
        draws = np.array([simulate_ar1(32, phi, rng, sigma=sigma) for _ in range(4000)])
        emp_cov = (draws.T @ draws) / draws.shape[0]
        expected_lag0 = sigma * sigma
        assert emp_cov[0, 0] == pytest.approx(expected_lag0, rel=0.05)
        assert emp_cov[0, 1] == pytest.approx(expected_lag0 * phi, rel=0.07)
        assert emp_cov[0, 2] == pytest.approx(expected_lag0 * (phi * phi), rel=0.09)


def _arfima1d0_fourier_cov(d: float, phi: float, k: int) -> float:
    alpha = 1.0 - 2.0 * max(d, 0.0) if d > 0.0 else 1.0
    inv_a = 1.0 / alpha

    def integrand(u: float) -> float:
        w = u**inv_a
        if w == 0.0:
            return 0.0
        dw = inv_a * (u ** (inv_a - 1.0))
        s0 = (2.0 * math.sin(0.5 * w)) ** (-2.0 * d)
        sar = 1.0 / (1.0 + phi * phi - 2.0 * phi * math.cos(w))
        return s0 * sar * math.cos(k * w) * dw

    val, _ = quad(integrand, 0.0, math.pi**alpha, epsabs=1e-13, epsrel=1e-13, limit=500)
    return float(val / math.pi)


def test_arfima1d0_exact_autocovariance_and_generator() -> None:
    reg = build_default_generator_registry()
    assert "ARFIMA1d0" in reg.list()

    for d in (-0.30, -0.20, 0.0, 0.20, 0.30):
        g0 = arfima_autocovariance(d, 64)
        np.testing.assert_allclose(arfima_1_d_0_autocovariance(d, 0.0, 64), g0, atol=1e-14)
        for phi in (-0.50, 0.50, 0.80):
            g = arfima_1_d_0_autocovariance(d, phi, 64)
            # Difference identity: (1 - phi B)(1 - phi F) g(k) = g0(k) for k >= 1.
            lhs = (1.0 + phi * phi) * g[1:-1] - phi * (g[:-2] + g[2:])
            np.testing.assert_allclose(lhs, g0[1:-1], atol=1e-12 * g[0], rtol=1e-12)
            for k in (0, 1, 2, 5, 17):
                ref = _arfima1d0_fourier_cov(d, phi, k)
                assert abs(g[k] - ref) <= 1e-11 * max(1.0, g[0])

    # d = 0 reduces to stationary AR(1) with marginal variance 1 / (1 - phi^2).
    phi_ar = 0.7
    expected_ar = (phi_ar ** np.arange(32, dtype=float)) / (1.0 - phi_ar * phi_ar)
    np.testing.assert_allclose(arfima_1_d_0_autocovariance(0.0, phi_ar, 32), expected_ar, atol=1e-13)

    # Empirical covariance verification and ARFIMAGenerator backward compatibility.
    rng = np.random.default_rng(777)
    draws = np.array([simulate_arfima_one_d_zero(24, 0.20, 0.50, rng, sigma=1.0) for _ in range(4000)])
    emp_cov = (draws.T @ draws) / draws.shape[0]
    theo_cov = arfima_1_d_0_autocovariance(0.20, 0.50, 24)
    np.testing.assert_allclose(emp_cov[0, :6], theo_cov[:6], rtol=0.08, atol=0.08)

    rec = ARFIMA1d0Generator().generate(
        record_id="a1d0", params={"n": 128, "d": 0.2, "phi": -0.5}, seed=19, manifest_id="m"
    )
    assert rec.truth is not None and rec.truth.target_value == pytest.approx(0.2)
    h_truth = truth_for(rec, "hurst_scaling_proxy")
    assert h_truth is not None and h_truth.target_value == pytest.approx(0.7)
    c_truth = truth_for(rec, "lrd_class")
    assert c_truth is not None and c_truth.target_value == pytest.approx(1.0)

    with pytest.raises(ValueError, match="ARFIMA\\(0,d,0\\)"):
        ARFIMAGenerator().generate(
            record_id="legacy", params={"n": 64, "d": 0.2, "p": 1, "q": 0}, seed=1, manifest_id="m"
        )


def test_polynomial_basis_orthogonality_and_h3_annihilation_ladder() -> None:
    clean = FGNGenerator().generate(
        record_id="clean_fgn", params={"n": 1024, "H": 0.70}, seed=2026, manifest_id="m"
    )
    op = PolynomialTrendContamination()

    # Legacy default cumulative basis must match explicit basis='cumulative' bit-for-bit.
    legacy = op.apply(clean, params={"order": 2, "strength": 1.0}, seed=1, manifest_id="m", new_record_id="l1")
    explicit = op.apply(
        clean,
        params={"order": 2, "strength": 1.0, "basis": "cumulative"},
        seed=1,
        manifest_id="m",
        new_record_id="l2",
    )
    assert np.array_equal(legacy.values, explicit.values)

    with pytest.raises(ValueError, match="unknown polynomial_trend basis"):
        op.apply(
            clean,
            params={"order": 1, "strength": 1.0, "basis": "chebyshev"},
            seed=1,
            manifest_id="m",
            new_record_id="bad",
        )

    # Discrete orthogonality of centered P1 and P2 trends.
    p1 = op.apply(
        clean, params={"order": 1, "strength": 1.0, "basis": "legendre"}, seed=1, manifest_id="m", new_record_id="p1"
    ).values - clean.values
    p2 = op.apply(
        clean, params={"order": 2, "strength": 1.0, "basis": "legendre"}, seed=1, manifest_id="m", new_record_id="p2"
    ).values - clean.values
    ones = np.ones_like(p1)
    assert abs(float(np.dot(ones, p1))) < 1e-12
    assert abs(float(np.dot(ones, p2))) < 1e-12
    assert abs(float(np.dot(p1, p2))) < 1e-12

    p0_rec = ConstantOffsetContamination().apply(
        clean, params={"shift": 2.0}, seed=2, manifest_id="m", new_record_id="p0_rec"
    )
    p1_rec = op.apply(
        clean, params={"order": 1, "strength": 1.0, "basis": "legendre"}, seed=3, manifest_id="m", new_record_id="p1_rec"
    )
    p2_rec = op.apply(
        clean, params={"order": 2, "strength": 1.0, "basis": "legendre"}, seed=4, manifest_id="m", new_record_id="p2_rec"
    )

    def est_dfa(rec, order: int) -> float:
        spec = EstimatorSpec(
            name=f"DFA::o{order}",
            family="temporal",
            target_estimand="hurst_scaling_proxy",
            assumptions=(),
            supports_ci=False,
            supports_diagnostics=False,
            parameter_schema={"detrend_order": order, "min_scale": 16, "n_bootstrap": 0},
        )
        res = DFAEstimator(spec).fit(rec)
        assert res.valid and res.point is not None
        return res.point

    def est_wav(rec, wavelet: str) -> float:
        spec = EstimatorSpec(
            name=f"WaveletAV::{wavelet}",
            family="wavelet",
            target_estimand="hurst_scaling_proxy",
            assumptions=(),
            supports_ci=False,
            supports_diagnostics=False,
            parameter_schema={"wavelet": wavelet, "j_drop_high": 2, "j_drop_low": 0, "n_bootstrap": 0},
        )
        res = WaveletAbryVeitchEstimator(spec).fit(rec)
        assert res.valid and res.point is not None
        return res.point

    # P0 constant offset annihilated by all DFA(>=1) and WaveletAV(haar/db2/db4).
    for o in (1, 2, 3):
        assert abs(est_dfa(p0_rec, o) - est_dfa(clean, o)) < 1e-11
    for w in ("haar", "db2", "db4"):
        assert abs(est_wav(p0_rec, w) - est_wav(clean, w)) < 1e-11

    # P1 linear annihilated by DFA(2,3) and WaveletAV(db2,db4); fails DFA(1), haar.
    assert abs(est_dfa(p1_rec, 2) - est_dfa(clean, 2)) < 1e-11
    assert abs(est_dfa(p1_rec, 3) - est_dfa(clean, 3)) < 1e-11
    assert abs(est_dfa(p1_rec, 1) - est_dfa(clean, 1)) > 1e-2
    assert abs(est_wav(p1_rec, "db2") - est_wav(clean, "db2")) < 1e-11
    assert abs(est_wav(p1_rec, "db4") - est_wav(clean, "db4")) < 1e-11
    assert abs(est_wav(p1_rec, "haar") - est_wav(clean, "haar")) > 1e-2

    # P2 quadratic annihilated only by DFA(3) and WaveletAV(db4); fails DFA(1,2) and haar/db2.
    assert abs(est_dfa(p2_rec, 3) - est_dfa(clean, 3)) < 1e-11
    assert abs(est_dfa(p2_rec, 1) - est_dfa(clean, 1)) > 1e-2
    assert abs(est_dfa(p2_rec, 2) - est_dfa(clean, 2)) > 1e-2
    assert abs(est_wav(p2_rec, "db4") - est_wav(clean, "db4")) < 1e-11
    assert abs(est_wav(p2_rec, "haar") - est_wav(clean, "haar")) > 1e-2
    assert abs(est_wav(p2_rec, "db2") - est_wav(clean, "db2")) > 1e-2


def test_compound_contamination_sequence_provenance_and_validation() -> None:
    reg = build_default_contamination_registry()
    assert "compound" in reg.list()
    comp = reg.get("compound")
    assert isinstance(comp, CompoundContamination)

    clean = FGNGenerator().generate(
        record_id="clean_parent", params={"n": 256, "H": 0.65}, seed=11, manifest_id="m"
    )
    steps = [
        {"name": "polynomial_trend", "params": {"order": 1, "strength": 0.5, "basis": "legendre"}},
        {"name": "outliers", "params": {"rate": 0.02, "amplitude": 8.0}},
    ]
    child_a = comp.apply(
        clean,
        params={"steps": steps, "label": "P1_plus_outliers"},
        seed=901,
        manifest_id="m",
        new_record_id="comp_child",
    )
    child_b = comp.apply(
        clean,
        params={"steps": steps, "label": "P1_plus_outliers"},
        seed=901,
        manifest_id="m",
        new_record_id="comp_child",
    )
    assert np.array_equal(child_a.values, child_b.values)
    assert child_a.annotations["clean_record_id"] == "clean_parent"
    assert child_a.annotations["pair_group_id"] == "clean_parent"
    assert len(child_a.contamination_history) == 2
    assert [t.name for t in child_a.contamination_history] == ["polynomial_trend", "outliers"]

    # Manual step-by-step equivalence with derived seeds.
    s0 = PolynomialTrendContamination().apply(
        clean,
        params=steps[0]["params"],
        seed=derive_seed(901, "compound_step", 0, "polynomial_trend"),
        manifest_id="m",
        new_record_id="tmp0",
    )
    s1 = OutliersContamination().apply(
        s0,
        params=steps[1]["params"],
        seed=derive_seed(901, "compound_step", 1, "outliers"),
        manifest_id="m",
        new_record_id="tmp1",
    )
    assert np.array_equal(child_a.values, s1.values)

    with pytest.raises(ValueError, match="at least one step"):
        comp.apply(clean, params={"steps": []}, seed=1, manifest_id="m", new_record_id="e")
    with pytest.raises(ValueError, match="invalid compound step"):
        comp.apply(
            clean,
            params={"steps": [{"name": "compound", "params": {}}]},
            seed=1,
            manifest_id="m",
            new_record_id="n",
        )


def test_mlw_and_wavelet_av_asymptotic_ses() -> None:
    rec = FGNGenerator().generate(
        record_id="se_test", params={"n": 1024, "H": 0.70}, seed=55, manifest_id="m"
    )
    m_val = 32
    spec_h = EstimatorSpec(
        name="LW::h",
        family="spectral",
        target_estimand="hurst_scaling_proxy",
        assumptions=(),
        supports_ci=True,
        supports_diagnostics=True,
        parameter_schema={"m": m_val, "ci_method": "asymptotic"},
    )
    spec_b = EstimatorSpec(
        name="LW::beta",
        family="spectral",
        target_estimand="spectral_exponent_beta",
        assumptions=(),
        supports_ci=True,
        supports_diagnostics=True,
        parameter_schema={"m": m_val, "ci_method": "asymptotic"},
    )
    res_h = ModifiedLocalWhittleEstimator(spec_h).fit(rec)
    res_b = ModifiedLocalWhittleEstimator(spec_b).fit(rec)
    expected_se = 1.0 / (2.0 * math.sqrt(m_val))
    assert res_h.valid and res_h.stderr == pytest.approx(expected_se)
    assert res_b.valid and res_b.stderr == pytest.approx(2.0 * expected_se)
    assert res_h.ci_low is not None and res_h.ci_high is not None and res_h.point is not None
    assert (res_h.ci_high - res_h.ci_low) == pytest.approx(2.0 * 1.959963984540054 * expected_se, rel=1e-6)
    assert res_h.point_runtime_seconds is not None and "point_runtime_seconds" not in res_h.diagnostics

    # WaveletAbryVeitch exact asymptotic WLS SE vs default bootstrap mode + MC empirical SD check.
    spec_av_asym = EstimatorSpec(
        name="Wav::asym",
        family="wavelet",
        target_estimand="hurst_scaling_proxy",
        assumptions=(),
        supports_ci=True,
        supports_diagnostics=True,
        parameter_schema={"wavelet": "db4", "j_drop_high": 2, "j_drop_low": 0, "ci_method": "asymptotic"},
    )
    spec_av_pt = EstimatorSpec(
        name="Wav::pt",
        family="wavelet",
        target_estimand="hurst_scaling_proxy",
        assumptions=(),
        supports_ci=False,
        supports_diagnostics=True,
        parameter_schema={"wavelet": "db4", "j_drop_high": 2, "j_drop_low": 0, "n_bootstrap": 0},
    )
    res_asym = WaveletAbryVeitchEstimator(spec_av_asym).fit(rec)
    res_pt = WaveletAbryVeitchEstimator(spec_av_pt).fit(rec)
    assert res_asym.valid and res_pt.valid and res_asym.point == pytest.approx(res_pt.point, abs=1e-15)
    assert res_asym.point_runtime_seconds is not None and "point_runtime_seconds" not in res_asym.diagnostics

    # Unnormalized trigamma WLS variance formula check across white-noise n=1024 replicates.
    pts: list[float] = []
    ses: list[float] = []
    for rep in range(300):
        r_wn = FGNGenerator().generate(
            record_id=f"wn_{rep}", params={"n": 1024, "H": 0.50}, seed=1000 + rep, manifest_id="m"
        )
        fit_r = WaveletAbryVeitchEstimator(spec_av_asym).fit(r_wn)
        assert fit_r.valid and fit_r.point is not None and fit_r.stderr is not None
        pts.append(fit_r.point)
        ses.append(fit_r.stderr)
    emp_sd = float(np.std(pts, ddof=1))
    assert emp_sd == pytest.approx(float(np.mean(ses)), rel=0.15)
    assert polygamma(1, 10.0) > 0.0


def test_fgn_bootstrap_durbin_levinson_affine_invariance_and_sampling() -> None:
    rng = np.random.default_rng(314)
    x_base = rng.standard_normal(128) + 2.5
    for h in (0.01, 0.20, 0.50, 0.85, 0.99):
        obj_dl, var_dl, mu_dl = profiled_fgn_unknown_mean_nll(x_base, h)
        factor = cholesky(toeplitz(fgn_autocovariance(h, x_base.size)), lower=True, check_finite=False)
        whitened = solve_triangular(
            factor, np.column_stack([x_base, np.ones(x_base.size)]), lower=True, check_finite=False
        )
        y, intercept = whitened.T
        mu_ch = float(np.dot(intercept, y) / np.dot(intercept, intercept))
        res_ch = y - mu_ch * intercept
        var_ch = float(np.dot(res_ch, res_ch) / x_base.size)
        obj_ch = float(x_base.size * math.log(var_ch) + 2.0 * np.log(np.diag(factor)).sum())
        assert obj_dl == pytest.approx(obj_ch, rel=1e-11, abs=1e-9)
        assert var_dl == pytest.approx(var_ch, rel=1e-11, abs=1e-11)
        assert mu_dl == pytest.approx(mu_ch, rel=1e-11, abs=1e-11)

    rec = FGNGenerator().generate(
        record_id="fgn_mle", params={"n": 256, "H": 0.75, "sigma": 1.3}, seed=99, manifest_id="m"
    )
    fit_a = fit_unknown_mean_fgn(rec.values)
    fit_b = fit_unknown_mean_fgn(3.7 * rec.values - 11.2)
    assert fit_b["H"] == pytest.approx(fit_a["H"], abs=1e-5)
    assert fit_b["sigma"] == pytest.approx(3.7 * fit_a["sigma"], rel=1e-4)
    assert fit_b["mean"] == pytest.approx(3.7 * fit_a["mean"] - 11.2, abs=1e-4)

    draws = sample_fitted_fgn({"H": 0.75, "sigma": 1.4, "mean": 3.0}, n=128, draws=1200, rng=np.random.default_rng(7))
    assert draws.shape == (1200, 128)
    assert float(np.mean(draws)) == pytest.approx(3.0, abs=0.15)
    centered = draws - 3.0
    assert float(np.std(centered)) == pytest.approx(1.4, rel=0.08)
    theo_acf1 = float(fgn_autocovariance(0.75, 2)[1])
    emp_acf1 = float(np.mean(centered[:, :-1] * centered[:, 1:]) / (1.4 * 1.4))
    assert emp_acf1 == pytest.approx(theo_acf1, abs=0.05)
