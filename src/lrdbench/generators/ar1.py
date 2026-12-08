"""Stationary Gaussian AR(1) short-memory null generator."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import numpy as np

from lrdbench.enums import SourceType
from lrdbench.generators._signal import simulate_ar1
from lrdbench.interfaces import BaseGenerator
from lrdbench.schema import ProvenanceRecord, SeriesRecord, TruthSpec


class AR1Generator(BaseGenerator):
    """Exact stationary Gaussian AR(1) generator declaring ``H = 0.5`` short-memory truth."""

    @property
    def family(self) -> str:
        """Generator family key (``'AR1'``)."""
        return "AR1"

    @property
    def version(self) -> str:
        """Implementation version string."""
        return "0.1.0"

    def generate(
        self,
        *,
        record_id: str,
        params: Mapping[str, Any],
        seed: int | None,
        manifest_id: str | None,
    ) -> SeriesRecord:
        """Generate an exact stationary AR(1) series with ``lrd_class = 0.0``.

        Args:
            record_id: Deterministic record identifier.
            params: Generator parameters (``n``, ``phi``, optional ``sigma`` marginal std).
            seed: Deterministic RNG seed.
            manifest_id: Manifest identifier for provenance tracking.

        Returns:
            Populated :class:`SeriesRecord`.
        """
        n = int(params["n"])
        phi = float(params["phi"])
        sigma = float(params.get("sigma", 1.0))
        rng = np.random.default_rng(seed)
        x = simulate_ar1(n, phi, rng, sigma=sigma)
        truth = TruthSpec(
            process_family=self.family,
            generating_params=dict(params),
            target_estimand="hurst_scaling_proxy",
            target_value=0.5,
            validity_domain={"phi": phi, "sigma": sigma},
            notes="Short-memory AR(1) null (summable ACF; asymptotic H = 0.5).",
        )
        tau_val: float | None = (-1.0 / math.log(phi)) if phi > 0.0 else None
        tau_note = (
            "tau = -1 / ln(phi) samples"
            if phi > 0.0
            else "oscillatory/white AR(1) (phi <= 0 has no monotonic exponential timescale)"
        )
        additional_truths = (
            TruthSpec(
                process_family=self.family,
                generating_params=dict(params),
                target_estimand="timescale_tau",
                target_value=tau_val,
                validity_domain={"phi": phi},
                notes=tau_note,
            ),
            TruthSpec(
                process_family=self.family,
                generating_params=dict(params),
                target_estimand="lrd_class",
                target_value=0.0,
                notes="short-memory null: not LRD",
            ),
        )
        prov = ProvenanceRecord(
            record_id=record_id,
            parent_id=None,
            manifest_id=manifest_id,
            created_at=datetime.now(UTC).isoformat(),
            source_version=self.version,
            software_version=None,
            git_commit=None,
            seed=seed,
        )
        ann: dict[str, Any] = {
            "process_family": self.family,
            "n": n,
            "phi": phi,
            "sigma": sigma,
            "simulation_method": "exact_stationary",
            "sigma_interpretation": "marginal_standard_deviation",
        }
        return SeriesRecord(
            record_id=record_id,
            values=x,
            time_axis=None,
            sampling_rate=None,
            source_type=SourceType.SYNTHETIC,
            source_name="AR1",
            truth=truth,
            additional_truths=additional_truths,
            annotations=ann,
            provenance=prov,
        )
