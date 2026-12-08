"""Exact stationary mixed ARFIMA(1, d, 0) synthetic generator."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import numpy as np

from lrdbench.enums import SourceType
from lrdbench.generators._signal import simulate_arfima_one_d_zero
from lrdbench.interfaces import BaseGenerator
from lrdbench.schema import ProvenanceRecord, SeriesRecord, TruthSpec


class ARFIMA1d0Generator(BaseGenerator):
    """Benchmark generator for exact stationary mixed ARFIMA(1, d, 0) processes."""

    @property
    def family(self) -> str:
        """Generator family key (``'ARFIMA1d0'``)."""
        return "ARFIMA1d0"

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
        """Generate an exact stationary ARFIMA(1, d, 0) series record.

        Args:
            record_id: Deterministic record identifier.
            params: Generator parameters (``n``, ``d``, ``phi``, optional ``sigma``, ``method``).
            seed: Deterministic RNG seed.
            manifest_id: Manifest identifier for provenance tracking.

        Returns:
            Populated :class:`SeriesRecord` exposing ``d``, ``H = d + 0.5``, and ``lrd_class``.
        """
        n = int(params["n"])
        d = float(params["d"])
        phi = float(params["phi"])
        sigma = float(params.get("sigma", 1.0))
        method = str(params.get("method", "davies_harte"))
        rng = np.random.default_rng(seed)
        x = simulate_arfima_one_d_zero(n, d, phi, rng, sigma=sigma, method=method)
        truth = TruthSpec(
            process_family="ARFIMA(1,d,0)",
            generating_params=dict(params),
            target_estimand="long_memory_parameter",
            target_value=d,
            validity_domain={"phi": phi, "sigma": sigma, "method": method},
            notes=f"Exact stationary Gaussian ARFIMA(1,d,0) covariance via {method}.",
        )
        additional_truths = (
            TruthSpec(
                process_family="ARFIMA(1,d,0)",
                generating_params=dict(params),
                target_estimand="hurst_scaling_proxy",
                target_value=d + 0.5,
                validity_domain={"phi": phi},
                notes="Asymptotic Hurst proxy H = d + 0.5 masked/amplified at short lags by AR(1) phi.",
            ),
            TruthSpec(
                process_family="ARFIMA(1,d,0)",
                generating_params=dict(params),
                target_estimand="lrd_class",
                target_value=1.0 if d > 0.0 else 0.0,
                notes="LRD iff d > 0 (d = 0 reduces to stationary AR(1) short-memory null)",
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
            "d": d,
            "phi": phi,
            "sigma": sigma,
            "simulation_method": method,
            "sigma_interpretation": "innovation_standard_deviation",
            "covariance_diagonal_jitter": 0.0,
        }
        return SeriesRecord(
            record_id=record_id,
            values=x,
            time_axis=None,
            sampling_rate=None,
            source_type=SourceType.SYNTHETIC,
            source_name="ARFIMA(1,d,0)",
            truth=truth,
            additional_truths=additional_truths,
            annotations=ann,
            provenance=prov,
        )
