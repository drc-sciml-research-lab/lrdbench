"""Sequential compound contamination operator preserving original clean-parent linkage."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import numpy as np

from lrdbench.contaminations._common import contamination_severity_label
from lrdbench.contaminations.heavy_tail import HeavyTailNoiseContamination
from lrdbench.contaminations.level_shift import (
    ConstantOffsetContamination,
    LevelShiftContamination,
    StepChangeContamination,
)
from lrdbench.contaminations.outliers import OutliersContamination
from lrdbench.contaminations.polynomial import PolynomialTrendContamination
from lrdbench.enums import SourceType
from lrdbench.interfaces import BaseContamination
from lrdbench.schema import ProvenanceRecord, SeriesRecord, TransformationRecord
from lrdbench.seeding import derive_seed


def _default_primitive_operators() -> dict[str, BaseContamination]:
    return {
        "polynomial_trend": PolynomialTrendContamination(),
        "outliers": OutliersContamination(),
        "level_shift": LevelShiftContamination(),
        "constant_offset": ConstantOffsetContamination(),
        "step_change": StepChangeContamination(),
        "heavy_tail_noise": HeavyTailNoiseContamination(),
    }


class CompoundContamination(BaseContamination):
    """Apply an ordered sequence of primitive contamination operators to one clean parent.

    Each step transforms the output of the previous step using a deterministic
    per-step seed derived from ``seed`` while preserving the original clean
    ``record.record_id`` under ``annotations['clean_record_id']`` and logging
    all sequential :class:`TransformationRecord` entries in order.
    """

    VERSION = "0.1.0"

    def __init__(self, operators: Mapping[str, BaseContamination] | None = None) -> None:
        """Initialise the compound contamination dispatcher.

        Args:
            operators: Optional mapping of primitive contamination operators.
                Defaults to the six built-in primitive contaminations.
        """
        self._operators: dict[str, BaseContamination] = (
            dict(operators) if operators is not None else _default_primitive_operators()
        )

    @property
    def name(self) -> str:
        """Registry identifier for compound contamination."""
        return "compound"

    @property
    def family(self) -> str:
        """Broad contamination family (``'compound'``)."""
        return "compound"

    @property
    def version(self) -> str:
        """Implementation version string."""
        return self.VERSION

    def apply(
        self,
        record: SeriesRecord,
        *,
        params: Mapping[str, Any],
        seed: int | None,
        manifest_id: str | None,
        new_record_id: str,
    ) -> SeriesRecord:
        """Apply ordered primitive contaminations in ``params['steps']`` sequentially.

        Args:
            record: Clean (or upstream) input :class:`SeriesRecord`.
            params: Mapping with non-empty sequence ``steps`` of ``{'name', 'params'}``
                entries and optional display ``label``.
            seed: Deterministic RNG seed for deriving per-step seeds.
            manifest_id: Manifest identifier for provenance tracking.
            new_record_id: Identifier assigned to the final child :class:`SeriesRecord`.

        Returns:
            Contaminated :class:`SeriesRecord` retaining ``record.record_id`` as
            ``annotations['clean_record_id']`` and sequential history.

        Raises:
            ValueError: If ``steps`` is invalid, empty, nested, or names an unknown operator.
        """
        raw_steps = params.get("steps")
        if not isinstance(raw_steps, Sequence) or isinstance(raw_steps, (str, bytes)):
            raise ValueError("compound contamination requires a non-empty sequence 'steps'")
        if len(raw_steps) == 0:
            raise ValueError("compound contamination requires at least one step")

        clean_parent_id = record.record_id
        clean_gid = str(record.annotations.get("pair_group_id", clean_parent_id))
        cur = record
        step_transforms: list[TransformationRecord] = []
        step_names: list[str] = []
        step_severities: list[str] = []

        for idx, entry in enumerate(raw_steps):
            if not isinstance(entry, Mapping):
                raise ValueError("each compound step must be a mapping with 'name' and 'params'")
            step_name = str(entry.get("name", ""))
            if not step_name or step_name == self.name:
                raise ValueError(f"invalid compound step operator name: {step_name!r}")
            if step_name not in self._operators:
                raise ValueError(f"unknown compound step operator: {step_name!r}")
            step_params = dict(entry.get("params") or {})
            step_seed = (
                derive_seed(seed, "compound_step", idx, step_name) if seed is not None else None
            )
            prev_id = cur.record_id
            op = self._operators[step_name]
            nxt = op.apply(
                cur,
                params=step_params,
                seed=step_seed,
                manifest_id=manifest_id,
                new_record_id=f"{new_record_id}__s{idx}",
            )
            step_trans = nxt.contamination_history[-1]
            if step_trans.parent_id != prev_id:
                step_trans = replace(step_trans, parent_id=prev_id)
            step_transforms.append(step_trans)
            step_names.append(step_name)
            step_severities.append(
                f"{step_name}({contamination_severity_label(step_name, step_params)})"
            )
            cur = nxt

        label = str(params["label"]) if params.get("label") is not None else "+".join(step_names)
        severity = ";".join(step_severities)
        ann = {
            **dict(record.annotations),
            "stress_role": "contaminated",
            "pair_group_id": clean_gid,
            "clean_record_id": clean_parent_id,
            "contamination_operator": label,
            "contamination_family": self.family,
            "contamination_steps": tuple(step_names),
            "contamination_severity": severity,
        }
        prov = ProvenanceRecord(
            record_id=new_record_id,
            parent_id=clean_parent_id,
            manifest_id=manifest_id,
            created_at=datetime.now(UTC).isoformat(),
            source_version=self.version,
            software_version=None,
            git_commit=None,
            seed=seed,
        )
        return replace(
            record,
            record_id=new_record_id,
            values=np.asarray(cur.values, dtype=float),
            source_type=SourceType.CONTAMINATED,
            source_name="contaminated:compound",
            contamination_history=record.contamination_history + tuple(step_transforms),
            annotations=ann,
            provenance=prov,
        )
