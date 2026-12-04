"""First-class analysis representations (Domain → Representation model).

Each dataset owns a small set of representations — F-B asymmetry, individual
groups, and the MaxEnt time-domain reconstruction (time domain), plus FFT and
MaxEnt spectra (frequency domain).  Representations carry
a recipe, one stored fit, and trend state; computed arrays are transient.
Fit series own ordered member collections that drive batch/global fits and
trending.
"""

from __future__ import annotations

from asymmetry.core.representation.base import (
    DOMAIN_OF,
    FIT_PROVENANCE,
    FitSlot,
    Representation,
    RepresentationType,
    SingleFitSet,
)
from asymmetry.core.representation.container import DatasetRepresentations
from asymmetry.core.representation.factory import (
    REPRESENTATION_REGISTRY,
    make_representation,
    representation_from_dict,
)
from asymmetry.core.representation.frequency import FrequencyFFT, FrequencyMaxEnt
from asymmetry.core.representation.global_fit_study import (
    GlobalFitStudy,
    compute_group_input_digest,
    study_from_legacy_cross_group_payload,
)
from asymmetry.core.representation.group import DataGroup, PhaseSpec
from asymmetry.core.representation.joint_fit import JointFit
from asymmetry.core.representation.naming import (
    ChipSeriesDescriptor,
    compact_member_range,
    compact_run_range,
    compact_series_chip_labels,
    composite_model_label,
    default_joint_fit_label,
    default_series_label,
    disambiguate_series_label,
    fit_range_label,
    format_run_range,
    joint_member_name,
    member_range,
    series_chip_metadata,
)
from asymmetry.core.representation.series import (
    MEMBER_KINDS,
    ORDER_KEYS,
    PARAM_ROLES,
    FitSeries,
    default_recipe,
    normalise_recipe,
)
from asymmetry.core.representation.time import (
    TimeFBAsymmetry,
    TimeGroups,
    TimeMaxEntReconstruction,
    build_maxent_reconstruction_datasets,
)
from asymmetry.core.representation.trend_state import TrendState

__all__ = [
    "DOMAIN_OF",
    "FIT_PROVENANCE",
    "MEMBER_KINDS",
    "ORDER_KEYS",
    "PARAM_ROLES",
    "REPRESENTATION_REGISTRY",
    "DataGroup",
    "DatasetRepresentations",
    "FitSeries",
    "FitSlot",
    "FrequencyFFT",
    "FrequencyMaxEnt",
    "GlobalFitStudy",
    "JointFit",
    "PhaseSpec",
    "SingleFitSet",
    "Representation",
    "RepresentationType",
    "TrendState",
    "TimeFBAsymmetry",
    "TimeGroups",
    "TimeMaxEntReconstruction",
    "build_maxent_reconstruction_datasets",
    "ChipSeriesDescriptor",
    "compact_member_range",
    "compact_run_range",
    "compact_series_chip_labels",
    "composite_model_label",
    "compute_group_input_digest",
    "default_joint_fit_label",
    "default_recipe",
    "default_series_label",
    "disambiguate_series_label",
    "fit_range_label",
    "format_run_range",
    "joint_member_name",
    "make_representation",
    "member_range",
    "normalise_recipe",
    "representation_from_dict",
    "series_chip_metadata",
    "study_from_legacy_cross_group_payload",
]
