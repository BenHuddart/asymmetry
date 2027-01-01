"""Record the Angle fold of each saved cross-group fit apart from its axis label."""

from asymmetry.core.utils.angles import split_fold_note


def migrate_study_folds(data: dict) -> None:
    """Move the fold that schema 52 named only in ``x_label`` into ``x_fold_deg``."""
    for study in data.get("global_fit_studies") or ():
        # Only Angle folds; a custom column may hold the same words in its own name.
        if study.get("x_key") == "angle":
            study["x_label"], study["x_fold_deg"] = split_fold_note(str(study.get("x_label", "")))
