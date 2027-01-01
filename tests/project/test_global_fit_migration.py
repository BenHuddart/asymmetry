"""Saved cross-group fits keep the Angle fold that earlier schemas named in the label."""

import pytest

from asymmetry.core.project.schema import migrate_to_current


@pytest.mark.parametrize(
    ("x_key", "saved", "label", "fold"),
    [
        ("angle", "Angle (°) (folded 360°)", "Angle (°)", 360.0),
        ("angle", "Angle (°)", "Angle (°)", None),
        ("field", "B (G)", "B (G)", None),
        ("custom:a", "Tilt (folded 180°)", "Tilt (folded 180°)", None),
    ],
)
def test_the_fold_moves_out_of_the_label(x_key, saved, label, fold):
    saved_study = {"study_id": "s", "x_key": x_key, "x_label": saved}
    state = {"schema_version": 52, "global_fit_studies": [saved_study]}
    (study,) = migrate_to_current(state)["global_fit_studies"]
    assert (study["x_label"], study.get("x_fold_deg")) == (label, fold)


def test_a_current_project_is_left_alone():
    study = {"study_id": "s", "x_label": "Angle (°)", "x_fold_deg": 180.0}
    state = {"schema_version": 53, "global_fit_studies": [study]}
    assert migrate_to_current(state)["global_fit_studies"] == [study]
