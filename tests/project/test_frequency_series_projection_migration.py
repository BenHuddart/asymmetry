"""Legacy vector-source spectra use the unprojected frequency display slot."""

from asymmetry.core.project.schema import CURRENT_SCHEMA_VERSION, migrate_to_current


def test_frequency_series_slot_migration_preserves_attribution_and_time_projections():
    fit = {"input_attribution": {"identity": "sampled spectrum"}}
    legacy = {
        "schema_version": 46,
        "batches": [
            {
                "batch_id": "frequency",
                "rep_type": "freq_fft",
                "projection": "P_x",
                "results_by_run": {
                    "123": dict(fit),
                    "124": dict(fit, spectrum_source_projection="P_y"),
                },
            },
            {
                "batch_id": "time",
                "rep_type": "time_fb_asymmetry",
                "projection": "P_x",
                "results_by_run": {"123": dict(fit)},
            },
        ],
        "plot_state": {
            "frequency_plot_state": {
                "fit_curves_by_key": {
                    "123|P_x|frequency": {"t": [1.0], "y": [2.0]},
                    "123||single": {"t": [1.0], "y": [3.0]},
                }
            }
        },
    }

    migrated = migrate_to_current(legacy)
    assert migrated["schema_version"] == CURRENT_SCHEMA_VERSION
    frequency, time = migrated["batches"]
    assert frequency["projection"] is None
    assert frequency["extra"]["legacy_frequency_plot_projection"] == "P_x"
    assert frequency["results_by_run"]["123"] == fit
    assert frequency["results_by_run"]["124"] == fit | {"spectrum_source_projection": "P_y"}
    assert time == legacy["batches"][1]
    assert migrated["plot_state"]["frequency_plot_state"]["fit_curves_by_key"] == {
        "123||frequency": {"t": [1.0], "y": [2.0]},
        "123||single": {"t": [1.0], "y": [3.0]},
    }
    assert migrate_to_current(migrated) == migrated
