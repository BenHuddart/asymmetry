"""Describe scalar observation facts on the scan surface."""


def observation_status(scan):
    """Visible mathematical status, independent of numeric display errors."""
    observations = [o for o in scan.observations if o is not None]
    omitted = sum(o.reason != 0 for o in observations)
    bins = sum(o.report.omitted for o in observations)
    parts = []
    if omitted:
        parts.append(f"{omitted} without Gaussian uncertainty")
    if bins:
        parts.append(f"{bins} omitted observations")
    if scan.correlated_pairs:
        parts.append("Shared counting observations: independent-error fit unavailable")
    return parts, [o.report.summary() for o in observations if o.report.omitted] + [
        scan.source_assumption
    ]
