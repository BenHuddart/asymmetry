"""Bind new acquisition facts to stable decoding at built-in loader boundaries."""

from dataclasses import replace
from functools import wraps
from pathlib import Path

from asymmetry.core.data.acquisition import ContentIdentity, SourceBinding
from asymmetry.core.utils.content import ContentReadError, file_stamp


def capture_acquisition(decode):
    """Capture once per physical load, including direct supported loader calls.

    Two complete hashes bracket decoding. Matching digests and an unchanged
    inode/size/mtime/ctime across the interval establish an ordinary stable read;
    concurrent writers must not defeat filesystem change reporting. A detected
    change or hash I/O failure leaves usable decoded counts explicitly unknown.
    No raw snapshot is retained and no digest is attached to cached old counts.
    """

    @wraps(decode)
    def load(
        self, filepath, *, checkpoint=lambda: None, progress=lambda done, total: None, replay=None
    ):
        path = Path(filepath)
        source_file = str(path)
        checkpoint()
        try:
            before = file_stamp(path.stat())
        except OSError:
            before = None
        try:
            identity = ContentIdentity.read(path, checkpoint=checkpoint, progress=progress)
        except ContentReadError:
            identity = None
        result = decode(self, filepath, **({"replay": replay} if replay is not None else {}))
        checkpoint()
        if identity is not None:
            try:
                after = ContentIdentity.read(path, checkpoint=checkpoint, progress=progress)
            except ContentReadError:
                after = None
            try:
                stable = identity == after and before == file_stamp(path.stat())
            except OSError:
                stable = False
            if not stable:
                identity = None
        binding = SourceBinding(identity, identity)

        def bind_run(run):
            if run.source_file != source_file:
                return run
            grouping = run.grouping
            if "period_inputs" in grouping:
                grouping = dict(
                    grouping, period_inputs=tuple(bind_run(r) for r in grouping["period_inputs"])
                )
            return replace(run, source_binding=binding, grouping=grouping)

        def bind_recipe(recipe):
            if identity is not None and recipe is not None:
                return recipe.with_acquired_identity(source_file, identity)
            return recipe

        def bind_observation(observation):
            return replace(
                observation,
                source=bind_run(observation.source),
                cached_periods=tuple(
                    bind_observation(period) for period in observation.cached_periods
                ),
                cached_recipes=tuple(bind_recipe(recipe) for recipe in observation.cached_recipes),
            )

        def bind_dataset(dataset):
            if dataset.run is None:
                return dataset
            observation = dataset.histogram_observation
            if identity is not None and observation is not None:
                observation = bind_observation(observation)
            return replace(
                dataset,
                run=bind_run(dataset.run),
                effective_recipe=bind_recipe(dataset.effective_recipe),
                histogram_observation=observation,
            )

        datasets = result if isinstance(result, list) else [result]
        captured = [bind_dataset(ds) for ds in datasets]
        checkpoint()
        return captured if isinstance(result, list) else captured[0]

    return load


def restore_source_binding(dataset, saved):
    """Retain a saved expectation, including legacy unknown, alongside fresh counts."""
    expected = SourceBinding.from_dict(saved).expected

    def restore(run):
        grouping = run.grouping
        if "period_inputs" in grouping:
            grouping = dict(
                grouping, period_inputs=tuple(restore(r) for r in grouping["period_inputs"])
            )
        return replace(
            run,
            source_binding=SourceBinding(expected, run.source_binding.observed),
            grouping=grouping,
        )

    return replace(dataset, run=restore(dataset.run)) if dataset.run is not None else dataset
