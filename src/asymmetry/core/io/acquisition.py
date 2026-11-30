"""Bind new acquisition facts to stable decoding at built-in loader boundaries."""

from collections import deque
from dataclasses import replace
from functools import wraps
from pathlib import Path
from stat import FILE_ATTRIBUTE_REPARSE_POINT, S_ISLNK

from asymmetry.core.data.acquisition import ContentIdentity, SourceBinding
from asymmetry.core.utils.content import ContentReadError, file_stamp

_MAX_SYMLINKS = 40


def _acquisition_stamp(path: Path):
    """Capture the endpoint and the link entries used by ordinary pathname lookup."""
    absolute = path.absolute()
    parent = Path(absolute.anchor)
    pending = deque(absolute.parts[1:])
    links = []
    while pending:
        part = pending.popleft()
        if part == "..":
            parent = parent.parent
            continue
        entry = parent / part
        status = entry.lstat()
        if S_ISLNK(status.st_mode):
            if len(links) == _MAX_SYMLINKS:
                raise ContentReadError("Acquisition symlink chain exceeds lookup limit")
            target = entry.readlink()
            destination = parent / target
            if not destination.is_absolute():
                raise ContentReadError("Acquisition symlink target has ambiguous drive context")
            links.append((entry, target, file_stamp(status), file_stamp(parent.stat())))
            parent = Path(destination.anchor)
            pending.extendleft(reversed(destination.parts[1:]))
        elif getattr(status, "st_file_attributes", 0) & FILE_ATTRIBUTE_REPARSE_POINT:
            raise ContentReadError("Acquisition reparse point has no symlink lookup proof")
        else:
            parent = entry
    endpoint = file_stamp(path.stat())
    if endpoint != file_stamp(parent.stat()):
        raise ContentReadError("Acquisition endpoint changed during pathname lookup")
    return parent, endpoint, tuple(links)


def capture_acquisition(decode):
    """Capture once per physical load, including direct supported loader calls.

    Two complete hashes bracket decoding. Matching digests and unchanged file
    and symlink lookup evidence establish an ordinary stable read. Concurrent
    writers must not defeat filesystem change reporting. A detected change or
    unavailable evidence leaves usable decoded counts explicitly unknown.
    """

    @wraps(decode)
    def load(
        self, filepath, *, checkpoint=lambda: None, progress=lambda done, total: None, replay=None
    ):
        path = Path(filepath)
        source_file = str(path)
        checkpoint()
        try:
            before = _acquisition_stamp(path)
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
                stable = identity == after and before == _acquisition_stamp(path)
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
