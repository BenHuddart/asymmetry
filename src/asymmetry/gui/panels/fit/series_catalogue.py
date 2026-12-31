"""What the host offers in the Batch tab's series menus."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SeriesMenuEntry:
    """One recorded series, as the Batch tab's series menu lists it (D1).

    The tab neither holds the project model nor the browser, so the host
    resolves everything a menu line needs: which data group owns the series and
    in which colour that group reads, the ``model · range · status`` line, and
    the members the "Open a series for these runs" filter matches against.
    """

    batch_id: str
    #: Owning data group's name, or ``"Standalone"`` for a group-less series.
    group_name: str
    #: The owning group's kind colour (a ``styles.tokens`` value).
    group_colour: str
    #: ``"<model> · <range> · <status>"``, already rendered by the host.
    text: str
    members: tuple[int, ...]


@dataclass(frozen=True)
class SeriesCatalogue:
    """What the Batch tab's series menus can offer right now.

    Pulled from the host on every menu popup (see
    :meth:`GlobalFitTab.set_series_catalogue_provider`) rather than pushed on
    every project change: a menu is opened rarely and the answer is cheap.
    """

    series: tuple[SeriesMenuEntry, ...] = ()
    #: ``(group_id, name)`` for every data group a new series could be built on.
    groups: tuple[tuple[str, str], ...] = ()
