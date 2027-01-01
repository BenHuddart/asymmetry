"""Write a :class:`~asymmetry.figure_export.figure.Figure` as a matplotlib script.

Every value reaches the script as a Python literal, so text from a run title or a file name
can neither run as code nor change the script around it.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import MISSING, dataclass, fields
from itertools import chain, count

from asymmetry.figure_export.figure import Artist, Axes, Figure, Guide, MathText, Note, Span

_STYLE = """\
# Appearance: change these settings to restyle the figure.
plt.rcdefaults()
plt.rcParams.update(
    {
        "font.family": ["STIXGeneral", "DejaVu Serif"],  # the second supplies missing symbols
        "mathtext.fontset": "stix",
        "font.size": 12,
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.minor.ndivs": 2,
        "ytick.minor.ndivs": 2,
        "xtick.major.size": 6,
        "ytick.major.size": 6,
        "xtick.minor.size": 3,
        "ytick.minor.size": 3,
        "errorbar.capsize": 2,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "pdf.fonttype": 42,  # embed TrueType fonts, so text stays editable
        "savefig.dpi": 300,
    }
)
"""

_LOAD = '''\
@lru_cache
def load(file, needs=None):
    """Return the columns of a data file by name, without rows lacking the one it needs."""
    text = (Path(__file__).resolve().parent / file).read_text(encoding="utf-8")
    names, *lines = f"\\n{text}".rpartition("\\n! columns:")[2].split("\\n")
    names = names.split()
    rows = [line.split() for line in lines if line.strip() and not line.startswith("!")]
    table = np.array(rows, dtype=float).reshape(-1, len(names))
    if needs:
        table = table[np.isfinite(table[:, names.index(needs)])]
    return dict(zip(names, table.T))
'''

_HELPERS = {
    "points": '''\
def points(
    ax, file, x, y, yerr=None, xerr=None, color="black", marker="o", filled=True, size=4.0,
    offset=0.0, gray=None, segment=None, needs=None, label=None,
):
    """Draw points, in grey where a column is set, joining segments by dashed lines."""
    data = load(file, needs)
    grayed = data[gray] > 0 if gray else np.zeros(len(data[x]), dtype=bool)
    for shown, tint in ((~grayed, color), (grayed, "gray")):
        if not shown.any() and label is None:
            continue
        if segment:
            joined = data[segment]
            for number in np.unique(joined[shown & (joined >= 0)]):
                part = shown & (joined == number)
                ax.plot(
                    data[x][part], data[y][part] + offset, "--", color=tint, linewidth=0.65,
                    zorder=1.6,
                )
        ax.errorbar(
            data[x][shown], data[y][shown] + offset,
            yerr=data[yerr][shown] if yerr else None,
            xerr=data[xerr][shown] if xerr else None,
            linestyle="none", marker=marker, markersize=size, color=tint,
            markerfacecolor=tint if filled else "white", linewidth=0.8, label=label, zorder=3,
        )
        label = None
''',
    "curve": '''\
def curve(ax, file, x, y, color="red", line="-", width=1.6, offset=0.0, label=None, needs=None):
    """Draw a sampled line."""
    data = load(file, needs)
    ax.plot(
        data[x], data[y] + offset, linestyle=line, color=color, linewidth=width, label=label,
        zorder=4,
    )
''',
    "band": '''\
def band(ax, file, x, y, error, color="black", alpha=0.25, offset=0.0, needs=None):
    """Shade y plus or minus its error."""
    data = load(file, needs)
    middle, error = data[y] + offset, data[error]
    ax.fill_between(
        data[x], middle - error, middle + error, color=color, alpha=alpha, linewidth=0, zorder=1
    )
''',
    "stack": '''\
def stack(ax, file, x, components, colors, labels=None):
    """Stack component curves on zero, drawing negative values as zero."""
    data = load(file)
    lower = np.zeros(len(data[x]))
    for component, color, label in zip(components, colors, labels or [None] * len(components)):
        upper = lower + np.maximum(data[component], 0)
        ax.fill_between(
            data[x], lower, upper, color=color, alpha=0.3, linewidth=0, label=label, zorder=1
        )
        ax.plot(data[x], upper, "--", color=color, linewidth=0.8, zorder=2)
        lower = upper
''',
    "right = right_axis": '''\
def right_axis(ax):
    """Add a second y axis, with its ticks on the right only."""
    ax.tick_params(axis="y", which="both", right=False)
    right = ax.twinx()
    right.tick_params(axis="y", which="both", left=False)
    return right
''',
    "legend": '''\
def legend(ax, right):
    """Name the artists of both y axes in one legend, above the points of both."""
    handles, labels = ax.get_legend_handles_labels()
    more_handles, more_labels = right.get_legend_handles_labels()
    right.legend(
        handles + more_handles, labels + more_labels, loc="lower center", bbox_to_anchor=(0.5, 1),
        ncols=4,
    )
''',
}

_EPS = """\
# EPS has no transparency: draw each translucent fill as its colour over white, and put those of
# a second y axis behind the points of the first.
plt.rcParams["ps.fonttype"] = 42  # embed TrueType fonts


def is_translucent(artist):
    alpha = np.reshape(artist.get_facecolor(), (-1, 4))[:, 3]
    return np.any((alpha > 0) & (alpha < 1))


first_axes = {}
for ax in fig.axes:
    first = first_axes.setdefault(ax.get_subplotspec(), ax)
    for fill in filter(is_translucent, [*ax.patches, *ax.collections]):
        if ax is not first:
            fill.remove()
            first.add_artist(fill)
for artist in fig.findobj(lambda artist: hasattr(artist, "get_facecolor")):
    if is_translucent(artist):
        color, alpha = np.split(np.reshape(artist.get_facecolor(), (-1, 4)), [3], axis=1)
        artist.set(alpha=None, facecolor=1 - alpha * (1 - color))
"""

_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")


def _text(value: str) -> str:
    """Return *value* so that matplotlib draws its characters, on one line.

    An escaped ``$`` is literal in every matplotlib text, and an odd number of them leaves no
    maths. Fallback fonts do not reach text that holds maths, and its own font lacks a
    superscript minus, so its exponents become maths too.
    """
    line = "".join(character if character.isprintable() else " " for character in value)
    if not isinstance(value, MathText):
        return line.replace("$", r"\$")
    parts = re.split(r"(?<!\\)\$", line)
    if len(parts) > 1 and len(parts) % 2:
        parts[::2] = [
            re.sub("[⁰¹²³⁴-⁹⁺⁻]+", lambda m: f"$^{{{m[0].translate(_SUPERSCRIPTS)}}}$", plain)
            for plain in parts[::2]
        ]
    return "$".join(parts)


def _legend_text(value: str) -> str:
    """Return :func:`_text` for a label. A legend leaves out those that begin with ``_``."""
    line = _text(value)
    return f" {line}" if line.startswith("_") else line


def _literal(value: object) -> str:
    """Return the Python literal for a string, flag, number, ``None`` or tuple of these."""
    if value is None or isinstance(value, bool):
        return repr(value)
    if isinstance(value, str):
        return repr(str(value))
    if isinstance(value, tuple):
        return f"({', '.join(map(_literal, value))}{',' if len(value) == 1 else ''})"
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("a figure cannot be drawn at a value that is not finite")
    return str(int(number)) if number.is_integer() and abs(number) < 1e6 else repr(number)


@dataclass(frozen=True)
class _Call:
    """One call in the script. Arguments without a default are positional."""

    function: str
    arguments: dict[str, object]
    defaults: dict[str, object]
    on: str = ""

    def shape(self) -> tuple:
        return self.function, self.on, tuple(self.arguments)


def _artist_call(target: str, artist: Artist) -> _Call:
    match artist:
        case Guide(axis, at, color, line, width):
            crossing = {"x": "v", "y": "h"}[axis]
            function = f"{target}.ax{crossing}line"
            style = {"color": color, "linestyle": line, "linewidth": width, "zorder": 2}
            return _Call(function, {"at": at, **style}, dict.fromkeys(style))
        case Span(low, high, color, alpha):
            style = {"color": color, "alpha": alpha, "linewidth": 0, "zorder": 0}
            arguments = {"low": low, "high": high, **style}
            return _Call(f"{target}.axvspan", arguments, dict.fromkeys(style))
        case Note(x, y, text, in_axes, align, valign):
            style = {"ha": align, "va": valign, "xycoords": "axes fraction" if in_axes else "data"}
            arguments = {"text": _text(text), "at": (x, y), **style}
            return _Call(
                f"{target}.annotate",
                arguments,
                {"ha": "left", "va": "baseline", "xycoords": "data"},
            )
    arguments = {field.name: getattr(artist, field.name) for field in fields(artist)}
    if arguments.get("label") is not None:
        arguments["label"] = _legend_text(artist.label)
    if arguments.get("labels") is not None:
        arguments["labels"] = tuple(map(_legend_text, artist.labels))
    defaults = {f.name: f.default for f in fields(artist) if f.default is not MISSING}
    return _Call(type(artist).__name__.lower(), arguments, defaults, on=target)


def _panel_calls(axes: Axes) -> list[_Call]:
    defaults = {"xscale": "linear", "yscale": "linear", "xlim": None, "ylim": None}
    defaults |= {"xlabel": "", "ylabel": "", "title": ""}
    texts = {name: _text(getattr(axes, name)) for name in ("xlabel", "ylabel", "title")}
    settings = {"xscale": axes.xscale, "yscale": axes.yscale}
    settings |= {"xlim": axes.xlim, "ylim": axes.ylim} | texts
    calls = [_artist_call("ax", artist) for artist in axes.artists]
    calls.append(_Call("ax.set", settings, defaults))
    if (right := axes.right) is not None:
        calls.append(_Call("right = right_axis", {}, {}, on="ax"))
        calls += [_artist_call("right", artist) for artist in right.artists]
        settings = {"yscale": right.yscale, "ylim": right.ylim}
        calls.append(_Call("right.set", settings | {"ylabel": _text(right.ylabel)}, defaults))
    if axes.legend and right is not None:
        calls.append(_Call("legend", {}, {}, on="ax, right"))
    elif axes.legend:
        calls.append(_Call("ax.legend", {}, {}))
    return calls


def _written(call: _Call, shown: dict[str, str]) -> str:
    """Write a call, giving each argument in *shown* its text there."""
    parts = [call.on] if call.on else []
    parts += [f"{name}={text}" if name in call.defaults else text for name, text in shown.items()]
    return f"{call.function}({', '.join(parts)})"


def _block(passes: Sequence[Sequence[_Call]], panels: bool = False) -> list[str]:
    """Write calls of one shape, as a loop over what differs when there are several passes.

    With ``panels`` each pass draws on its own axes.
    """
    variables: dict[tuple[str, ...], str] = {}
    body = []
    for calls in zip(*passes, strict=True):
        first, shown = calls[0], {}
        for name in first.arguments:
            values = tuple(_literal(call.arguments[name]) for call in calls)
            if len(set(values)) == 1:
                if name not in first.defaults or values[0] != _literal(first.defaults[name]):
                    shown[name] = values[0]
                continue
            plain = f"{first.function.rpartition('.')[2]}_{name}"
            choices = chain([name, plain], (f"{plain}_{number}" for number in count(2)))
            unused = next(choice for choice in choices if choice not in variables.values())
            shown[name] = variables.setdefault(values, unused)
        body.append(_written(first, shown))
    if len(passes) == 1:
        return body
    body = [f"    {line}" for line in body]
    if not variables:
        return ["for ax in axes:" if panels else f"for _ in range({len(passes)}):", *body]
    if len(variables) == 1 and not panels:
        ((values, name),) = variables.items()
        return [f"for {name} in [{', '.join(values)}]:", *body]
    comma = "," if len(variables) == 1 else ""
    table = [f"    ({', '.join(row)}{comma})," for row in zip(*variables, strict=True)]
    names = ", ".join(variables.values()) + comma
    if panels:
        return [f"for ax, ({names}) in zip(axes, [", *table, "]):", *body]
    return [f"for {names} in [", *table, "]:", *body]


def _fold(calls: Sequence[_Call]) -> list[str]:
    """Write calls in order, turning three or more repeats of a pattern into a loop."""
    lines: list[str] = []
    start = 0
    while start < len(calls):
        best = (1, 1)
        for period in range(1, (len(calls) - start) // 3 + 1):
            pattern = [call.shape() for call in calls[start : start + period]]
            repeats = 1
            while [
                call.shape()
                for call in calls[start + repeats * period : start + (repeats + 1) * period]
            ] == pattern:
                repeats += 1
            if repeats >= 3 and period * repeats > best[0] * best[1]:
                best = (period, repeats)
        period, repeats = best
        stop = start + period * repeats
        lines += _block([calls[at : at + period] for at in range(start, stop, period)])
        start = stop
    return lines


def script_text(figure: Figure, suffix: str) -> str:
    """Return the script that draws *figure* and saves it beside itself with *suffix*."""
    panels = [_panel_calls(axes) for axes in figure.axes]
    size = _literal(tuple(figure.size))
    if len(panels) == 1:
        drawing = [
            f'fig, ax = plt.subplots(figsize={size}, layout="constrained")',
            *_fold(panels[0]),
        ]
    else:
        drawing = []
        for index, calls in enumerate(panels):
            drawing += ["", f"ax = axes[{index}]", *_fold(calls)]
        if len({tuple(call.shape() for call in calls) for calls in panels}) == 1:
            drawing = min(
                drawing, ["", *_block(panels, panels=True)], key=lambda lines: len("".join(lines))
            )
        drawing.insert(
            0,
            f"fig, axes = plt.subplots({len(panels)}, sharex={figure.share_x}, figsize={size}, "
            'layout="constrained")',
        )
    used = {call.function for calls in panels for call in calls}
    helpers = [text for name, text in _HELPERS.items() if name in used]
    sections = ['"""Draw the figure in this folder. Needs numpy and matplotlib 3.8 or later."""\n']
    sections.append(
        "from functools import lru_cache\nfrom pathlib import Path\n\n"
        "import matplotlib.pyplot as plt\nimport numpy as np\n"
    )
    sections.append(_STYLE)
    sections += [f"\n{text}" for text in (_LOAD, *helpers)]
    sections.append("\n" + "\n".join(drawing) + "\n")
    if suffix == ".eps":
        sections.append(_EPS)
    sections.append(f"fig.savefig(Path(__file__).with_suffix({suffix!r}))\n")
    return "\n".join(sections)
