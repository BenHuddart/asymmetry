"""Exported figure folders: what the script draws, and how the folder reaches its destination."""

import ast
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

from asymmetry.core.fitting.parameters import PARAM_INFO_REGISTRY, get_param_info
from asymmetry.figure_export import (
    Axes,
    Band,
    Curve,
    Figure,
    Guide,
    MathText,
    Note,
    Points,
    RenderError,
    Span,
    Stack,
    export_folder,
    render,
    script_text,
)
from tests.figure_scripts import run_figure_script

matplotlib = pytest.importorskip("matplotlib")
image = pytest.importorskip("matplotlib.image")

HOSTILE = 'a\'b"\n"""); raise SystemExit(7)  # {x} %s \\alpha $y_$ \\$ \u202e'
X = np.linspace(0, 5, 11)
COLUMNS = {
    "x": X,
    "y": np.cos(X),
    "e": 0.1 + 0.01 * X,
    "low": (X > 4) * 1.0,
    "segment": np.array([0, 0, 0, -1, 1, 1, 1, 1, 1, 2, 2]),
    "first": np.full(11, 0.5),
    "second": np.linspace(-0.2, 0.8, 11),
}


def write_table(path, columns=COLUMNS, title="a title"):
    with open(path, "w", encoding="utf-8") as stream:
        header = "" if title is None else f"!  Title: {title}\n!\n"
        stream.write(f"{header}! columns: {' '.join(columns)}\n")
        np.savetxt(stream, np.column_stack(list(columns.values())), fmt="%.10g")


def one_table(folder):
    write_table(folder / "data.dat")


def panel(*artists, **settings):
    return Figure((Axes(artists, (0, 5), (-2, 2), **settings),))


def export(destination, figure, write, **options):
    def build(folder):
        write(folder)
        return figure

    return export_folder(destination, build, **options)


OBSERVATIONS = Points("data.dat", "x", "y", "e", label="run")


def drawn(figure, tmp_path, write=one_table):
    write(tmp_path)
    return run_figure_script(script_text(figure, ".png"), tmp_path)


@pytest.mark.parametrize("text", ["2 m² for $5", r"$T$ at 2 m² for \\$5", "10 m²"])
def test_exponents_become_maths_only_beside_maths(text):
    script = script_text(Figure((Axes((), title=MathText(text)),)), ".pdf")
    assert ("m$^{2}$" in script) is (text.startswith("$T$"))


def test_every_parameter_label_has_its_characters(tmp_path, caplog):
    labels = {get_param_info(name).latex_label() for name in PARAM_INFO_REGISTRY}
    labels |= {"$\\lambda$ (µs⁻¹)", r"costs \$5 ($T$, K⁻²)"}
    for label in sorted(labels):
        drawn(Figure((Axes((), xlabel=MathText(label)),)), tmp_path)
    assert not [record.message for record in caplog.records if "glyph" in record.message]


def test_importing_the_package_loads_neither_qt_nor_matplotlib():
    code = (
        "import sys, asymmetry.figure_export\n"
        "assert not {'matplotlib', 'PySide6', 'asymmetry.gui'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_points_keep_values_errors_offset_and_grey_points(tmp_path):
    points = Points("data.dat", "x", "y", "e", color="blue", gray="low", offset=3, label="r")
    (ax,) = drawn(panel(points), tmp_path).axes
    low = X > 4
    for container, shown, color in zip(ax.containers, (~low, low), ("blue", "gray"), strict=True):
        line, _caps, (bars,) = container
        np.testing.assert_allclose(line.get_xydata(), np.c_[X, np.cos(X) + 3][shown], atol=1e-9)
        assert line.get_color() == color
        heights = [np.ptp(segment[:, 1]) for segment in bars.get_segments()]
        np.testing.assert_allclose(heights, 2 * COLUMNS["e"][shown], atol=1e-9)
    assert ax.get_legend_handles_labels()[1] == ["r"]


def test_segments_join_only_their_own_bins(tmp_path):
    points = Points("data.dat", "x", "y", color="blue", gray="low", segment="segment")
    (ax,) = drawn(panel(points), tmp_path).axes
    joined = [(line.get_color(), list(line.get_xdata())) for line in ax.lines if line.is_dashed()]
    assert joined == [
        ("blue", [0, 0.5, 1]),
        ("blue", [2, 2.5, 3, 3.5, 4]),
        ("gray", [4.5, 5]),
    ]


def test_open_markers_horizontal_errors_and_curve(tmp_path):
    points = Points("data.dat", "x", "y", "e", xerr="e", marker="s", filled=False)
    curve = Curve("data.dat", "x", "y", color="green", line="dotted", offset=-1, label="fit")
    (ax,) = drawn(panel(points, curve), tmp_path).axes
    marker, _caps, bars = ax.containers[0]
    assert (marker.get_marker(), marker.get_markerfacecolor(), len(bars)) == ("s", "white", 2)
    line = ax.lines[-1]
    assert (line.get_color(), line.get_linestyle(), line.get_label()) == ("green", ":", "fit")
    np.testing.assert_allclose(line.get_ydata(), np.cos(X) - 1, atol=1e-9)


def test_stack_rises_from_zero_without_negative_parts(tmp_path):
    stack = Stack("data.dat", "x", ("first", "second"), ("red", "blue"), ("one", "two"))
    (ax,) = drawn(panel(stack), tmp_path).axes
    tops = [line.get_ydata() for line in ax.lines]
    np.testing.assert_allclose(tops[0], 0.5)
    np.testing.assert_allclose(tops[1], 0.5 + np.maximum(COLUMNS["second"], 0), atol=1e-9)
    assert ax.get_legend_handles_labels()[1] == ["one", "two"]


def test_band_guides_spans_notes_and_a_second_axis(tmp_path):
    right = Axes((Curve("data.dat", "x", "second", label="b"),), (0, 1), (0, 9), ylabel="right")
    figure = panel(
        Band("data.dat", "x", "y", "e"),
        Guide("x", 2.5),
        Guide("y", 0.5),
        Span(1, 2, "orange"),
        Note(1, 0, "data"),
        Note(0.1, 0.9, "axes", in_axes=True),
        OBSERVATIONS,
        xlabel="Time (µs)",
        ylabel=MathText(r"$\lambda$"),
        title="T",
        yscale="symlog",
        legend=True,
        right=right,
    )
    ax, second = drawn(figure, tmp_path).axes
    band = ax.collections[0].get_paths()[0].vertices
    assert band[:, 1].max() == pytest.approx(1.1)
    assert [list(line.get_xdata()) for line in ax.lines[:2]] == [[2.5, 2.5], [0, 1]]
    assert [text.get_text() for text in ax.texts] == ["data", "axes"]
    assert (ax.get_xlim(), ax.get_ylim(), ax.get_yscale()) == ((0, 5), (-2, 2), "symlog")
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_title()) == ("Time (µs)", r"$\lambda$", "T")
    assert (second.get_ylim(), second.get_ylabel()) == ((0, 9), "right")
    assert [text.get_text() for text in second.get_legend().get_texts()] == ["run", "b"]


def many_panels(count):
    return Figure(
        tuple(
            Axes(
                (
                    Stack(f"{i}.dat", "x", ("first", "second"), ("red", "blue")),
                    Points(f"{i}.dat", "x", "y", "e"),
                ),
                (0, 5),
                (-2, 2),
                title=f"group {i}",
            )
            for i in range(count)
        ),
        size=(4, 2 * count),
    )


def test_repeated_series_and_panels_become_loops_that_draw_the_same_figure(tmp_path):
    def write(folder):
        for i in range(6):
            write_table(folder / f"{i}.dat", COLUMNS | {"y": np.full(11, float(i))})

    artists = []
    for i in range(6):
        artists += [
            Points(f"{i}.dat", "x", "y", "e", color=f"C{i}", offset=10.0 * i),
            Curve(f"{i}.dat", "x", "y", color=f"C{i}", offset=10.0 * i),
        ]
    artists += [Guide("y", 10.0 * i) for i in range(6)]
    series = panel(*artists)
    assert script_text(series, ".pdf").count("    points(ax,") == 1
    (ax,) = drawn(series, tmp_path, write).axes
    assert [bars[0].get_ydata()[0] for bars in ax.containers] == [11.0 * i for i in range(6)]
    curves = [line.get_ydata()[0] for line in ax.lines if line.get_linewidth() == 1.6]
    assert curves == [11.0 * i for i in range(6)]
    guides = [line.get_ydata()[0] for line in ax.lines if line.get_linestyle() == "-"]
    assert guides[-6:] == [10.0 * i for i in range(6)]

    groups = many_panels(6)
    assert script_text(groups, ".pdf").count("    stack(ax,") == 1
    axes = drawn(groups, tmp_path, write).axes
    assert [ax.get_title() for ax in axes] == [f"group {i}" for i in range(6)]
    assert [ax.containers[0][0].get_ydata()[0] for ax in axes] == list(range(6))


def test_panels_that_differ_are_written_one_by_one(tmp_path):
    bare = Axes((Guide("x", 1),), (0, 5), (0, 1), title="bare")
    figure = Figure((*many_panels(1).axes, bare, *many_panels(1).axes))
    axes = drawn(figure, tmp_path, lambda folder: write_table(folder / "0.dat")).axes
    assert [ax.get_title() for ax in axes] == ["group 0", "bare", "group 0"]


def test_hostile_text_is_drawn_and_never_runs(tmp_path):
    points = Points("data.dat", "x", "y", label=HOSTILE)
    hidden = Curve("data.dat", "x", "y", label="_hidden")
    figure = panel(points, hidden, Note(0, 0, HOSTILE), title=HOSTILE, xlabel="_x", legend=True)
    script = script_text(figure, ".png")
    assert "\u202e" not in script
    ast.parse(script)
    (ax,) = drawn(figure, tmp_path).axes
    shown = HOSTILE.replace("\n", " ").replace("\u202e", " ").replace("$", r"\$")
    assert ax.get_title() == shown
    assert ax.texts[0].get_text() == shown
    assert ax.get_xlabel() == "_x"
    assert {text.get_text() for text in ax.get_legend().get_texts()} == {shown, " _hidden"}


def test_hostile_file_names_change_no_data(tmp_path):
    name = "it's {x} %s \\ $ é.dat" if os.name != "nt" else "it's {x} %s $ é.dat"
    figure = panel(Curve(name, "x", "y"))
    (ax,) = drawn(figure, tmp_path, lambda folder: write_table(folder / name)).axes
    np.testing.assert_allclose(ax.lines[0].get_ydata(), np.cos(X), atol=1e-9)


@pytest.mark.parametrize(
    "title", [None, "! columns: a b c", "first\n9 9 9 9 9 9 9", "a\u20289 9 9 9 9 9 9"]
)
def test_only_rows_after_the_column_names_are_data(tmp_path, title):
    def write(folder):
        write_table(folder / "data.dat", title=title)
        with open(folder / "data.dat", "a", encoding="utf-8") as stream:
            stream.write("  \n")

    (ax,) = drawn(panel(Curve("data.dat", "x", "y")), tmp_path, write).axes
    np.testing.assert_allclose(ax.lines[0].get_ydata(), np.cos(X), atol=1e-9)


@pytest.mark.parametrize(("colors", "labels"), [(("red",), None), (("red", "blue"), ("one",))])
def test_a_stack_needs_a_colour_and_label_for_every_component(colors, labels):
    with pytest.raises(ValueError, match="component"):
        Stack("data.dat", "x", ("first", "second"), colors, labels)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_limit_that_is_not_finite_is_refused(value):
    with pytest.raises(ValueError, match="not finite"):
        script_text(Figure((Axes((), (0, value), (0, 1)),)), ".pdf")


def test_a_copied_folder_redraws_the_same_pixels_without_asymmetry(tmp_path):
    figure = panel(OBSERVATIONS, title="µs⁻¹ χ² Å⁻² λ σ ν Δ ½", legend=True)
    exported = export(tmp_path / "plot.mplplot", figure, one_table, output_format="png")
    assert [path.name for path in exported.files] == ["data.dat", "plot.png", "plot.py"]
    assert exported.preview.startswith(b"%PDF")
    copy = tmp_path / "elsewhere"
    shutil.copytree(exported.path, copy)
    guard = (
        "import runpy, sys\n"
        "for name in ('asymmetry', 'scipy', 'PySide6'): sys.modules[name] = None\n"
        f"runpy.run_path({str(copy / 'plot.py')!r}, run_name='__main__')"
    )
    environment = os.environ | {"MPLBACKEND": "agg"}
    for command in (["-I", str(copy / "plot.py")], [str(copy / "plot.py")], ["-c", guard]):
        (copy / "plot.png").unlink()
        command = [sys.executable, "-W", "error::UserWarning", *command]
        subprocess.run(command, check=True, env=environment, timeout=60)
        before, after = (image.imread(folder / "plot.png") for folder in (exported.path, copy))
        np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize("name", ["numpy", "Copy", "random.old", "PyQt6"])
def test_a_script_never_takes_the_name_of_a_module_it_needs(tmp_path, name):
    exported = export(
        tmp_path / f"{name}.mplplot", panel(OBSERVATIONS), one_table, output_format="svg"
    )
    script = exported.path / f"{name}_figure.py"
    environment = os.environ | {"MPLBACKEND": "agg"}
    subprocess.run([sys.executable, str(script)], check=True, env=environment, timeout=60)
    assert script.with_name(f"{name}_figure.svg").is_file()


def translucent_figure():
    return panel(
        Span(1, 2, "blue"),
        Band("data.dat", "x", "y", "e", color="red"),
        Stack("data.dat", "x", ("first", "second"), ("green", "C1"), ("one", "two")),
        OBSERVATIONS,
        xlabel="Time (µs⁻¹)",
        legend=True,
    )


def test_eps_draws_each_translucent_fill_as_its_colour_over_white(tmp_path):
    one_table(tmp_path)
    pdf, eps = (
        run_figure_script(script_text(translucent_figure(), suffix), tmp_path).axes[0]
        for suffix in (".pdf", ".eps")
    )

    def fills(ax):
        artists = [*ax.patches, *ax.collections[:3], *ax.get_legend().get_patches()]
        return np.array([np.ravel(artist.get_facecolor()) for artist in artists])

    before, after = fills(pdf), fills(eps)
    assert len(before) == 6 and np.all(before[:, 3] < 1)
    alpha = before[:, 3:]
    np.testing.assert_allclose(after[:, :3], before[:, :3] * alpha + 1 - alpha)
    np.testing.assert_array_equal(after[:, 3], 1)


def test_eps_fills_of_the_second_axis_leave_the_points_of_the_first_visible(tmp_path):
    one_table(tmp_path)
    stack = Stack("data.dat", "x", ("first", "second"), ("green", "orange"))
    figure = Figure((Axes((OBSERVATIONS,), right=Axes((stack,))),))

    (first, second), (pdf_first, pdf_second) = (
        run_figure_script(script_text(figure, suffix), tmp_path).axes for suffix in (".eps", ".pdf")
    )
    assert (first.get_ylim(), second.get_ylim()) == (pdf_first.get_ylim(), pdf_second.get_ylim())
    fills = [artist for artist in first.collections if len(artist.get_facecolor())]
    assert len(fills) == 2 and not second.collections
    assert max(fill.get_zorder() for fill in fills) < first.containers[0][0].get_zorder()
    for fill, original in zip(fills, pdf_second.collections, strict=True):
        shown, expected = (
            artist.get_transform().transform(artist.get_paths()[0].vertices)
            for artist in (fill, original)
        )
        np.testing.assert_allclose(shown, expected)


def test_a_restyled_eps_keeps_its_legend_frame_and_background(tmp_path):
    one_table(tmp_path)
    script = script_text(translucent_figure(), ".eps")
    restyled = script.replace(
        '"legend.frameon": False', '"legend.frameon": True, "axes.facecolor": (1, 0, 0, 0.5)'
    )
    assert restyled != script
    (ax,) = run_figure_script(restyled, tmp_path).axes
    np.testing.assert_allclose(ax.get_facecolor(), (1, 0.5, 0.5, 1))
    frame = ax.get_legend().get_frame()
    np.testing.assert_allclose(frame.get_edgecolor(), (0.8, 0.8, 0.8, 1))


def test_an_exported_eps_has_truetype_text_and_neither_bitmaps_nor_lost_transparency(tmp_path):
    exported = export(
        tmp_path / "plot.mplplot", translucent_figure(), one_table, output_format="eps"
    )
    source = (exported.path / "plot.eps").read_text(encoding="latin-1")
    assert source.startswith("%!PS-Adobe-3.0 EPSF-3.0")
    assert source.count("/FontType 42 def") == source.count("/FontName /") > 0
    assert "colorimage" not in source and "/ImageType" not in source
    assert exported.preview.startswith(b"%PDF")
    redrawn = subprocess.run(
        [sys.executable, str(exported.path / "plot.py")],
        check=True,
        capture_output=True,
        text=True,
        env=os.environ | {"MPLBACKEND": "agg"},
        timeout=60,
    )
    assert "transparency" not in redrawn.stderr


@pytest.mark.parametrize("suffix", [".pdf", ".svg", ".png"])
def test_only_eps_scripts_flatten_fills(suffix):
    figure = translucent_figure()
    script, eps = script_text(figure, suffix), script_text(figure, ".eps")
    drawing, _, saving = script.rpartition("fig.savefig")
    assert eps.startswith(drawing)
    assert saving == f"(Path(__file__).with_suffix({suffix!r}))\n"
    assert "ps.fonttype" in eps and "ps.fonttype" not in script


def broken(folder):
    write_table(folder / "data.dat", {"x": X})


def cancel():
    raise InterruptedError


@pytest.mark.parametrize(
    ("write", "poll", "error"),
    [(broken, lambda: None, RenderError), (one_table, cancel, InterruptedError)],
)
def test_a_failed_or_cancelled_export_keeps_the_earlier_folder(tmp_path, write, poll, error):
    destination = tmp_path / "plot.mplplot"
    destination.mkdir()
    (destination / "mine.txt").write_text("kept")
    with pytest.raises(error):
        export(
            destination,
            panel(OBSERVATIONS),
            write,
            output_format="pdf",
            poll=poll,
            replace=True,
        )
    assert [path.name for path in tmp_path.iterdir()] == ["plot.mplplot"]
    assert [path.name for path in destination.iterdir()] == ["mine.txt"]


def test_a_replaced_folder_is_kept_beside_the_new_one(tmp_path):
    destination = tmp_path / "plot.mplplot"
    destination.mkdir()

    def again(**options):
        return export(destination, panel(OBSERVATIONS), one_table, output_format="pdf", **options)

    assert again().replaced is None
    assert [path.name for path in tmp_path.iterdir()] == ["plot.mplplot"]
    (destination / "mine.txt").write_text("edited")
    with pytest.raises(FileExistsError):
        again()
    assert (destination / "mine.txt").read_text() == "edited"
    for number in (1, 2):
        replaced = again(replace=True).replaced
        assert replaced == tmp_path / f"plot (replaced {number}).mplplot"
        assert (replaced / "mine.txt").exists() == (number == 1)
        assert not (destination / "mine.txt").exists()


@pytest.mark.parametrize("contents", [[], ["mine.txt"]])
def test_a_folder_that_cannot_be_moved_into_place_leaves_the_earlier_one(
    tmp_path, monkeypatch, contents
):
    destination = tmp_path / "plot.mplplot"
    destination.mkdir()
    for name in contents:
        (destination / name).write_text("kept")
    rename = os.rename

    def locked(source, target):
        if ".asymmetry-export-" in str(source):
            raise PermissionError("in use")
        rename(source, target)

    monkeypatch.setattr(os, "rename", locked)
    with pytest.raises(PermissionError):
        export(
            destination,
            panel(OBSERVATIONS),
            one_table,
            output_format="pdf",
            replace=True,
        )
    assert [path.name for path in tmp_path.iterdir()] == ["plot.mplplot"]
    assert [path.name for path in destination.iterdir()] == contents


@pytest.mark.skipif(os.name == "nt", reason="links need a privilege on Windows")
@pytest.mark.parametrize("target", ["empty", "missing"])
def test_a_link_at_the_destination_is_replaced_and_its_target_kept(tmp_path, target):
    (tmp_path / "empty").mkdir()
    destination = tmp_path / "plot.mplplot"
    destination.symlink_to(tmp_path / target)
    with pytest.raises(FileExistsError):
        export(destination, panel(OBSERVATIONS), one_table, output_format="pdf")
    exported = export(
        destination, panel(OBSERVATIONS), one_table, output_format="pdf", replace=True
    )
    assert exported.replaced.is_symlink()
    assert destination.is_dir() and not destination.is_symlink()
    assert list((tmp_path / "empty").iterdir()) == []


def run_script(tmp_path, source, **options):
    script = tmp_path / "script.py"
    script.write_text(source)
    render.render(script, tmp_path / "preview.pdf", **({"poll": lambda: None} | options))


def test_a_script_error_and_its_long_message_are_reported(tmp_path):
    source = "print('x' * 300_000)\nraise ValueError('y' * 300_000)"
    with pytest.raises(RenderError, match="ValueError: y{300000}"):
        run_script(tmp_path, source)


def test_a_process_that_dies_is_reported(tmp_path):
    with pytest.raises(RenderError, match="exit code 3"):
        run_script(tmp_path, "import os; os._exit(3)")


@pytest.mark.parametrize("reason", [None, InterruptedError, EOFError])
def test_timeout_and_cancel_end_the_process(tmp_path, reason):
    started = tmp_path / "pid"
    source = (
        "import os, pathlib, time\n"
        f"pathlib.Path({str(started)!r}).write_text(str(os.getpid()))\n"
        "time.sleep(60)"
    )

    def poll():
        if reason and started.exists() and started.read_text():
            raise reason

    began = time.monotonic()
    with pytest.raises(reason or RenderError):
        run_script(tmp_path, source, poll=poll, timeout=50 if reason else 6)
    assert time.monotonic() - began < 30
    assert not [child for child in render.mp.active_children() if child.is_alive()]


def test_the_process_uses_this_process_matplotlib_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "config"))
    (tmp_path / "config").mkdir()
    source = (
        "import matplotlib, pathlib\n"
        "import matplotlib.pyplot as plt\n"
        "plt.figure()\n"
        "pathlib.Path(__file__).with_name('seen').write_text(matplotlib.get_configdir())"
    )
    run_script(tmp_path, source)
    assert (tmp_path / "seen").read_text() == str((tmp_path / "config").resolve())


def test_a_finished_export_survives_a_failed_clean_up(tmp_path, monkeypatch):
    destination = tmp_path / "lf.mplplot"
    destination.mkdir()

    def refuse(_path):
        raise PermissionError("in use")

    monkeypatch.setattr(type(tmp_path), "rmdir", refuse)
    figure = Figure((Axes((OBSERVATIONS,), (0, 5), (-1, 2)),))
    exported = export(destination, figure, one_table, output_format="pdf")
    assert exported.preview.startswith(b"%PDF")
    assert exported.replaced.is_dir()
