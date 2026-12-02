"""Reflow the archived daily time and token panels and their linear insets."""
import sys
from matplotlib.lines import Line2D
from readable_common import DATA, INK, axes_at, export, get_stage, legend_at, start, subcaption

sys.path.insert(0, str(DATA / "section633_scalability"))
from render_daily_totals_nature import POLICIES, SUBCAPTIONS, daily_totals, draw_panel


def main():
    stage = get_stage()
    rows, focus = daily_totals()
    figure = start(213, stage=stage, number=8)
    a, b = (axes_at(figure, x, 37, 171, 146) for x in (40, 267))
    details = [
        draw_panel(a, rows, focus, field="wall_hours", divisor=1, ylabel="Wall-clock time (h)",
                   major_ticks=(0, 100, 200, 300, 400, 500), upper=527, detail_upper=10,
                   detail_title="Detail (0–10 h)"),
        draw_panel(b, rows, focus, field="total_tokens", divisor=1e6, ylabel="Total tokens (million)",
                   major_ticks=(0, 500, 1000, 1500, 2000), upper=2110, detail_upper=30,
                   detail_title="Detail (0–30 million tokens)"),
    ]
    for axis, detail in zip((a, b), details, strict=True):
        axis.tick_params(labelsize=6.5)
        axis.xaxis.label.set_size(7)
        axis.yaxis.label.set_size(7)
        for value in axis.texts:
            value.set_fontsize(7)
        detail.tick_params(axis="both", labelsize=6.5, pad=1.85)
        detail.set_title(detail.get_title(loc="left"), loc="left", fontsize=7, pad=3.65, color=INK)
        event, dual = detail.texts
        for value in (event, dual):
            value.set_fontsize(7)
        event.set_ha("center")
        event.set_position((0.0, 7.0))

    handles = [Line2D([], [], color=color, ms=3.0, mew=.5, marker=marker,
                      linestyle=linestyle, lw=1.35, label=name)
               for _, name, color, marker, linestyle in reversed(POLICIES)]
    legend_at(figure, 223.925, 204, handles, size=7, columnspacing=1.55)
    subcaption(figure, 117.0, 8.0, SUBCAPTIONS[0])
    subcaption(figure, 346.0, 8.0, SUBCAPTIONS[1])
    export(figure, (a,b), stage, 8, row_groups=[["a","b"]], inset_axes=details)


if __name__ == "__main__":
    main()
