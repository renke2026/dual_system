"""Refine the manuscript's linear scale and inset design at Word placement width."""
import sys

from matplotlib.lines import Line2D
from readable_common import DATA, INK, axes_at, export, get_stage, legend_at, start, subcaption

sys.path.insert(0, str(DATA / "section633_scalability"))
from render_daily_totals_nature import POLICIES, SUBCAPTIONS, daily_totals, draw_panel


def main():
    stage = get_stage()
    rows, focus = daily_totals()
    figure = start(203.5, stage=stage, number=8)
    left_edges = (35.5, 265.0)
    width, height = [value * 72 for value in figure.get_size_inches()]
    axes = [axes_at(figure, left, 40.5, 178.5, 133.0) for left in left_edges]
    options = (
        dict(field="wall_hours", divisor=1, ylabel="Wall-clock time (h)",
             major_ticks=(0, 100, 200, 300, 400, 500), upper=527, detail_upper=10,
             detail_title="Detail (0–10 h)"),
        dict(field="total_tokens", divisor=1e6, ylabel="Total tokens (million)",
             major_ticks=(0, 500, 1000, 1500, 2000), upper=2110, detail_upper=30,
             detail_title="Detail (0–30 million tokens)"),
    )
    details = []
    for axis, left, config in zip(axes, left_edges, options, strict=True):
        detail = draw_panel(axis, rows, focus, **config)
        detail.set_axes_locator(None)
        detail.set_position(((left + 12.3) / width, 136.0 / height, 95.0 / width, 39.0 / height))
        assert axis.get_yscale() == detail.get_yscale() == "linear"
        axis.tick_params(labelsize=6.5)
        detail.tick_params(labelsize=6.5, pad=1.9)
        detail.set_title(config["detail_title"], loc="left", fontsize=7.0, pad=3.4, color=INK)

        overview, = axis.texts
        overview.set_fontsize(7.0)
        overview.set_position((-5.3, 5.25))
        event, dual = detail.texts
        event.set_ha("center")
        event.set_position((0, 6.0))
        dual.set_position((5.0, 3.4))
        for value in detail.texts:
            value.set_fontsize(7.0)
            value.set_color(INK)
        details.append(detail)

    handles = [Line2D([], [], color=color, marker=marker, markerfacecolor=color,
                      markersize=3.3, markeredgewidth=.42, linestyle=style,
                      linewidth=1.22, label=name)
               for _, name, color, marker, style in reversed(POLICIES)]
    legend_at(figure, width / 2, 193.9, handles, size=7, columnspacing=1.85,
              handlelength=2.45, handletextpad=.62)

    for axis, title in zip(axes, SUBCAPTIONS, strict=True):
        mid = (axis.get_position().x0 + axis.get_position().x1) * width / 2 - 6.5
        subcaption(figure, mid, 8.5, title)

    export(figure, axes, stage, 8, row_groups=[["a", "b"]], inset_axes=details)


if __name__ == "__main__":
    main()
