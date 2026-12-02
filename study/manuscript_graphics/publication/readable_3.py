"""Keep the map artwork and reflow the map labels, keys, and scale."""
from io import BytesIO
from pathlib import Path
import json
import sys

from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from readable_common import INK, dimensions, figure_text, get_stage, start, subcaption, plt
from audit_panel_alignment import audit_layout_manifest, exit_code

sys.path.insert(0, r"C:\Users\Admin\AppData\Local\Temp\codex-figure5-legibility-7c068224fb97872eeeff\audit_deps")
import pymupdf

SUBCAPTIONS = ("(a) Road network and charging sites.", "(b) Distribution test feeder.")
ROAD, FEEDER, FAST, SLOW, SOURCE = "#74838E", "#335A73", "#AC5C39", "#2A8283", "#253746"
RIVER = "#31576B"


def line(figure, x0, y0, x1, y1, color, thickness):
    width, height = (v * 72 for v in figure.get_size_inches())
    figure.add_artist(Line2D([x0 / width, x1 / width], [y0 / height, y1 / height],
                             color=color, transform=figure.transFigure, linewidth=thickness))


def key(figure, x, y, label, color, marker=None):
    if marker is None:
        line(figure, x, y + 2.4, x + 11, y + 2.4, color, 0.90)
    else:
        width, height = (v * 72 for v in figure.get_size_inches())
        figure.add_artist(Line2D([(x + 5.5) / width], [(y + 2.4) / height],
                                 transform=figure.transFigure, linestyle="none",
                                 marker=marker, markersize=4.35, color=color, markeredgewidth=0))
    figure_text(figure, x + 15.0, y, label, fontsize=7, va="baseline", color=INK)


def main():
    stage = get_stage()
    info = dimensions(stage, 3)
    width = info["width_pt"]
    left_margin, gap, bottom = 8.0, 12.0, 49.0
    panel_width = (width - left_margin * 2 - gap) / 2
    x_lefts = (left_margin, left_margin + panel_width + gap)
    with pymupdf.open(info["vector_candidates"][0]) as original:
        source = original[0]
        maps = sorted((pymupdf.Rect(row["bbox"]) for row in source.get_image_info()), key=lambda rect: rect.x0)
        assert len(maps) == 2 and abs(maps[0].width - maps[1].width) < .01
        panel_height = panel_width * maps[0].height / maps[0].width
        height = bottom + panel_height + 5.8
        assert len(source.search_for("Yangtze River")) == 2
        labels = [line["bbox"] for block in source.get_text("dict")["blocks"]
                  for line in block.get("lines", [])]
        for bounds in labels:
            source.add_redact_annot(bounds, fill=False, cross_out=False)
        source.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                                graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                                text=pymupdf.PDF_REDACT_TEXT_REMOVE)
        assert not source.get_text().strip()
        legend_strip = pymupdf.Rect(0, max(box.y1 for box in maps) + .40, source.rect.width, source.rect.height)
        source.add_redact_annot(legend_strip, fill=False, cross_out=False)
        source.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                                graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
                                text=pymupdf.PDF_REDACT_TEXT_REMOVE)

        overlay = start(height, stage=stage, number=3)
        for x, cap in zip(x_lefts, SUBCAPTIONS, strict=True):
            overlay.add_artist(Rectangle((x / width, bottom / height), panel_width / width, panel_height / height,
                                         transform=overlay.transFigure, facecolor="none",
                                         linewidth=.53, edgecolor="#CCD8DE"))
            figure_text(overlay, x + panel_width - 6.7, bottom + panel_height - 19.5, "Yangtze River",
                        ha="right", va="baseline", fontsize=6.65, color=RIVER, fontstyle="italic")
            subcaption(overlay, x + panel_width / 2, 8.8, cap)
        x, y = x_lefts
        key(overlay, x+2.3, 36.8, "Simulated links", ROAD)
        key(overlay, x+101.0, 36.8, "Fast charging (10)", FAST, "o")
        key(overlay, x+2.3, 24.5, "Slow charging (130)", SLOW, "s")
        scale_left = x + 102
        # The source's 5 km line is 25.1043 pt before the map is re-placed.
        scale_right = scale_left + 25.1043 * panel_width / maps[0].width
        line(overlay, scale_left, 27.0, scale_right, 27.0, SOURCE, .65)
        for end in (scale_left, scale_right):
            line(overlay, end, 25.7, end, 28.3, SOURCE, .65)
        figure_text(overlay, scale_right + 3.1, 24.5, "5 km", fontsize=6.5, color=INK)
        figure_text(overlay, scale_right + 30.0, 24.5, "↑ N", fontsize=6.5, color=INK)
        key(overlay, y+2.3, 36.8, "Feeder branch", FEEDER)
        key(overlay, y+101.0, 36.8, "Bus", FEEDER, "o")
        key(overlay, y+2.3, 24.5, "Fast-charge bus", FAST, "o")
        key(overlay, y+101.0, 24.5, "Source bus", SOURCE, "s")

        with BytesIO() as memory, pymupdf.open() as output:
            overlay.savefig(memory, format="pdf", transparent=True)
            axis_page = output.new_page(width=width, height=height)
            for x_left, clip in zip(x_lefts, maps, strict=True):
                loc = pymupdf.Rect(x_left, height-bottom-panel_height, x_left+panel_width, height-bottom)
                axis_page.show_pdf_page(loc, original, 0, clip=clip)
            with pymupdf.open(stream=memory.getvalue(), filetype="pdf") as markings:
                axis_page.show_pdf_page(axis_page.rect, markings, 0)
            output.set_metadata({"title": "Figure 3. Road network and distribution test feeder",
                                 "subject": "Tiles via OpenFreeMap. © OpenMapTiles. Map data © OpenStreetMap contributors."})
            output.save(stage/"Figure_3.pdf", garbage=4, deflate=True)
            axis_page.get_pixmap(dpi=600, alpha=False).save(stage/"Figure_3.png")
        plt.close(overlay)
        manifest={"schema_version":1,"backend":"Python","figure":{"width_pt":width,"height_pt":height},
                  "panels":[{"id":id,"bbox_pt":[x0,bottom,x0+panel_width,bottom+panel_height]}
                            for id,x0 in zip(("a","b"),x_lefts,strict=True)],
                  "row_groups":[["a","b"]]}
        layout=audit_layout_manifest(manifest)
        assert exit_code(layout,strict=True)==0
        (stage/"Figure_3.alignment.json").write_text(json.dumps(layout,indent=2),encoding="utf-8")
    print("Figure 3: map extent, scale and plotted networks preserved")


if __name__ == "__main__":
    main()

