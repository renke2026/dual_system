"""Reflow the manuscript's original vector maps with subcaptions below."""

import json
from pathlib import Path
import sys

import pymupdf


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
SOURCE = (WORKSPACE / "dualfuxian/dualsystem-实验/diagnostics/37nodes_seed42"
          / "parking_validation/figure/chapter4_nanjing_map.pdf")
FONT_FILE = WORKSPACE / "dual-system-返修-稿子/tmp/word_fidelity_20261120/fonts/type1/sfss0800.pfb"
WIDTH_MM = 150.2  # The figure width recorded in the current manuscript's drawing extent.
SUBCAPTIONS = ("(a) Road network and charging sites.", "(b) Distribution test feeder.")
OLD_HEADERS = {"a   Road network and charging sites", "b   Distribution test feeder"}
CREDIT = (
    "Tiles via OpenFreeMap, © OpenMapTiles. "
    "Map data © OpenStreetMap contributors (www.openstreetmap.org/copyright)."
)

sys.path.insert(0, str(HERE.parent / "figure8/bc_options"))
sys.path.insert(0, str(Path.home() / ".codex/skills/nature-figure/scripts"))
from audit_panel_alignment import audit_layout_manifest, exit_code, render_text
from manuscript_subcaptions import add_captions_to_pdf, reference_style


def lines_on(page):
    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        for line in block.get("lines", []):
            yield "".join(span["text"] for span in line["spans"]), pymupdf.Rect(line["bbox"])


def clean_source(page):
    text_to_remove = [(text, rect) for text, rect in lines_on(page)
                      if text in OLD_HEADERS or text.startswith("Basemap:")]
    if len(text_to_remove) != 3:
        raise ValueError("Expected two original panel headings and a basemap credit")
    for _, rect in text_to_remove:
        page.add_redact_annot(rect, fill=False, cross_out=False)
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                          graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                          text=pymupdf.PDF_REDACT_TEXT_REMOVE)
    return max(rect.y1 for _, rect in lines_on(page))


def prepare_caption_resources(document, page):
    kind, resources = document.xref_get_key(page.xref, "Resources")
    if kind != "xref":
        raise ValueError("The composed page requires an indirect Resources dictionary")
    resource_xref = int(resources.split()[0])
    font_kind, font_object = document.xref_get_key(resource_xref, "Font")
    if font_kind != "xref":
        font_dictionary = document.get_new_xref()
        document.update_object(font_dictionary, font_object if font_kind == "dict" else "<< >>")
        document.xref_set_key(resource_xref, "Font", f"{font_dictionary} 0 R")


def main():
    output = HERE / "Figure_3_Nanjing_networks"
    qa = HERE / "qa"
    qa.mkdir(exist_ok=True)
    with (pymupdf.open(SOURCE) as original,
          pymupdf.open(WORKSPACE / "dual_system.pdf") as reference,
          pymupdf.open() as document):
        source = original[0]
        artwork_bottom = clean_source(source)
        maps = sorted((pymupdf.Rect(info["bbox"]) for info in source.get_image_info()), key=lambda rect: rect.x0)
        if len(maps) != len(SUBCAPTIONS):
            raise ValueError("The source must contain one basemap for each panel")

        reference_page, font, size, word_space, gap, padding = reference_style(reference)
        top = min(rect.y0 for rect in maps) - 6
        crop = pymupdf.Rect(0, top, source.rect.width, artwork_bottom + 1.5)
        width = WIDTH_MM / 25.4 * 72
        factor = width / crop.width
        caption_depth = (artwork_bottom - top) * factor + gap + padding
        height = caption_depth + 8.7

        layout = {"schema_version": 1, "backend": "PDF", "figure": {"width_pt": width, "height_pt": height},
                  "panels": [], "row_groups": [["a", "b"]]}
        anchors = []
        for column, (panel, rect) in enumerate(zip("ab", maps, strict=True)):
            x0, x1 = rect.x0 * factor, rect.x1 * factor
            y0, y1 = height - (rect.y1 - top) * factor, height - (rect.y0 - top) * factor
            layout["panels"].append(dict(id=panel, bbox_pt=[x0, y0, x1, y1], grid_id="maps",
                                         row_start=0, row_stop=1, col_start=column, col_stop=column + 1))
            anchors.append(((x0 + x1) / 2, height - caption_depth))
        report = audit_layout_manifest(layout, tolerance_pt=1.5)
        if exit_code(report, strict=True):
            raise ValueError(render_text(report, strict=True))

        page = document.new_page(width=width, height=height)
        page.show_pdf_page(pymupdf.Rect(0, 0, width, crop.height * factor), original, 0, clip=crop)
        prepare_caption_resources(document, page)
        add_captions_to_pdf(document, reference, reference_page, font, size, word_space,
                            SUBCAPTIONS, anchors, FONT_FILE)
        document.set_metadata({"title": "Figure 3. Nanjing road network and distribution test feeder",
                               "subject": CREDIT})
        document.save(output.with_suffix(".pdf"), garbage=4, deflate=True)
        document[0].get_pixmap(dpi=600, alpha=False).save(output.with_suffix(".png"))

    (HERE / "Figure_3_map_credit.txt").write_text(CREDIT + "\n", encoding="utf-8")
    report["subcaptions"] = {"font": font, "size_pt": size, "gap_pt": gap + padding,
                             "positions_pt": dict(zip(SUBCAPTIONS, anchors, strict=True))}
    (qa / "alignment.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
