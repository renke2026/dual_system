"""Use the manuscript's embedded subcaption font in a composite figure."""

from base64 import b64encode
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape

from fontTools import subset
from fontTools.ttLib import TTFont
import numpy as np
from PIL import Image
import pymupdf


REFERENCE_CAPTION = "(a) Cognitive parameter updates."


def reference_style(document):
    for page in document:
        for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
            for line in block.get("lines", []):
                spans = line["spans"]
                if "".join(span["text"] for span in spans) != REFERENCE_CAPTION:
                    continue
                mark, space = spans[:2]
                center = (mark["bbox"][0] + spans[-1]["bbox"][2]) / 2
                baseline = mark["origin"][1]
                panels = [image for image in page.get_image_info(xrefs=True)
                          if image["bbox"][0] < center < image["bbox"][2] and image["bbox"][3] < baseline]
                image = max(panels, key=lambda panel: panel["bbox"][3])
                bottom = image["bbox"][3]
                with Image.open(BytesIO(document.extract_image(image["xref"])["image"])) as image_file:
                    pixels = np.asarray(image_file.convert("RGB"))
                    ink_rows = np.flatnonzero(np.any(pixels < 210, axis=(1, 2)))
                    padding = (len(pixels) - 1 - ink_rows[-1]) * (bottom - image["bbox"][1]) / len(pixels)
                font_size = mark["size"]
                word_space = (space["bbox"][2] - space["bbox"][0]) * 1000 / font_size
                return page.number, mark["font"], font_size, word_space, baseline - bottom, float(padding)
    raise ValueError("The reference subcaption was not found in the compiled manuscript")


def panel_anchors(figure, axes, baseline_gap, row_sizes):
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    point_per_pixel = 72 / figure.dpi
    boxes = [axis.get_tightbbox(renderer) for axis in axes]
    if any(size < 1 for size in row_sizes) or sum(row_sizes) != len(boxes):
        raise ValueError("Subcaption rows must account for all figure panels")
    anchors = []
    start = 0
    for size in row_sizes:
        row = boxes[start:start + size]
        baseline = min(box.y0 for box in row) * point_per_pixel - baseline_gap
        anchors.extend(((box.x0 + box.width / 2) * point_per_pixel, baseline) for box in row)
        start += size
    return anchors


def reference_xref(document, parent, key):
    kind, value = document.xref_get_key(parent, key)
    if kind != "xref":
        raise ValueError(f"Expected an indirect PDF resource for {key}")
    return int(value.split()[0])


def embed_full_type1(document, font_xref, font_name, font_path):
    sections = []
    with font_path.open("rb") as font:
        for kind in (1, 2, 1):
            if font.read(2) != bytes((0x80, kind)):
                raise ValueError("The full subcaption font has an invalid Type 1 segment")
            length = int.from_bytes(font.read(4), "little")
            section = font.read(length)
            if len(section) != length:
                raise ValueError("The full subcaption font is truncated")
            sections.append(section)
        if font.read(2) != bytes((0x80, 3)):
            raise ValueError("The full subcaption font has no Type 1 end marker")
    descriptor = reference_xref(document, font_xref, "FontDescriptor")
    stream = reference_xref(document, descriptor, "FontFile")
    document.update_stream(stream, b"".join(sections), compress=True)
    for i, section in enumerate(sections, start=1):
        document.xref_set_key(stream, f"Length{i}", str(len(section)))
    document.xref_set_key(font_xref, "BaseFont", f"/{font_name}")
    document.xref_set_key(descriptor, "FontName", f"/{font_name}")
    document.xref_set_key(descriptor, "CharSet", "null")


def add_captions_to_pdf(document, reference, page_number, font_name, size, space, labels, anchors, source_type1):
    # Copy the exact font program and metrics already used by the manuscript.
    document.insert_pdf(reference, from_page=page_number, to_page=page_number, links=False, annots=False)
    font_xref = next(font[0] for font in document[1].get_fonts() if font[3].split("+")[-1] == font_name)
    if source_type1 is not None:
        embed_full_type1(document, font_xref, font_name, source_type1)
    first = int(document.xref_get_key(font_xref, "FirstChar")[1])
    values = document.xref_object(reference_xref(document, font_xref, "Widths"))
    widths = [float(value) for value in values.strip("[]\n ").split()]
    page_xref = document[0].xref
    resources = reference_xref(document, page_xref, "Resources")
    font_dict = reference_xref(document, resources, "Font")
    document.xref_set_key(font_dict, "ManuscriptSubcaption", f"{font_xref} 0 R")
    document.delete_page(1)

    commands = []
    placements = []
    for label, (center, baseline) in zip(labels, anchors, strict=True):
        words = [word.encode("ascii") for word in label.split()]
        word_widths = [sum(widths[code - first] for code in word) for word in words]
        span = (sum(word_widths) + space * (len(words) - 1)) * size / 1000
        left = center - span / 2
        tokens = f" -{space:.6f} ".join(f"<{word.hex()}>" for word in words)
        commands.extend((
            "q", "0 g", f"BT /ManuscriptSubcaption {size:.9f} Tf",
            f"1 0 0 1 {left:.8f} {baseline:.8f} Tm [{tokens}] TJ", "ET", "Q",
        ))
        word_positions = [left]
        for width in word_widths[:-1]:
            word_positions.append(word_positions[-1] + (width + space) * size / 1000)
        placements.append((word_positions, baseline))
    content = document.get_new_xref()
    document.update_object(content, "<< >>")
    document.update_stream(content, "\n".join(commands).encode("ascii"))
    streams = " ".join(f"{xref} 0 R" for xref in (*document[0].get_contents(), content))
    document.xref_set_key(page_xref, "Contents", f"[{streams}]")
    return placements


def save_editable_svg(figure, output, source_font, size, labels, placements):
    with BytesIO() as svg:
        figure.savefig(svg, format="svg")
        markup = svg.getvalue().decode("utf-8")
    options = subset.Options()
    font_subset = subset.Subsetter(options=options)
    font_subset.populate(text="".join(labels))
    with TTFont(source_font) as ttf, BytesIO() as binary:
        family = ttf["name"].getDebugName(1)
        font_subset.subset(ttf)
        ttf.save(binary)
        data = b64encode(binary.getvalue()).decode("ascii")
    height = figure.get_figheight() * 72
    css = (
        f"<defs><style>@font-face {{font-family:'{family}';font-style:normal;font-weight:400;"
        f"src:url(data:font/ttf;base64,{data}) format('truetype')}}</style></defs>"
    )
    captions = []
    for label, (positions, baseline) in zip(labels, placements, strict=True):
        words = "".join(
            f'<tspan x="{left:.6f}">{escape(word)}</tspan>{separator}'
            for word, left, separator in zip(
                label.split(), positions, [" "] * (len(positions) - 1) + [""], strict=True
            )
        )
        captions.append(f'<text y="{height - baseline:.6f}">{words}</text>')
    text_group = (
        f'<g id="manuscript-subcaptions" fill="black" font-family="{escape(family)}" font-size="{size:.8f}"'
        f' font-weight="400" style="font-kerning:none">{"".join(captions)}</g>'
    )
    output.write_text(markup.replace("</svg>", css + text_group + "</svg>", 1), encoding="utf-8")


def export_with_subcaptions(
    figure, axes, labels, output, reference_pdf, source_font, *, row_sizes=(1, 2), source_type1=None,
):
    with pymupdf.open(reference_pdf) as reference:
        page, font, size, space, gap, padding = reference_style(reference)
        anchors = panel_anchors(figure, axes, gap + padding, row_sizes)
        if min(baseline for _, baseline in anchors) <= size:
            raise ValueError("The bottom margin is too small for the manuscript subcaptions")
        with TemporaryDirectory(dir=output.parent, prefix=".figure8-") as directory, BytesIO() as base:
            stage = Path(directory) / output.name
            figure.savefig(base, format="pdf")
            with pymupdf.open(stream=base.getvalue(), filetype="pdf") as rendered:
                placements = add_captions_to_pdf(
                    rendered, reference, page, font, size, space, labels, anchors, source_type1,
                )
                rendered.save(stage.with_suffix(".pdf"), garbage=4, deflate=True)
            save_editable_svg(figure, stage.with_suffix(".svg"), source_font, size, labels, placements)
            with pymupdf.open(stage.with_suffix(".pdf")) as rendered:
                rendered[0].get_pixmap(dpi=600, alpha=False).save(stage.with_suffix(".png"))
            for suffix in (".pdf", ".svg", ".png"):
                stage.with_suffix(suffix).replace(output.with_suffix(suffix))
    return {
        "font": font,
        "font_size_pt": size,
        "reference_baseline_to_image_pt": gap,
        "reference_image_bottom_padding_pt": padding,
        "positions": [{"text": label, "center_pt": x, "baseline_from_bottom_pt": y}
                      for label, (x, y) in zip(labels, anchors, strict=True)],
    }
