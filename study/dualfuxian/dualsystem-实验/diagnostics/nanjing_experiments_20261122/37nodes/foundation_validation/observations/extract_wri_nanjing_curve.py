"""Read the Nanjing series from the vector paths of WRI Figure 11."""

import argparse
import ctypes
from hashlib import sha256
import json
from pathlib import Path

import pypdfium2 as pdfium
from pypdfium2 import raw


SOURCE = "https://doi.org/10.46830/wrirpt.19.00061"
NANJING_STROKE = (224, 186, 59, 255)


def stroke(obj):
    components = [ctypes.c_uint() for _ in range(4)]
    raw.FPDFPageObj_GetStrokeColor(obj.raw, *(ctypes.byref(value) for value in components))
    return tuple(value.value for value in components)


def vertices(obj):
    matrix = obj.get_matrix()
    result = []
    for index in range(raw.FPDFPath_CountSegments(obj.raw)):
        segment = raw.FPDFPath_GetPathSegment(obj.raw, index)
        x, y = ctypes.c_float(), ctypes.c_float()
        if not raw.FPDFPathSegment_GetPoint(segment, ctypes.byref(x), ctypes.byref(y)):
            raise ValueError("The PDF path has an unreadable point")
        result.append((matrix.a * x.value + matrix.c * y.value + matrix.e,
                       matrix.b * x.value + matrix.d * y.value + matrix.f))
    return result


def read_curve(pdf):
    document = pdfium.PdfDocument(str(pdf))
    try:
        paths = list(document[36].get_objects(filter=(raw.FPDF_PAGEOBJ_PATH,)))
        curve, = [obj for obj in paths if raw.FPDFPath_CountSegments(obj.raw) == 24
                  and 350 < obj.get_bounds()[1] < 465 and stroke(obj) == NANJING_STROKE]
        grid, = [obj for obj in paths if raw.FPDFPath_CountSegments(obj.raw) == 20
                 and 350 < obj.get_bounds()[1] < 360 and obj.get_bounds()[3] > 465]
        axis, = [obj for obj in paths if raw.FPDFPath_CountSegments(obj.raw) == 2
                 and 351 < obj.get_bounds()[1] < 352 and obj.get_bounds()[2] - obj.get_bounds()[0] > 450]
        zero = vertices(axis)[0][1]
        top = max(y for _, y in vertices(grid))
        points = vertices(curve)
        spacing = (points[-1][0] - points[0][0]) / 23
        if spacing <= 0 or any(abs(x - points[0][0] - h * spacing) > 0.05 * spacing
                               for h, (x, _) in enumerate(points)):
            raise ValueError("The curve does not cover the 24 hourly bins")
        shares = [9 * (y - zero) / (top - zero) for _, y in points]
        if min(shares) < 0 or abs(sum(shares) - 100) > 1:
            raise ValueError(f"The recovered curve is not a percent distribution: {sum(shares):.2f}")
    finally:
        document.close()
    return {
        "source": SOURCE,
        "pdf_sha256": sha256(pdf.read_bytes()).hexdigest(),
        "figure": "Figure 11 on printed page 35",
        "observed_year": 2018,
        "scope": "Nanjing private PEV charging starts, all charging modes combined, daily-average shares",
        "method": "The Nanjing legend color and 24 line vertices were checked against Figure 11. The vertical axes at 0% and 9% give the percent scale.",
        "percent_by_hour": [round(value, 3) for value in shares],
        "peak_hour": max(range(24), key=shares.__getitem__),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = read_curve(args.pdf)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
