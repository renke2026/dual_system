"""Cache the published vector basemap for the Nanjing figure."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import asinh, floor, pi, radians, tan
from pathlib import Path
import sys

import requests


def tile_index(lon, lat, zoom):
    n = 2**zoom
    return floor(n*(lon+180)/360), floor(n*(1-asinh(tan(radians(lat)))/pi)/2)


def main(destination):
    base = destination / "nanjing_map_tiles_z12"
    base.mkdir(exist_ok=True)
    metadata_url = "https://tiles.openfreemap.org/planet"
    response = requests.get(metadata_url, timeout=16)
    response.raise_for_status()
    metadata = response.json()
    assert metadata["maxzoom"] >= 12
    tile_template = metadata["tiles"][0]
    assert tile_template.startswith("https://tiles.openfreemap.org/planet/")
    west, south, east, north = (118.53, 31.89, 119.01, 32.25)
    zoom = 12
    x_min, y_min = tile_index(west, north, zoom)
    x_max, y_max = tile_index(east, south, zoom)
    indices = [(x, y) for x in range(x_min, x_max+1) for y in range(y_min, y_max+1)]
    print("Tile extent", x_min, x_max, y_min, y_max, "count", len(indices), flush=True)

    def fetch(index):
        x, y = index
        url = tile_template.format(z=zoom, x=x, y=y)
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        content = response.content
        assert content and "text/html" not in response.headers.get("Content-Type", "")
        tile_file = base / f"{zoom}-{x}-{y}.pbf"
        tile_file.write_bytes(content)
        return {"z": zoom, "x": x, "y": y, "file": tile_file.name, "sha256": sha256(content).hexdigest(),
                "bytes": len(content)}

    with ThreadPoolExecutor(6) as executor:
        tiles = list(executor.map(fetch, indices))
    source = {
        "source": metadata_url, "tile_url": tile_template, "query_extent_wgs84": [west, south, east, north],
        "attribution": metadata["attribution"], "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "tiles": tiles,
    }
    (base / "source.json").write_text(json.dumps(source, indent=2), encoding="utf-8")
    print("Loaded", len(tiles), "tiles;", sum(tile["bytes"] for tile in tiles), "bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
