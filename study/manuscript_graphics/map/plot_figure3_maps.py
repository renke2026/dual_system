"""Plot the Nanjing simulation case on a shared georeferenced basemap."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mapbox_vector_tile
import matplotlib
matplotlib.use("Agg")
from matplotlib import patheffects
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as PlotPath
import matplotlib.pyplot as plt
import numpy as np
from pyproj import CRS, Transformer
import shapely
from shapely.geometry import Point, box, shape
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points

from plot_chapter4 import read_json, road_geometries, station_points


LAND = "#FCFCFA"
WATER = "#DCECF2"
WOOD = "#EAF0E8"
LOCAL_ROAD = "#D7DEDF"
MAJOR_ROAD = "#BECACE"
SIMULATED = "#74838E"
SUBSTATION = "#253746"
FEEDER = "#335A73"
FAST = "#AC5C39"
SLOW = "#2A8283"
INK = "#243745"
SECONDARY_INK = "#526472"
MAP_EDGE = "#D7DFE2"
WATER_LABEL = "#537687"
TILE_RADIUS = 20037508.342789244
MAJOR_ROAD_TYPES = {"motorway", "trunk", "primary"}
LOCAL_ROAD_TYPES = {"secondary", "tertiary", "minor"}


def parse_case(job):
    network = ET.parse(job["net_file"]).getroot()
    location = network.find("location").attrib
    projection = CRS.from_user_input(location["projParameter"])
    assert projection.to_epsg() == 32650
    offset = np.fromstring(location["netOffset"], sep=",")
    project = Transformer.from_crs(4326, projection, always_xy=True)

    road = road_geometries(Path(job["net_file"]))
    assert len(road) == 150
    stations = ET.parse(job["station_file"]).getroot()
    fast = station_points(stations, road, "fcs")
    slow = station_points(stations, road, "scs")
    assert fast.shape == (2, 10) and slow.shape == (2, 130)

    network_grid = ET.parse(job["grid_file"]).getroot()
    bus_nodes = network_grid.findall("bus")
    lon = [float(bus.get("Lon")) for bus in bus_nodes]
    lat = [float(bus.get("Lat")) for bus in bus_nodes]
    x, y = project.transform(lon, lat)
    bus_coordinates = (np.column_stack((x, y)) + offset) / 1000
    buses = {bus.get("ID"): point for bus, point in zip(bus_nodes, bus_coordinates)}
    branches = [(branch.get("From"), branch.get("To")) for branch in network_grid.findall("line")]
    fast_buses = {station.get("bus") for station in stations.findall("fcs")}
    assert len(buses) == 33 and len(branches) == 32
    assert len(fast_buses) == 9 and fast_buses <= buses.keys()
    assert network_grid.find("bus[@ID='b1']").get("V") == "1.0"

    geometry = np.concatenate([*road.values(), bus_coordinates, fast.T, slow.T])
    bound_min, bound_max = geometry.min(axis=0) - 1.55, geometry.max(axis=0) + 1.55
    return road, fast, slow, buses, branches, fast_buses, projection, offset, bound_min, bound_max


def parts(geometry, kind):
    if geometry.geom_type == kind and not geometry.is_empty:
        yield geometry
    elif hasattr(geometry, "geoms"):
        for item in geometry.geoms:
            yield from parts(item, kind)


def local_coordinates(array, x, y, zoom, extent, project, offset):
    tile_size = 2 * TILE_RADIUS / 2**zoom
    mercator_x = (x + array[:, 0] / extent) * tile_size - TILE_RADIUS
    mercator_y = TILE_RADIUS - (y + array[:, 1] / extent) * tile_size
    x_m, y_m = project.transform(mercator_x, mercator_y)
    return (np.column_stack((x_m, y_m)) + offset) / 1000


def load_basemap(tile_dir, projection, offset, box_min, box_max):
    source = read_json(tile_dir / "source.json")
    project = Transformer.from_crs(3857, projection, always_xy=True)
    limits = box(*box_min, *box_max)
    roads = {"major": [], "local": []}
    water, woods, river = [], [], []
    for tile in source["tiles"]:
        data = (tile_dir / tile["file"]).read_bytes()
        assert sha256(data).hexdigest() == tile["sha256"]
        layers = mapbox_vector_tile.decode(data, default_options={"y_coord_down": True})
        for name in ("water", "landcover", "transportation", "waterway"):
            if name not in layers:
                continue
            layer = layers[name]
            extent = layer["extent"]
            tile_bound = box(0, 0, extent, extent)

            def transform(coords):
                return local_coordinates(coords, tile["x"], tile["y"], tile["z"], extent, project, offset)

            for feature in layer["features"]:
                attrs = feature["properties"]
                kind = attrs.get("class")
                if name == "water" and kind not in {"river", "lake", "pond"}:
                    continue
                if name == "landcover" and kind != "wood":
                    continue
                if name == "transportation" and kind not in MAJOR_ROAD_TYPES | LOCAL_ROAD_TYPES:
                    continue
                if name == "waterway" and attrs.get("name:en", attrs.get("name_en")) != "Yangtze River":
                    continue
                geometry = shape(feature["geometry"])
                if not geometry.is_valid:
                    geometry = shapely.make_valid(geometry)
                fragment = geometry.intersection(tile_bound)
                if fragment.is_empty:
                    continue
                fragment = shapely.transform(fragment, transform).intersection(limits)
                if name == "water":
                    water.extend(p for p in parts(fragment, "Polygon") if p.area >= 0.014)
                elif name == "landcover":
                    woods.extend(p for p in parts(fragment, "Polygon") if p.area >= 0.085)
                elif name == "waterway":
                    river.extend(parts(fragment, "LineString"))
                else:
                    key = "major" if kind in MAJOR_ROAD_TYPES else "local"
                    roads[key].extend(np.asarray(line.coords) for line in parts(fragment, "LineString"))

    water = list(parts(shapely.union_all(water, grid_size=0.002), "Polygon"))
    assert roads["major"] and roads["local"] and water and river
    return roads, water, woods, river


def fill_paths(poly_list):
    paths = []
    for polygon in poly_list:
        polygon = orient(polygon, sign=1)
        rings = [polygon.exterior, *polygon.interiors]
        paths.append(PathPatch(PlotPath.make_compound_path(*[
            PlotPath(np.asarray(ring.coords), closed=True) for ring in rings
        ])))
    return paths


def draw_base(ax, background, box_min, box_max):
    roads, water, woods, _ = background
    ax.set_facecolor(LAND)
    ax.set_rasterization_zorder(1.1)
    ax.add_collection(PatchCollection(fill_paths(woods), facecolor=WOOD, edgecolor="none", zorder=0.5))
    ax.add_collection(PatchCollection(fill_paths(water), facecolor=WATER, edgecolor="none", zorder=0.6))
    ax.add_collection(LineCollection(roads["local"], colors=LOCAL_ROAD, linewidths=0.30,
                                     capstyle="round", zorder=0.8))
    ax.add_collection(LineCollection(roads["major"], colors=MAJOR_ROAD, linewidths=0.52,
                                     capstyle="round", zorder=0.9))
    ax.set(xlim=(box_min[0], box_max[0]), ylim=(box_min[1], box_max[1]),
           xticks=[], yticks=[], aspect="equal")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(MAP_EDGE)
        spine.set_linewidth(0.55)


def draw_river_name(ax, segments, location):
    line = min(segments, key=lambda part: part.distance(Point(*location)))
    _, on_river = nearest_points(Point(*location), line)
    distance = line.project(on_river)
    a, b = line.interpolate(max(0, distance - 0.7)), line.interpolate(min(line.length, distance + 0.7))
    angle = float(np.degrees(np.arctan2(b.y - a.y, b.x - a.x)))
    if angle < -90 or angle > 90:
        angle = (angle + 180) % 360
        angle = angle - 360 if angle > 180 else angle
    ax.text(on_river.x, on_river.y, "Yangtze River", color=WATER_LABEL, fontsize=6.5,
            fontstyle="italic", ha="center", va="center", rotation=angle, rotation_mode="anchor",
            zorder=1.5)


def draw_road_case(ax, roads, fast, slow):
    lines = LineCollection(roads.values(), colors=SIMULATED, linewidths=0.79, zorder=2,
                           capstyle="round", joinstyle="round")
    lines.set_path_effects([patheffects.Stroke(linewidth=1.42, foreground=LAND), patheffects.Normal()])
    ax.add_collection(lines)
    ax.scatter(*slow, s=9, marker="s", c=SLOW, edgecolors="white", linewidths=0.36, zorder=3)
    ax.scatter(*fast, s=26, marker="o", c=FAST, edgecolors="white", linewidths=0.70, zorder=4)


def draw_feeder_case(ax, buses, branches, fast_buses):
    lines = LineCollection([(buses[a], buses[b]) for a, b in branches],
                           colors=FEEDER, linewidths=1.13, capstyle="round", zorder=2)
    lines.set_path_effects([patheffects.Stroke(linewidth=1.95, foreground=LAND), patheffects.Normal()])
    ax.add_collection(lines)
    normal = [point for name, point in buses.items() if name != "b1" and name not in fast_buses]
    ax.scatter(*zip(*normal), s=15, c=FEEDER, edgecolors="white", linewidths=0.53, zorder=3)
    ax.scatter(*zip(*(buses[bus] for bus in sorted(fast_buses))), s=24, c=FAST,
               edgecolors="white", linewidths=0.60, zorder=4)
    ax.scatter(*buses["b1"], s=30, marker="s", c=SUBSTATION,
               edgecolors="white", linewidths=0.62, zorder=4)


def draw_navigation(fig, left, footer, scale_width, height, width):
    x0, x1 = left / width, (left + scale_width) / width
    y = footer / height
    fig.add_artist(Line2D((x0, x1), (y, y), transform=fig.transFigure, color=INK,
                          linewidth=0.80, solid_capstyle="butt"))
    for x in (x0, x1):
        fig.add_artist(Line2D((x, x), (y - 0.017 / height, y + 0.017 / height),
                              transform=fig.transFigure, color=INK, linewidth=0.80))
    fig.text(x1 + 0.050 / width, y, "5 km", fontsize=6.5, color=INK, va="center")
    fig.text(x1 + 0.40 / width, y, "\u2191 N", fontsize=6.5, color=INK, va="center")

def key_marker(color, marker, label, size):
    return Line2D([], [], marker=marker, markersize=size, markerfacecolor=color,
                  markeredgecolor="white", markeredgewidth=0.4, lw=0, label=label)


def plot(job_path, tiles, stem, qa, audit_scripts):
    sys.path.insert(0, str(audit_scripts))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    case = parse_case(read_json(job_path)[0])
    roads, fast, slow, buses, branches, fast_buses, projection, offset, box_min, box_max = case
    base = load_basemap(tiles, projection, offset, box_min, box_max)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 10.4,
        "legend.fontsize": 7.05,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": INK,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })

    width = 7.15
    gap, left, right = 0.15, 0.15, 0.15
    map_width = (width - left - right - gap) / 2
    map_height = map_width * (box_max[1] - box_min[1]) / (box_max[0] - box_min[0])
    height = map_height + 0.73
    assert 3.1 < height < 4.0
    fig = plt.figure(figsize=(7.15, height))
    grid = fig.add_gridspec(1, 2, left=left / width, right=1 - right / width,
                           bottom=0.43 / height, top=1 - 0.30 / height, wspace=gap / map_width)
    traffic, power = [fig.add_subplot(grid[0, i]) for i in range(2)]
    for ax, title in ((traffic, "a   Road network and charging sites"),
                      (power, "b   Distribution test feeder")):
        draw_base(ax, base, box_min, box_max)
        ax.set_title(title, loc="left", fontweight="bold", pad=6)
        draw_river_name(ax, base[3], (33.4, 27.0))
    draw_road_case(traffic, roads, fast, slow)
    draw_feeder_case(power, buses, branches, fast_buses)
    draw_navigation(fig, left, 0.152, 5 * map_width / (box_max[0] - box_min[0]), height, width)

    legend_kw = {"loc": "upper left", "bbox_to_anchor": (0, -0.025), "borderaxespad": 0,
                 "handletextpad": 0.45, "handlelength": 1.35, "columnspacing": 1.05}
    traffic.legend(handles=[
        Line2D([], [], color=SIMULATED, lw=0.95, label="Simulated links"),
        key_marker(FAST, "o", "Fast charging (10)", 5.0),
        key_marker(SLOW, "s", "Slow charging (130)", 4.3),
    ], ncols=3, **legend_kw)
    power.legend(handles=[
        Line2D([], [], color=FEEDER, lw=1.13, label="Feeder branch"),
        key_marker(FEEDER, "o", "Bus", 4.3),
        key_marker(FAST, "o", "Fast-charge bus", 5.0),
        key_marker(SUBSTATION, "s", "Source bus", 4.5),
    ], ncols=4, **legend_kw)


    fig.text(1 - right / width, 0.107 / height,
             "Basemap: OpenFreeMap | \u00a9 OpenMapTiles | \u00a9 OpenStreetMap contributors",
             fontsize=6.0, color=SECONDARY_INK, va="bottom", ha="right")

    require_matplotlib_panel_alignment(fig, axes=[traffic, power], panel_ids=["a", "b"],
                                       strict=True, json_out=qa / "figure3_geo.alignment.json")
    fig.savefig(stem.with_suffix(".pdf"), dpi=600)
    fig.savefig(stem.with_suffix(".png"), dpi=420)
    fig.savefig(qa / "figure3_geo.svg")
    fig.savefig(qa / "figure3_geo.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    summary = {"traffic_links": len(roads), "public_fast_sites": fast.shape[1],
               "slow_sites": slow.shape[1], "buses": len(buses), "branches": len(branches),
               "fast_site_buses": len(fast_buses), "extent_local_km": [box_min.tolist(), box_max.tolist()],
               "utm_epsg": projection.to_epsg(), "osm_tiles": "nanjing_map_tiles_z12/source.json",
               "basemap_major_paths": len(base[0]["major"]), "basemap_local_paths": len(base[0]["local"])}
    (qa / "figure3_geo.map_provenance.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("tiles", type=Path)
    parser.add_argument("stem", type=Path)
    parser.add_argument("qa", type=Path)
    parser.add_argument("audit_scripts", type=Path)
    args = parser.parse_args()
    plot(args.job, args.tiles, args.stem, args.qa, args.audit_scripts)


