"""Prepare the pinned V2Sim high-resolution Nanjing network and station inputs."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile, copyfileobj
from xml.etree import ElementTree as ET


V2SIM_SOURCE = (
    "https://github.com/hesl-seu/v2sim/tree/"
    "befc45d8992300dc02cbbba6af1a6e91ca6d9277/cases/sumo_Nanjing"
)


def passenger_lane_lengths(edge):
    return [float(lane.attrib["length"]) for lane in edge.findall("lane")
            if (not lane.get("allow") or "passenger" in lane.get("allow").split())
            and "passenger" not in lane.get("disallow", "").split()]


def copy_tariff(source, target):
    tariff = source.find("pbuy")
    if tariff is None:
        raise ValueError(f"{source.attrib['name']}: no V2Sim purchase tariff")
    price = ET.SubElement(target, "pbuy")
    if tariff.get("type") == "const":
        ET.SubElement(price, "item", btime="0", price=tariff.attrib["value"])
    elif not tariff.attrib and list(tariff):
        for item in tariff.findall("item"):
            ET.SubElement(price, "item", btime=item.attrib["btime"], price=item.attrib["price"])
    else:
        raise ValueError(f"{source.attrib['name']}: unsupported V2Sim purchase tariff")


def prepare(source, output):
    network = source / "osm.net.xml.gz"
    feeder = source / "pdn.grid.xml"
    polygons = source / "osm.poly.xml.gz"
    station_files = {kind: source / f"std_Nanjing.{kind}.xml" for kind in ("fcs", "scs")}
    with gzip.open(network, "rb") as stream:
        road = ET.parse(stream).getroot()
    power = ET.parse(feeder).getroot()
    buses = {bus.attrib["ID"] for bus in power.findall("bus")}
    lines = power.findall("line")
    edges = {edge.attrib["id"]: passenger_lane_lengths(edge)
             for edge in road.findall("edge") if edge.get("function") != "internal"}
    combined = ET.Element("root")
    names, counts = set(), Counter()
    for kind, path in station_files.items():
        for row in ET.parse(path).getroot().findall(kind):
            name = row.attrib["name"]
            road_key = "edge" if kind == "fcs" else "bind"
            edge, bus = row.attrib[road_key], row.attrib["bus"]
            if name in names or not edges.get(edge) or bus not in buses:
                raise ValueError(f"{name}: duplicate, inaccessible or unmapped station")
            if "pos" in row.attrib and not 0 <= float(row.attrib["pos"]) <= max(edges[edge]):
                raise ValueError(f"{name}: station offset is outside its directed edge")
            attributes = {"name": name, "edge": edge, "bus": bus, "slots": row.attrib["slots"]}
            attributes.update({key: row.attrib[key] for key in ("x", "y", "pos") if key in row.attrib})
            station = ET.SubElement(combined, kind, attributes)
            copy_tariff(row, station)
            names.add(name)
            counts[kind] += 1
    if not all(counts[kind] for kind in station_files):
        raise ValueError("Complete Nanjing inputs must include fast and slow chargers")

    output.mkdir(parents=True, exist_ok=False)
    with gzip.open(network, "rb") as stream, (output / "nanjing.net.xml").open("wb") as target:
        copyfileobj(stream, target)
    copyfile(feeder, output / "nanjing.grid.xml")
    copyfile(polygons, output / "osm.poly.xml.gz")
    ET.indent(combined)
    ET.ElementTree(combined).write(output / "nanjing.cs.price.xml", encoding="utf-8", xml_declaration=True)
    metadata = {
        "source": V2SIM_SOURCE,
        "source_sha256": {
            file.name: sha256(file.read_bytes()).hexdigest()
            for file in (network, polygons, feeder, *station_files.values())
        },
        "bounds": road.find("location").attrib["origBoundary"],
        "non_internal_edge_count": len(edges),
        "passenger_edge_count": sum(bool(lengths) for lengths in edges.values()),
        "station_count": dict(counts),
        "bus_count": len(buses),
        "line_count": len(lines),
        "voltage_base": power.attrib["Ub"],
        "station_placement": "V2Sim directed edge and supplied station coordinates and offsets",
        "tariffs": "V2Sim engineering case tariffs",
    }
    (output / "network_preparation.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {sum(counts.values())} stations on {len(edges)} directed road edges "
          f"with {len(buses)} buses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == "__main__":
    main()
