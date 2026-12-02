"""Prepare an ordinary Nanjing public tariff or an optional price-conflict case."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from nanjing_observed_charging import BEIJING_SOURCE, PHYSICAL_SCREEN


def write_tariff(station, periods, electricity, service_fee):
    tariff = station.find("pbuy")
    if tariff is None:
        tariff = ET.SubElement(station, "pbuy")
    tariff.clear()
    for hour, period in periods:
        ET.SubElement(tariff, "item", btime=str(hour * 3600),
                      price=f"{electricity[period] + service_fee:.4f}")


def prepare_nanjing_public(stations_path, output, *, workplace=False):
    # May 2025 Jiangsu Grid proxy tariff, 1–10(20) kV industrial/commercial two-part service.
    electricity = {"peak": 1.0871, "flat": 0.6322, "valley": 0.2646}
    periods = ((0, "valley"), (8, "peak"), (11, "flat"), (17, "peak"), (22, "flat"))
    service_fee = 0.406  # Published fee for 69 State Grid Nanjing urban public fast-charge stations in 2019.
    tree = ET.parse(stations_path)
    fast_stations = tree.getroot().findall("fcs")
    if not fast_stations:
        raise ValueError("The ordinary public tariff requires fast-charging stations")
    for station in fast_stations:
        write_tariff(station, periods, electricity, service_fee)
    workplace_stations = []
    if workplace:
        workplace_stations = [station for station in tree.getroot().findall("scs")
                              if station.get("zone_type") == "Work"]
        for station in workplace_stations:
            write_tariff(station, periods, electricity, 0)
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree)
    tree.write(output, encoding="utf-8", xml_declaration=True)
    metadata = {
        "scope": "Representative retail scenario for independent public DC stations on a May 2025 Jiangsu tariff",
        "supply_assumption": "1–10(20) kV two-part grid service, with time-of-use enabled",
        "service_fee_scope": "Historical locally published operator fee used as a common scenario input",
        "electricity_cny_per_kwh": electricity,
        "service_fee_cny_per_kwh": service_fee,
        "retail_cny_per_kwh": {key: round(value + service_fee, 4) for key, value in electricity.items()},
        "period_starts_hour": dict(periods),
        "fast_stations": len(fast_stations),
        "sources": {
            "tou_periods": "https://fgw.nanjing.gov.cn/njsfzhggwyh/202405/t20240527_4675200.html",
            "electricity_rates": "https://www.jintan.gov.cn/html/czjt/2025/JFKEQAOD_0623/280982.html",
            "historical_nanjing_service_fee": "https://js.cri.cn/20190920/c39d2862-5496-b0aa-ba74-fa42947e78b7.html",
        },
        "station_input_sha256": sha256(stations_path.read_bytes()).hexdigest(),
        "station_output_sha256": sha256(output.read_bytes()).hexdigest(),
    }
    if workplace:
        metadata["workplace_charging"] = {
            "stations": len(workplace_stations),
            "scope": "Shared employer connectors at the host commercial electricity tariff, without a separate service fee in this scenario",
        }
    output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared the May 2025 Nanjing scenario tariff for {len(fast_stations)} fast-charging stations.")


def site_curves(orders_path):
    import duckdb

    with duckdb.connect() as db:
        db.from_parquet(str(orders_path)).create_view("orders")
        db.execute(f"""
            CREATE VIEW screened AS SELECT station_id, hour(charge_start_time) AS hour,
                   total_fee / total_elec_kwh AS price,
                   CASE WHEN equipment_classification = '直流设备' THEN 'fcs' ELSE 'scs' END AS type
            FROM orders
            WHERE station_id IS NOT NULL AND total_fee > 0 AND {PHYSICAL_SCREEN}
              AND ((equipment_classification = '直流设备' AND rated_gun_power_kw BETWEEN 60 AND 180)
                OR (equipment_classification = '交流设备' AND rated_gun_power_kw BETWEEN 3.5 AND 14))
        """)
        count = db.execute("SELECT count(*) FROM screened").fetchone()[0]
        rows = db.execute("""
            WITH eligible AS (
                SELECT type, station_id, median(price) AS typical
                FROM screened GROUP BY 1, 2 HAVING count(*) >= 24
            ), tiered AS (
                SELECT *, ntile(3) OVER (PARTITION BY type ORDER BY typical, station_id) AS tier
                FROM eligible
            ), hourly AS (
                SELECT type, station_id, hour, median(price) AS rate
                FROM screened GROUP BY 1, 2, 3
            ), reference AS (
                SELECT type, median(typical) AS baseline FROM eligible GROUP BY 1
            )
            SELECT e.type, e.tier, h.hour, median(h.rate) / any_value(r.baseline) AS rate,
                   count(*) AS observed_stations
            FROM tiered e JOIN hourly h USING (type, station_id) JOIN reference r USING (type)
            GROUP BY 1, 2, 3 ORDER BY 1, 2, 3
        """).fetchall()
    curves = {(tag, tier): {} for tag in ("fcs", "scs") for tier in (1, 2, 3)}
    for tag, tier, hour, rate, stations in rows:
        curves[tag, tier][hour] = {"factor": round(rate, 4), "observed_stations": stations}
    if any(set(hours) != set(range(24)) for hours in curves.values()):
        raise ValueError("Each station class and price tier must contain a full observed daily curve")
    return curves, count


def prepare(stations_path, orders_path, output, seed):
    curves, count = site_curves(orders_path)
    tree = ET.parse(stations_path)
    assignments = {}
    for tag in ("fcs", "scs"):
        stations = sorted(tree.getroot().findall(tag), key=lambda row:
                          sha256(f"{seed}/{row.attrib['name']}".encode()).digest())
        for index, station in enumerate(stations):
            tier = 1 + index % 3
            assignments[station.attrib["name"]] = tier
            tariff = station.find("pbuy")
            rate = float(tariff.findall("item")[0].attrib["price"])
            tariff.clear()
            for hour, record in curves[tag, tier].items():
                ET.SubElement(tariff, "item", btime=str(3600 * hour), price=f"{rate * record['factor']:.4f}")
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree)
    tree.write(output, encoding="utf-8", xml_declaration=True)
    with orders_path.open("rb") as stream:
        orders_hash = file_digest(stream, "sha256").hexdigest()
    metadata = {
        "source": BEIJING_SOURCE, "period": "July 2025 Beijing comparability scenario",
        "orders_sha256": orders_hash, "screened_orders": count, "seed": seed,
        "station_input_sha256": sha256(stations_path.read_bytes()).hexdigest(),
        "calibration": "Tertiles of station median paid tariff; hourly station medians normalized by class median",
        "placement": "Price tiers assigned to the V2Sim sites by seeded hash within charger type",
        "hourly_curves": {f"{tag}_{tier}": hourly for (tag, tier), hourly in curves.items()},
        "tier_by_station": assignments,
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(assignments)} site tariffs with {count:,} screened reference orders.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stations", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--orders", type=Path, help="Public order sample for the optional price-conflict case")
    source.add_argument("--nanjing-public", action="store_true", help="Ordinary public tariff for the May 2025 Nanjing case")
    parser.add_argument("--workplace", action="store_true",
                        help="Also assign the host commercial tariff to shared workplace connectors")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.workplace and not args.nanjing_public:
        parser.error("--workplace requires --nanjing-public")
    if args.nanjing_public:
        prepare_nanjing_public(args.stations, args.output, workplace=args.workplace)
    else:
        prepare(args.stations, args.orders, args.output, args.seed)


if __name__ == "__main__":
    main()
