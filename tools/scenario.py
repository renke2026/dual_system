"""Check the case and population in manuscript Tables 3a and 3b against the actual inputs."""
from collections import Counter
from xml.etree import ElementTree as ET
from evidence import ROOT, read, require, save_json

def run(e):
    reported = read(ROOT / "metadata/reported-values.json")
    run=read(e.path(e.manifest("main-seed42")))
    inputs={key:e.input(v) for key,v in run["inputs"].items()}
    road=ET.parse(inputs["net_file"])
    grid=ET.parse(inputs["grid_file"]).getroot()
    stations=ET.parse(inputs["station_file"]).getroot()
    junctions=Counter(x.get("type") for x in road.findall("junction"))
    speeds=run["scientific_settings"]["station"]
    time=run["scientific_settings"]["simulation"]
    require({int(x.get("slots")) for x in stations}=={speeds["default_slots"]}, "Station port counts differ")
    values=[junctions["traffic_light"],junctions["priority"],sum(not x.get("function") for x in road.findall("edge")),
            len(grid.findall("bus")),len(grid.findall("line")),float(grid.get("Sb").removesuffix("MVA")),
            float(grid.get("Ub").removesuffix("kV")),len(stations.findall("fcs")),len(stations.findall("scs")),
            speeds["default_slots"],speeds["fcs_max_power_kw"],speeds["scs_max_power_kw"],
            f"{time['start_hour']:02d}:00–{time['end_hour']:02d}:00",run["runtime"]["traffic_step_seconds"],time["step_minutes"]]
    case={}
    for (label, printed), value in zip(reported["3a"], values, strict=True):
        require(str(value)==printed if isinstance(value,str) else float(printed)==value,f"Table 3a: {label}")
        case[label]=value
    ev=read(inputs["agents_file"]); bg=read(inputs["npcs_file"])
    counts=Counter((v["profile"]["role_type"],"EV") for v in ev)
    counts.update((v["role_type"],v["powertrain"]) for v in bg)
    all_ids=[v["id"] for v in ev+bg]
    require(len(set(all_ids))==len(all_ids) and len(set(run["decision_population"]["selected_vehicle_ids"]))==320, "Duplicate vehicle IDs or unexpected policy cohort")
    rows=[]
    for role in ("COMMUTER", "GIG_WORKER", "Total"):
        categories=["CONVENTIONAL","EV","OTHER_NEV"]
        nums=[sum(n for (r,k),n in counts.items() if k==key and (role=="Total" or r==role)) for key in categories]
        total=sum(nums)
        printed=[f"{n:,} ({100*n/total:.1f}%)" for n in nums]+[f"{total:,}"]
        require(printed==reported["3b"][role],f"Table 3b: {role}")
        rows.append(dict(role=role,total=total,**dict(zip(categories,nums))))
    save_json(e.work/"results/scenario.json",dict(table3a=case,table3b=rows,assignment=run["decision_population"]["policies"]))
    print("Matched all 15 case parameters and 12 fleet cells in Tables 3a and 3b.")
