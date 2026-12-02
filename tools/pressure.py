"""Repeat the one-hour source-voltage interventions using the original AC check and controller."""
import sys
import pandas as pd
from evidence import CASE, ROOT, read, require

def run(e):
    sys.path.insert(0,str(ROOT/"study"/CASE/"appendix_cd"))
    import stress_feeder as study

    def baseline(seed):
        name=e.manifest(f"main-seed{seed}")
        path=e.path(name)
        m=read(path)
        require(m["runtime"]["seed"]==seed and m["completed_steps"]==1440 and m["decision_population"]["policies"]["full"]==320,
                "Different reference workday")
        for field in ("grid_file","station_file"):
            item=m["inputs"][field]
            item["path"]=str(e.input(item))
        for filename in ("grid_intervals.csv","grid_bus_intervals.csv"):
            e.run_file(name,filename)
        return path,m

    study.HERE=e.work/"pressure"
    study.HERE.mkdir(parents=True,exist_ok=True)
    study.baseline=baseline
    study.main()
    for name in ("table_c2_by_seed.csv","table_c2_intervals.csv","table_c2_near_threshold.csv"):
        actual=pd.read_csv(study.HERE/"results"/name)
        expected=pd.read_csv(e.path(CASE+"appendix_cd/results/"+name))
        pd.testing.assert_frame_equal(actual,expected,rtol=1e-7,atol=1e-7)
    print("Replayed all five feeder traces. Interval and scenario outputs match.")
