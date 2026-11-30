"""Compare full trajectories on identical dates and pixels; no causal claim beyond fixture."""
import os,json
from pathlib import Path
import numpy as np
p=Path(os.environ["RESULT_DIR"])
a=np.load(p/"baseline.npz");b=np.load(p/"candidate.npz")
for k in ("area_m2","irr_fraction","outlets","dates","dt_sec"):
    np.testing.assert_array_equal(a[k],b[k])
area=a["area_m2"];frac=a["irr_fraction"];outlets=a["outlets"];dates=a["dates"];dt=float(a["dt_sec"])
report={"case":os.environ["CASE"],"steps":len(dates),"area_m2":float(area.sum()),"irrigated_area_m2":float((area*frac).sum()),"baseline":json.loads((p/"baseline.json").read_text()),"candidate":json.loads((p/"candidate.json").read_text()),"fields":{},"outlets":[]}
fields=[k for k in a.files if k not in ("area_m2","irr_fraction","outlets","dates","dt_sec")]
for k in fields:
    x=a[k];y=b[k];d=y-x
    assert np.isfinite(d).all() and x.shape==y.shape
    e={"changed_cell_steps":int((np.abs(d)>1e-7).sum()),"changed_pixels":int(np.any(np.abs(d)>1e-7,axis=0).sum()),"max_abs":float(np.abs(d).max()),"mean_abs":float(np.abs(d).mean())}
    if k.endswith("_mm"):
        weights=area*frac if k.startswith("irrigated_") or k=="irrigation_excess_mm" else area
        weighted=np.sum(d*weights,axis=1)/weights.sum()
        e.update(max_abs_area_mean_mm=float(np.abs(weighted).max()),final_area_mean_mm=float(weighted[-1]))
        if k in ("soil_to_gw_mm","gw_recharge_mm","surface_runoff_mm","total_runoff_mm","ta_mm","irrigated_ta_mm","irrigation_excess_mm"):
            v0=float(np.sum(x*weights)*.001);v1=float(np.sum(y*weights)*.001)
            e.update(baseline_m3=v0,candidate_m3=v1,delta_m3=v1-v0,delta_pct=100*(v1-v0)/v0 if abs(v0)>1e-12 else None)
    if k.endswith("_m3"):
        v0=float(x.sum());v1=float(y.sum());e.update(baseline_m3=v0,candidate_m3=v1,delta_m3=v1-v0,delta_pct=100*(v1-v0)/v0 if abs(v0)>1e-12 else None)
    report["fields"][k]=e
q0=a["q_m3s"];q1=b["q_m3s"]
for i in outlets:
    x=q0[:,i];y=q1[:,i];d=y-x;j=int(np.argmax(x));h=int(np.argmax(y))
    v0=float(x.sum()*dt);v1=float(y.sum()*dt)
    report["outlets"].append({"pixel":int(i),"baseline_peak":float(x[j]),"candidate_peak":float(y[h]),"peak_delta_m3s":float(y[h]-x[j]),"peak_delta_pct":100*float(y[h]-x[j])/float(x[j]) if x[j]>0 else None,"baseline_peak_date":str(dates[j]),"candidate_peak_date":str(dates[h]),"peak_time_delta_hours":(h-j)*dt/3600,"max_abs_delta_m3s":float(np.abs(d).max()),"volume_baseline_m3":v0,"volume_candidate_m3":v1,"volume_delta_pct":100*(v1-v0)/v0 if v0>0 else None})
if len(outlets):
    x=q0[:,outlets].sum(axis=1);y=q1[:,outlets].sum(axis=1)
    v0=float(x.sum()*dt);v1=float(y.sum()*dt)
    report["total_outlet"]={"baseline_volume_m3":v0,"candidate_volume_m3":v1,"volume_delta_pct":100*(v1-v0)/v0 if v0>0 else None,"max_abs_q_delta_m3s":float(np.abs(y-x).max())}
    report["largest_outlet_changes"]=sorted(report["outlets"],key=lambda v:v["max_abs_delta_m3s"],reverse=True)[:5]
    report["largest_outlet_peak_pct_with_peak_ge_1"]=sorted([v for v in report["outlets"] if v["baseline_peak"]>=1],key=lambda v:abs(v["peak_delta_pct"]),reverse=True)[:5]
(p/"comparison.json").write_text(json.dumps(report,indent=2))
print("LF16_COMPARISON",json.dumps({k:v for k,v in report.items() if k!="outlets"},sort_keys=True),flush=True)
if os.environ["CASE"]=="latlon":
    assert all(e["max_abs"]<=1e-7 for e in report["fields"].values()),"negative control changed"
