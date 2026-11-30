"""LF16 native paired run: exact source except isolated irrigation allocation candidate."""
import os,json
from pathlib import Path
import numpy as np
import pytest
from lisflood.hydrological_modules.waterabstraction import waterabstraction
from lisflood.Lisflood_dynamic import LisfloodModel_dyn
from lisflood.global_modules.settings import LisSettings

mode=os.environ["MODE"]
case=os.environ["CASE"]
out=Path(os.environ["RESULT_DIR"])
out.mkdir(parents=True,exist_ok=True)
eps=1e-7
stats={"mode":mode,"case":case,"steps":0,"eligible":0,"positive_supply":0,"excess_count":0,"zero_supply_excess_count":0,"negative_ta_count":0,"oracle_mismatch_count":0,"max_excess_mm":0.,"excess_m3":0.,"zero_supply_excess_m3":0.,"max_oracle_mm":0.}
series={};meta={}
def arr(x): return np.asarray(x,dtype=np.float64)
def push(k,x):
    x=arr(x)
    assert np.isfinite(x).all(),k
    series.setdefault(k,[]).append(x.copy())
orig_irr=waterabstraction.dynamic
orig_dyn=LisfloodModel_dyn.dynamic
def observed_irr(self):
    v=self.var
    if not LisSettings.instance().options["wateruse"]:
        return orig_irr(self)
    assert not LisSettings.instance().options["cropsEPIC"]
    i=v.vegetation.index("Irrigated_prescribed")
    frac=arr(v.SoilFraction)[i].copy();active=frac>0
    a=arr(v.W1a)[i].copy();b=arr(v.W1b)[i].copy()
    fa=arr(v.WFilla).copy();fb=arr(v.WFillb).copy()
    orig_irr(self)
    supply=np.divide(arr(v.abstraction_SwGw_actual_irrigation_M3)*arr(v.M3toMM),frac,out=np.zeros_like(frac),where=active)
    aa=arr(v.W1a)[i];bb=arr(v.W1b)[i]
    da=aa-a;db=bb-b
    # Independent sequential allocation: fill positive deficit of A only, then B.
    want_a=np.minimum(supply,np.maximum(fa-a,0))
    want_b=np.minimum(supply-want_a,np.maximum(fb-b,0))
    discrepancy=np.maximum(np.abs(da-want_a),np.abs(db-want_b))
    excess=np.maximum(da+db-supply,0)
    bad=active&(excess>eps);zero=bad&(supply<=eps)
    scale=frac*arr(v.MMtoM3)
    stats["eligible"]+=int(active.sum())
    stats["positive_supply"]+=int((active&(supply>eps)).sum())
    stats["excess_count"]+=int(bad.sum())
    stats["zero_supply_excess_count"]+=int(zero.sum())
    stats["negative_ta_count"]+=int((active&(arr(v.Ta)[i]<-eps)).sum())
    stats["oracle_mismatch_count"]+=int((active&(discrepancy>eps)).sum())
    stats["max_excess_mm"]=max(stats["max_excess_mm"],float(excess[active].max(initial=0)))
    stats["max_oracle_mm"]=max(stats["max_oracle_mm"],float(discrepancy[active].max(initial=0)))
    stats["excess_m3"]+=float((excess[bad]*scale[bad]).sum())
    stats["zero_supply_excess_m3"]+=float((excess[zero]*scale[zero]).sum())
    push("irrigated_root_mm",np.where(active,aa+bb,0))
    push("irrigation_excess_mm",np.where(active,excess,0))
    push("irrigation_actual_m3",v.abstraction_SwGw_actual_irrigation_M3)
    push("irrigation_required_m3",v.abstraction_required_irrigation_M3)
    push("irrigated_ta_mm",np.where(active,arr(v.Ta)[i],0))
def observed_dyn(self):
    orig_dyn(self)
    v=self
    if not meta:
        frac=arr(v.SoilFraction)
        i=v.vegetation.index("Irrigated_prescribed")
        meta.update(dt_sec=float(v.DtSec),area_m2=arr(v.PixelArea),irr_fraction=frac[i].copy(),
                    outlets=np.flatnonzero(arr(v.AtLastPointC)==1),dates=[])
    meta["dates"].append(str(v.CalendarDate))
    frac=arr(v.SoilFraction)
    push("root_mm",np.sum((arr(v.W1a)+arr(v.W1b))*frac,axis=0))
    push("soil_total_mm",np.sum((arr(v.W1a)+arr(v.W1b)+arr(v.W2))*frac,axis=0))
    push("soil_to_gw_mm",np.sum(arr(v.SeepSubToGW)*frac,axis=0))
    push("gw_recharge_mm",v.GwPercUZLZPixel)
    push("lz_mm",v.LZ)
    push("surface_runoff_mm",v.SurfaceRunoff)
    push("total_runoff_mm",v.TotalRunoff)
    push("q_m3s",v.ChanQAvg)
    push("ta_mm",v.TaWB)
    stats["steps"]+=1
waterabstraction.dynamic=observed_irr
LisfloodModel_dyn.dynamic=observed_dyn
if case=="latlon":
    from tests.test_latlon import TestLatLonShort
    test="tests/test_latlon.py::TestLatLonShort::test_lat_lon_short"
    # Candidate negative control should still pass the original reference.
else:
    from tests.test_results import TestCatch
    test="tests/test_results.py::TestCatch::test_output_"+("6h" if case=="etrs6h" else "daily")
    if mode=="candidate":
        # Old reference embodies baseline behavior. Do not relabel it as a candidate oracle.
        TestCatch.compare_reference=lambda *args,**kwargs: None
code=pytest.main(["-q","-s",test])
stats["pytest_exit"]=int(code)
print("LF16_INVARIANTS",json.dumps(stats,sort_keys=True),flush=True)
(out/(mode+".json")).write_text(json.dumps(stats,indent=2))
assert code==0 and stats["steps"]>0 and stats["eligible"]>0
assert all(len(v)==stats["steps"] for v in series.values()),{k:len(v) for k,v in series.items()}
np.savez_compressed(out/(mode+".npz"),**{k:np.stack(v) for k,v in series.items()},area_m2=meta["area_m2"],irr_fraction=meta["irr_fraction"],outlets=meta["outlets"],dates=np.asarray(meta["dates"]),dt_sec=np.asarray(meta["dt_sec"]))
if mode=="candidate":
    assert stats["excess_count"]==stats["oracle_mismatch_count"]==stats["zero_supply_excess_count"]==0,stats
elif case!="latlon":
    assert stats["excess_count"]>0 and stats["oracle_mismatch_count"]>0,stats
