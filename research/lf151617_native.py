"""LF15–17: native model instrumentation; run only in GC."""
import os,json
import numpy as np
import pytest
from lisflood.hydrological_modules.soilloop import soilloop
from lisflood.hydrological_modules.waterabstraction import waterabstraction
from lisflood.global_modules.settings import LisSettings

eps=1e-7
stats={"soil":{},"irrigation":{},"cases":[]}
def a(v): return np.asarray(v)
def add(group,name,value): group[name]=group.get(name,0)+value
def maxv(group,name,value): group[name]=max(group.get(name,0),value)
def record(group,key,delta,mask,weights=None):
    valid=mask&np.isfinite(delta)
    bad=valid&(np.abs(delta)>eps)
    add(group,key+"_eligible",int(valid.sum()))
    add(group,key+"_count",int(bad.sum()))
    maxv(group,key+"_max",float(np.max(np.abs(delta[valid]))) if valid.any() else 0)
    add(group,key+"_signed_sum",float(delta[valid].sum()))
    if weights is not None:
        add(group,key+"_weighted_sum",float((delta[valid]*weights[valid]).sum()))
    return bad
def irr_idx(v): return v.vegetation.index("Irrigated_prescribed")
def water_on(): return LisSettings.instance().options["wateruse"]
soil_original=soilloop.dynamic_soil
canopy_original=soilloop.dynamic_canopy
irr_original=waterabstraction.dynamic
def canopy(self):
    v=self.var
    on=water_on()
    if on:
        i=irr_idx(v);before=a(v.W1a)[i].copy()+a(v.W1b)[i].copy()
    canopy_original(self)
    if on:
        self.var._lf17_debit=before-a(v.W1a)[i]-a(v.W1b)[i]
        self.var._lf17_canopy_ta=a(v.Ta)[i].copy()
def soil(self):
    v=self.var;g=stats["soil"];idx=self.index_landuse_all
    frac=a(v.SoilFraction);active=frac>0
    before=[a(getattr(v,k)).copy() for k in ("W1a","W1b","W2")]
    res=[a(getattr(v,k))[idx] for k in ("WRes1a","WRes1b","WRes2")]
    sat=[a(getattr(v,k))[idx] for k in ("WS1a","WS1b","WS2")]
    initial_legal=active.copy()
    for b,lo,hi in zip(before,res,sat): initial_legal &= (b>=lo-eps)&(b<=hi+eps)
    soil_original(self)
    add(g,"steps",1);add(g,"active_veg_cell_steps",int(active.sum()))
    add(g,"legal_input_steps",int(initial_legal.sum()))
    g["courant"]=float(v.CourantCrit)
    for k,lo,hi in zip(("W1a","W1b","W2"),res,sat):
        arr=a(getattr(v,k)); deficit=np.maximum(lo-arr,0);excess=np.maximum(arr-hi,0)
        bad=record(g,k+"_below_residual",deficit,initial_legal,frac)
        record(g,k+"_above_saturation",excess,initial_legal,frac)
        if bad.any() and len(stats["cases"])<12:
            veg,pix=np.argwhere(bad)[0]
            stats["cases"].append({"kind":"LF15","layer":k,"vegetation":str(v.vegetation[veg]),"pixel":int(pix),"dt_days":float(v.DtDay),"before": [float(z[veg,pix]) for z in before],"residual":[float(z[veg,pix]) for z in res],"saturation":[float(z[veg,pix]) for z in sat],"after":[float(a(getattr(v,name))[veg,pix]) for name in ("W1a","W1b","W2")],"rain":float(v.Rain[pix]),"seep":[float(a(getattr(v,name))[veg,pix]) for name in ("SeepTopToSubA","SeepTopToSubB","SeepSubToGW")]})
    # Independent column water ledger, all valid inputs; runoff is available minus infiltration.
    change=sum(a(getattr(v,k)) for k in ("W1a","W1b","W2"))-sum(before)
    expected=a(v.Infiltration)-a(v.ESAct)-a(v.SeepSubToGW)
    record(g,"soil_water_ledger",change-expected,initial_legal,frac)
def irrigation(self):
    v=self.var
    if not water_on(): return irr_original(self)
    if LisSettings.instance().options["cropsEPIC"]: return irr_original(self)
    i=irr_idx(v);g=stats["irrigation"]
    frac=a(v.SoilFraction)[i].copy();active=frac>0
    olda=a(v.W1a)[i].copy();oldb=a(v.W1b)[i].copy()
    ta0=a(v.Ta)[i].copy();debit=v._lf17_debit.copy()
    fill_a=a(v.WFilla).copy();fill_b=a(v.WFillb).copy()
    irr_original(self)
    supply=np.divide(a(v.abstraction_SwGw_actual_irrigation_M3)*a(v.M3toMM),frac,out=np.zeros_like(frac,dtype=float),where=active)
    increase=a(v.W1a)[i]+a(v.W1b)[i]-olda-oldb
    ta=a(v.Ta)[i].copy()
    add(g,"steps",1);add(g,"active_veg_cell_steps",int(active.sum()))
    add(g,"positive_supply_steps",int((active&(supply>eps)).sum()))
    add(g,"wet_top_dry_middle_steps",int((active&(olda>fill_a+eps)&(oldb<fill_b-eps)).sum()))
    over=np.maximum(increase-supply,0)
    bad=record(g,"LF16_excess_storage",over,active,frac)
    record(g,"LF16_excess_storage_zero_supply",over,active&(supply<=eps),frac)
    record(g,"LF16_negative_final_ta",np.maximum(-ta,0),active,frac)
    # Irrigation addition is supply minus increment; remove it to recover overwritten base transpiration.
    recalc=ta-supply+increase
    record(g,"LF17_canopy_debit_vs_report",ta0-debit,active,frac)
    record(g,"LF17_base_ta_overwrite",recalc-debit,active,frac)
    record(g,"LF17_base_ta_overwrite_without_LF16",recalc-debit,active&~bad,frac)
    record(g,"LF17_base_ta_overwrite_zero_supply",recalc-debit,active&(supply<=eps)&~bad,frac)
    record(g,"LF17_frozen_recalc",recalc,active&a(v.isFrozenSoil),frac)
    if bad.any() and len(stats["cases"])<12:
        p=int(np.flatnonzero(bad)[0])
        stats["cases"].append({"kind":"LF16","pixel":p,"supply":float(supply[p]),"increase":float(increase[p]),"old_a":float(olda[p]),"old_b":float(oldb[p]),"fill_a":float(fill_a[p]),"fill_b":float(fill_b[p]),"ta":float(ta[p]),"fraction":float(frac[p])})
soilloop.dynamic_canopy=canopy
soilloop.dynamic_soil=soil
waterabstraction.dynamic=irrigation
try:
    code=pytest.main(["-q","-s",os.environ["TEST_CASE"]])
finally:
    print("LF151617_NATIVE",json.dumps(stats,sort_keys=True),flush=True)
    with open(os.environ["RESULT"],"w") as f: json.dump(stats,f,indent=2)
raise SystemExit(code)
