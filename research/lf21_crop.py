"""LF-21: spatial cropping oracle, research-only. Execute on GitHub Actions."""
import ast
import json
import os
import sys
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from netCDF4 import Dataset

ROOT = Path(os.environ.get("UPSTREAM", "upstream")).resolve()
SRC = ROOT / "src/lisflood/global_modules/add1.py"
NATIVE = "--native" in sys.argv
REPORT = {"mode": "native" if NATIVE else "source-extracted", "grids": [], "windows": []}
source = SRC.read_text()
node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "mapattrNetCDF")
original = ast.get_source_segment(source, node)
candidate = original.replace("int(np.abs(maskattrs['x'] - x) / cell_x)", "int(round(np.abs(maskattrs['x'] - x) / cell_x))").replace("int(np.abs(maskattrs['y'] - y) / cell_y)", "int(round(np.abs(maskattrs['y'] - y) / cell_y))")
assert original != candidate and candidate.count("int(round(") == 2

class Attrs:
    current = None
    @classmethod
    def instance(cls):
        return cls.current

class Error(Exception):
    pass

if NATIVE:
    import pcraster as pcr
    from lisflood.global_modules import add1
    from lisflood.global_modules.settings import MaskAttrs
    baseline = add1.mapattrNetCDF
    namespace = dict(vars(add1))
else:
    namespace = {"np": np, "os": os, "MaskAttrs": Attrs,
                 "iterOpenNetcdf": lambda filename, msg, mode: Dataset(filename, mode),
                 "LisfloodError": Error,
                 "LisSettings": SimpleNamespace(instance=lambda: SimpleNamespace(binding={"MaskMap": "aligned subset"}))}
    exec(compile(original, str(SRC), "exec"), namespace)
    baseline = namespace["mapattrNetCDF"]
exec(compile(candidate, str(SRC), "exec"), namespace)
patched = namespace["mapattrNetCDF"]

def install_clone(west, north, cell, width, height):
    if NATIVE:
        pcr.setclone(height, width, float(cell), float(west), float(north))
        attrs = MaskAttrs(uuid.uuid4())
        return {k: attrs[k] for k in ("x","y","cell","col","row")}
    Attrs.current = {"x":float(west), "y":float(north), "cell":float(cell), "col":width, "row":height}
    return Attrs.current

def get_axes(path):
    with Dataset(path) as d:
        names = ("x","y") if "x" in d.variables else ("lon","lat")
        return np.sort(np.asarray(d[names[0]][:])), np.sort(np.asarray(d[names[1]][:]))[::-1]

def safe_call(fn, path):
    try:
        return list(fn(str(path)))
    except Exception as exc:
        return {"error": type(exc).__name__, "message": str(exc)}

def inspect_grid(label, path, origin_kind, real_field=False):
    x,y = get_axes(path)
    # independent contract: grid identity is coordinate index, not a truncated distance.
    cell = float((float(x[-1])-float(x[0]))/(len(x)-1))
    dx,dy = np.abs(x[1]-x[0]),np.abs(y[1]-y[0])
    # Match loadsetclone's west/north derived from a correctly aligned subset's centers.
    # Vectorized screening only; confirm chosen windows by calling the real function.
    xo = x.astype("float64") - cell/2
    yo = y.astype("float64") + cell/2
    bx = np.abs(xo-(float(x[0])-cell/2))/float(dx)
    by = np.abs(yo-(float(y[0])+cell/2))/float(dy)
    if abs(cell-float(dx)) > 1e-5 or abs(cell-float(dy)) > 1e-5:
        REPORT["grids"].append({"label":label,"kind":origin_kind,"shape":[len(y),len(x)],"cell":cell,"status":"spacing rejected by upstream tolerance"})
        return
    expected_x=np.arange(len(x)); expected_y=np.arange(len(y))
    badx=np.flatnonzero(bx.astype(int)!=expected_x); bady=np.flatnonzero(by.astype(int)!=expected_y)
    roundbadx=np.flatnonzero(np.rint(bx).astype(int)!=expected_x); roundbady=np.flatnonzero(np.rint(by).astype(int)!=expected_y)
    # A fixed grid-spacing estimate from endpoints is a separate experimental control, not a shipped fix.
    mean_dx=(float(x[-1])-float(x[0]))/(len(x)-1); mean_dy=(float(y[0])-float(y[-1]))/(len(y)-1)
    meanbadx=np.count_nonzero(np.rint(np.abs(xo-xo[0])/mean_dx).astype(int)!=expected_x)
    meanbady=np.count_nonzero(np.rint(np.abs(yo-yo[0])/mean_dy).astype(int)!=expected_y)
    report={"label":label,"kind":origin_kind,"shape":[len(y),len(x)],"dtype":[str(x.dtype),str(y.dtype)],"cell":cell,"first_dx":float(dx),"first_dy":float(dy),
            "x_bad":int(len(badx)),"x_total":len(x),"y_bad":int(len(bady)),"y_total":len(y),
            "round_x_bad":int(len(roundbadx)),"round_y_bad":int(len(roundbady)),"endpoint_round_x_bad":int(meanbadx),"endpoint_round_y_bad":int(meanbady)}
    REPORT["grids"].append(report)
    print("LF21_GRID",json.dumps(report),flush=True)
    # First, middle and final legal windows; chosen mismatches confirmed individually.
    def options(n,bad):
        v=[0,max(0,n//2-1),max(0,n-3)]
        v += [int(k) for k in bad if 0<k<=n-3][:3]
        return sorted(set(v))
    for iy in options(len(y),bady):
        for ix in options(len(x),badx):
            w=min(3,len(x)-ix); h=min(3,len(y)-iy)
            attrs=install_clone(xo[ix],yo[iy],cell,w,h)
            expect=[ix,ix+w,iy,iy+h]
            before=safe_call(baseline,path); after=safe_call(patched,path)
            entry={"label":label,"expect":expect,"baseline":before,"round_candidate":after,"clone":attrs}
            if real_field and before!=expect and isinstance(before,list):
                with Dataset(path) as d:
                    name=next(k for k,v in d.variables.items() if v.ndim==2 and k not in ("lat","lon","x","y"))
                    v=np.ma.asarray(d[name][:])
                    # upstream flips axis coordinates before cutting
                    names=("x","y") if "x" in d.variables else ("lon","lat")
                    if d[names[0]][0]>d[names[0]][-1]: v=v[:,::-1]
                    if d[names[1]][0]<d[names[1]][-1]: v=v[::-1,:]
                    expected=v[iy:iy+h,ix:ix+w]
                    got=v[before[2]:before[3],before[0]:before[1]]
                    if got.shape==expected.shape:
                        valid=~(np.ma.getmaskarray(got)|np.ma.getmaskarray(expected))
                        dif=np.abs(np.asarray(got,dtype=float)-np.asarray(expected,dtype=float))
                        valid &= np.isfinite(dif)
                        entry["real_field"]={"name":name,"joint_valid":int(valid.sum()),"different":int(np.count_nonzero(dif[valid])),"max_abs_diff":float(dif[valid].max()) if valid.any() else None}
            REPORT["windows"].append(entry)
            if before!=expect or after!=expect:
                print("LF21_WINDOW",json.dumps(entry),flush=True)

with tempfile.TemporaryDirectory() as tmp:
    for case in ("LF_lat_lon_UseCase","LF_ETRS89_UseCase"):
        path=ROOT/"tests/data"/case/"maps/elvstd.nc"
        if path.exists():
            inspect_grid(case,path,"official repository static fixture",True)
            if NATIVE and case=="LF_lat_lon_UseCase":
                pcr.setclone(str(path.parent/"masksmall.map"))
                attrs=MaskAttrs(uuid.uuid4())
                ax,ay=get_axes(path)
                # independent nearest-center lookup from actual native mask clone
                ix=int(np.argmin(np.abs(ax-(attrs["x"]+attrs["cell"]/2))))
                iy=int(np.argmin(np.abs(ay-(attrs["y"]-attrs["cell"]/2))))
                expected=[ix,ix+attrs["col"],iy,iy+attrs["row"]]
                entry={"label":"official masksmall.map","expect":expected,"baseline":safe_call(baseline,path),"round_candidate":safe_call(patched,path),"clone":{k:attrs[k] for k in ("x","y","cell","col","row")}}
                REPORT["windows"].append(entry)
                print("LF21_OFFICIAL_CLONE",json.dumps(entry),flush=True)
    for label,west,north,step,nx,ny in [("EFAS-resolution", -25., 72., 1/60, 4500, 2500),("GloFAS-resolution",-180.,90.,0.05,7200,3600),("ETRS-control", 4000000.,3000000.,5000.,120,100)]:
        for dtype in ("f8","f4"):
            path=Path(tmp)/(label+dtype+".nc")
            with Dataset(path,"w") as d:
                d.createDimension("lon",nx);d.createDimension("lat",ny)
                d.createVariable("lon",dtype,("lon",))[:]=west+(np.arange(nx)+.5)*step
                d.createVariable("lat",dtype,("lat",))[:]=north-(np.arange(ny)+.5)*step
            inspect_grid(label+"-"+dtype,path,"representative synthetic coordinate grid; not operational data")
REPORT["summary"]={"windows":len(REPORT["windows"]),"baseline_wrong":sum(w["baseline"]!=w["expect"] for w in REPORT["windows"]),"round_candidate_wrong":sum(w["round_candidate"]!=w["expect"] for w in REPORT["windows"])}
print("LF21_SUMMARY",json.dumps(REPORT["summary"]),flush=True)
Path(os.environ.get("LF21_REPORT","lf21.json")).write_text(json.dumps(REPORT,indent=2))
assert REPORT["windows"], "harness did not execute coordinate checks"
