"""LF21: public configured template, physical map differences, precut negative control."""
import ast
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from netCDF4 import Dataset

domain=os.environ["DOMAIN"]
source=Path("upstream/src/lisflood/global_modules/add1.py").read_text()
node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="mapattrNetCDF")
original=ast.get_source_segment(source,node)
class Attrs:
    current={}
    @classmethod
    def instance(cls): return cls.current
class Error(Exception): pass
namespace={"np":np,"os":os,"MaskAttrs":Attrs,"iterOpenNetcdf":lambda f,m,mode:Dataset(f,mode),
           "LisfloodError":Error,"LisSettings":SimpleNamespace(instance=lambda:SimpleNamespace(binding={"MaskMap":"published bbox"}))}
exec(compile(original,"upstream mapattrNetCDF","exec"),namespace)
baseline=namespace["mapattrNetCDF"]
candidate=original
for a in ("x","y"):
    old=f"int(np.abs(maskattrs['{a}'] - {a}) / cell_{a})"
    assert candidate.count(old)==1
    candidate=candidate.replace(old,f"int(round(np.abs(maskattrs['{a}'] - {a}) / cell_{a}))")
exec(compile(candidate,"experimental round only","exec"),namespace)
patched=namespace["mapattrNetCDF"]
samples={"EFASv6":[(9902305,3721,4530,1915,2699),(2570,3749,4014,487,730)],
         "GloFASv5":[(904068,4443,4935,772,1127),(7667,3835,4280,1666,2069)]}
report={"domain":domain,"files":[],"samples":[]}
for filename in ("elvstd.nc","ldd.nc"):
    with Dataset(filename) as d:
        names=("x","y") if "x" in d.variables else ("lon","lat")
        x=np.asarray(d[names[0]][:]);y=np.asarray(d[names[1]][:])
        vars=[k for k,v in d.variables.items() if v.ndim==2]
        assert len(vars)==1,vars
        var=vars[0]
        v=np.ma.asarray(d[var][:])
        if x[0]>x[-1]: v=v[:,::-1]
        if y[0]<y[-1]: v=v[::-1,:]
        x=np.sort(x);y=np.sort(y)[::-1]
    cell=(float(x[-1])-float(x[0]))/(len(x)-1)
    with open(filename,"rb") as f: sha=hashlib.file_digest(f,"sha256").hexdigest()
    info={"file":filename,"sha256":sha,"shape":[len(y),len(x)],"dtype":[str(x.dtype),str(y.dtype)],"extent":[float(x[0]),float(y[0]),float(x[-1]),float(y[-1])],"field":var}
    report["files"].append(info)
    print("LF21_FIELD_GRID",json.dumps(info),flush=True)
    for id,x0,x1,y0,y1 in samples[domain]:
        assert x1<=len(x) and y1<=len(y)
        w=x1-x0;h=y1-y0
        Attrs.current={"x":float(x[x0])-cell/2,"y":float(y[y0])+cell/2,"cell":cell,"col":w,"row":h}
        want=[x0,x1,y0,y1]
        got=list(baseline(filename));fix=list(patched(filename))
        a=v[y0:y1,x0:x1];b=v[got[2]:got[3],got[0]:got[1]]
        assert a.shape==b.shape
        aa=np.asarray(a,dtype=float);bb=np.asarray(b,dtype=float)
        am=~np.ma.getmaskarray(a)&np.isfinite(aa)
        bm=~np.ma.getmaskarray(b)&np.isfinite(bb)
        if filename=="ldd.nc":
            am &= (aa>=1)&(aa<=9);bm &= (bb>=1)&(bb<=9)
        joint=am&bm
        diff=np.abs(aa[joint]-bb[joint])
        # Precrop by integer slice, as the official calibration tool does.
        # Use the same clone origin; on a precropped map the desired crop is [0,w,0,h].
        with Dataset("precut.nc","w") as d:
            d.createDimension("lon",w);d.createDimension("lat",h)
            d.createVariable("lon",x.dtype,("lon",))[:]=x[x0:x1]
            d.createVariable("lat",y.dtype,("lat",))[:]=y[y0:y1]
        precut=list(baseline("precut.nc"))
        entry={"file":filename,"id":id,"expected":want,"baseline":got,"round_candidate":fix,
               "precut_baseline":precut,"precut_expected":[0,w,0,h],
               "joint_valid":int(joint.sum()),"different":int(np.count_nonzero(diff)),
               "mean_abs_diff":float(diff.mean()) if diff.size else None,
               "max_abs_diff":float(diff.max()) if diff.size else None,
               "validity_mismatch":int(np.count_nonzero(am!=bm))}
        report["samples"].append(entry)
        print("LF21_FIELD_SAMPLE",json.dumps(entry),flush=True)
Path("lf21-fields.json").write_text(json.dumps(report,indent=2))
