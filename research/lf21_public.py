"""LF-21 public JRC static maps / real intercatchment geometries; GC only."""
import ast
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
from netCDF4 import Dataset

domain=os.environ["DOMAIN"]
template=Path("template.nc")
catchments=Path("intercatchments.nc")
source=Path("upstream/src/lisflood/global_modules/add1.py").read_text()
node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="mapattrNetCDF")
original=ast.get_source_segment(source,node)
class Attrs:
    current={}
    @classmethod
    def instance(cls): return cls.current
class Error(Exception): pass
namespace={"np":np,"os":os,"MaskAttrs":Attrs,"iterOpenNetcdf":lambda f,m,mode:Dataset(f,mode),
           "LisfloodError":Error,"LisSettings":SimpleNamespace(instance=lambda:SimpleNamespace(binding={"MaskMap":"published intercatchment bounds"}))}
exec(compile(original,"upstream mapattrNetCDF","exec"),namespace)
baseline=namespace["mapattrNetCDF"]

def axes(d):
    names=("x","y") if "x" in d.variables else ("lon","lat")
    x=np.asarray(d[names[0]][:]);y=np.asarray(d[names[1]][:])
    return x,y

with Dataset(template) as d:
    tx,ty=axes(d)
with Dataset(catchments) as d:
    cx,cy=axes(d)
    fields=[k for k,v in d.variables.items() if v.ndim==2]
    assert len(fields)==1,fields
    field=fields[0]
    values=np.ma.asarray(d[field][:])
    if cx[0]>cx[-1]: values=values[:,::-1]
    if cy[0]<cy[-1]: values=values[::-1,:]
    cx=np.sort(cx);cy=np.sort(cy)[::-1]
x=np.sort(tx);y=np.sort(ty)[::-1]
assert x.shape==cx.shape and y.shape==cy.shape,"different public grid shapes"
assert np.allclose(x,cx,rtol=0,atol=1e-5) and np.allclose(y,cy,rtol=0,atol=1e-5),"different public grid coordinates"
cell=(float(x[-1])-float(x[0]))/(len(x)-1)
dx=float(np.abs(x[1]-x[0]));dy=float(np.abs(y[1]-y[0]))
data=np.asarray(values)
valid=(~np.ma.getmaskarray(values))&np.isfinite(data)&(data>0)
rows,cols=np.nonzero(valid)
ids,inv=np.unique(data[valid],return_inverse=True)
assert len(ids)>0
inv=inv.reshape(-1)
lo_x=np.full(len(ids),len(x),dtype=int);hi_x=np.full(len(ids),-1,dtype=int)
lo_y=np.full(len(ids),len(y),dtype=int);hi_y=np.full(len(ids),-1,dtype=int)
np.minimum.at(lo_x,inv,cols);np.maximum.at(hi_x,inv,cols)
np.minimum.at(lo_y,inv,rows);np.maximum.at(hi_y,inv,rows)
counts=np.bincount(inv,minlength=len(ids))
del inv,rows,cols,valid
settings={}
try:
    root=ET.parse("settings.xml").getroot()
    for n in root.iter():
        name=n.attrib.get("name")
        if name in {"netCDFtemplate","MaskMap","readNetcdfStack","gridSizeUserDefined","DtSec","wateruse","MCTRouting"}:
            settings.setdefault(name,[]).append(n.attrib.get("value",n.attrib.get("choice")))
except ET.ParseError as exc:
    settings={"parse_error":str(exc)}

def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

report={"domain":domain,"public_dataset_files":{"template_sha256":sha(template),"intercatchments_sha256":sha(catchments),"settings_sha256":sha(Path("settings.xml"))},"shape":[len(y),len(x)],"coordinate_dtype":[str(x.dtype),str(y.dtype)],"coordinate_extent":[float(x[0]),float(y[0]),float(x[-1]),float(y[-1])],"first_dx":dx,"first_dy":dy,"mean_dx":cell,"matching_axes_exact":bool(np.array_equal(x,cx) and np.array_equal(y,cy)),"field":field,"ids":int(len(ids)),"positive_id_cells":int(counts.sum()),"settings":settings,"modes":[]}
print("LF21_PUBLIC_GRID",json.dumps(report),flush=True)

# Two legal clone construction modes: inherited parent spacing, and the loader's
# endpoint spacing for a cropped NetCDF mask. Geometry is a bbox of published IDs,
# not a claim that every ID is a complete operational calibration catchment.
for mode in ("parent_grid_spacing","subset_netcdf_spacing"):
    eligible=(hi_x>lo_x)&(hi_y>=lo_y) if mode=="subset_netcdf_spacing" else np.ones(len(ids),bool)
    ix=np.flatnonzero(eligible)
    x0=lo_x[ix];y0=lo_y[ix];x1=hi_x[ix];y1=hi_y[ix]
    spacing=np.full(len(ix),cell) if mode=="parent_grid_spacing" else (cx[x1].astype(float)-cx[x0].astype(float))/(x1-x0)
    west=cx[x0].astype(float)-spacing/2;north=cy[y0].astype(float)+spacing/2
    rx=np.abs(west-(float(x[0])-spacing/2))/dx
    ry=np.abs(north-(float(y[0])+spacing/2))/dy
    accepted=(np.abs(spacing-dx)<=1e-5)&(np.abs(spacing-dy)<=1e-5)
    bx=rx.astype(int);by=ry.astype(int)
    fail=accepted&((bx!=x0)|(by!=y0))
    roundfail=accepted&((np.rint(rx).astype(int)!=x0)|(np.rint(ry).astype(int)!=y0))
    # Coordinate-nearest control, independent of first-cell spacing; test actual
    # source grid centers against the subset first center rather than rounding distances.
    nx=np.searchsorted(x,cx[x0]);nx=np.clip(nx,0,len(x)-1)
    nx=np.where((nx>0)&(np.abs(x[np.maximum(nx-1,0)]-cx[x0])<np.abs(x[nx]-cx[x0])),nx-1,nx)
    ny=np.searchsorted(-y,-cy[y0]);ny=np.clip(ny,0,len(y)-1)
    ny=np.where((ny>0)&(np.abs(y[np.maximum(ny-1,0)]-cy[y0])<np.abs(y[ny]-cy[y0])),ny-1,ny)
    coordfail=accepted&((nx!=x0)|(ny!=y0))
    stats={"mode":mode,"eligible_ids":int(len(ix)),"accepted_ids":int(accepted.sum()),"spacing_rejected":int((~accepted).sum()),"baseline_wrong_ids":int(fail.sum()),"round_only_wrong_ids":int(roundfail.sum()),"coordinate_oracle_wrong_ids":int(coordfail.sum()),"cells_in_wrong_bbox_ids":int(counts[ix[fail]].sum()),"max_x_offset":int(np.max(np.abs(bx[accepted]-x0[accepted]))) if accepted.any() else None,"max_y_offset":int(np.max(np.abs(by[accepted]-y0[accepted]))) if accepted.any() else None,"samples":[]}
    # Direct calls on selected actual public bboxes, plus compare ID membership
    # on the same real map (an illustrative spatial impact, not discharge).
    bad=np.flatnonzero(fail)
    good=np.flatnonzero(accepted&~fail)
    order=bad[np.argsort(-counts[ix[bad]])][:10]
    selected=np.unique(np.concatenate((order,good[:3])))
    for j in selected:
        a=int(ix[j]);w=int(x1[j]-x0[j]+1);h=int(y1[j]-y0[j]+1)
        Attrs.current={"x":float(west[j]),"y":float(north[j]),"cell":float(spacing[j]),"col":w,"row":h}
        expect=[int(x0[j]),int(x1[j]+1),int(y0[j]),int(y1[j]+1)]
        got=list(baseline(str(template)))
        expected_mask=data[expect[2]:expect[3],expect[0]:expect[1]]==ids[a]
        shifted=data[got[2]:got[3],got[0]:got[1]]==ids[a]
        sample={"id":float(ids[a]),"expected":expect,"actual":got,"expected_cells":int(expected_mask.sum()),"wrong_membership_cells":int(np.count_nonzero(expected_mask!=shifted)) if shifted.shape==expected_mask.shape else None,"actual_shape":list(shifted.shape)}
        stats["samples"].append(sample)
        print("LF21_PUBLIC_BBOX",json.dumps(sample),flush=True)
    report["modes"].append(stats)
    print("LF21_PUBLIC_MODE",json.dumps({k:v for k,v in stats.items() if k!="samples"}),flush=True)
Path("lf21-public.json").write_text(json.dumps(report,indent=2))
