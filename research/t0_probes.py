"""T0 source-level scientific probes. No deployment or full-model claim."""
import importlib.util
import sys
import types
from pathlib import Path
from urllib.request import urlretrieve
import numpy as np

HEAD = "05a2f58bfd986e33086d52c0947bcff6f452f62b"
ROOT = Path("upstream-source")
ROOT.mkdir(exist_ok=True)
BASE = f"https://raw.githubusercontent.com/ec-jrc/lisflood-code/{HEAD}/src/lisflood/hydrological_modules"

# Only IO/framework boundaries are replaced. The actual pinned module's dynamic method runs.
def namespace(name, **attrs):
    module = types.ModuleType(name)
    module.__path__ = []
    module.__dict__.update(attrs)
    sys.modules[name] = module

namespace("lisflood")
namespace("lisflood.global_modules")
namespace("lisflood.hydrological_modules", HydroModule=object)
class MaskInfo:
    @classmethod
    def instance(cls):
        return cls()
    def in_zero(self):
        return np.zeros(4)
namespace("lisflood.global_modules.settings", MaskInfo=MaskInfo)
namespace("lisflood.global_modules.add1", loadmap=None)

def fetch(name):
    path = ROOT / (name + ".py")
    urlretrieve(f"{BASE}/{name}.py", path)
    return path

def load(name, path):
    key = "lisflood.hydrological_modules." + name
    spec = importlib.util.spec_from_file_location(key, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module

def snow_probe(module, dt):
    # Four scenarios: ordinary snow, lower-zone accumulated snow,
    # upper-zone accumulated snow, and a warmer lower-zone melt.
    a = np.array([100.,100.,2500.,100.])
    b = np.array([100.,100.,100.,100.])
    c = np.array([100.,2500.,100.,2500.])
    start = (a+b+c)/3
    v = types.SimpleNamespace(
        SnowCoverS=[a,b,c], lat_rad=np.ones(4), CalendarDay=100,
        SnowDayDegrees=360/365.25, IceDayDegrees=720/365.25,
        SnowSeason=np.zeros(4), SnowMeltCoef=np.full(4,3.),
        DeltaTSnow=np.zeros(4), Tavg=np.array([-2.,-2.,-2.,4.]),
        TempSnow=0., TempMelt=0., SnowFactor=1., Precipitation=np.zeros(4),
        DtDay=dt, TotalPrecipitation=np.zeros(4))
    snow = module.snow(v)
    snow.icemelt_start_N,snow.icemelt_end_N=165,257
    snow.icemelt_start_S,snow.icemelt_end_S=347,74
    snow.dynamic()
    # Independent control volume: initial snow + snowfall - final snow - reported melt.
    residual = start + v.Snow - v.SnowCover - v.SnowMelt
    print(f"dt={dt} start={start.tolist()} end={v.SnowCover.tolist()} melt={v.SnowMelt.tolist()} residual_mm={residual.tolist()}", flush=True)
    return residual

path=fetch("snow")
baseline=load("snow",path)
old=path.read_text()
# Experimental alternative, not an approved production patch: internal transfer
# is deducted immediately; terminal-zone release is accounted through SnowMelt only.
needle="            self.var.SnowCoverS[i] = self.var.SnowCoverS[i] - GlacierMeltS\n            if i < 2:"
assert old.count(needle)==1
candidate=ROOT/"snow_candidate.py"
candidate.write_text(old.replace(needle,"            if i < 2:\n                self.var.SnowCoverS[i] = self.var.SnowCoverS[i] - GlacierMeltS"))
patched=load("snow_candidate",candidate)
for dt in (0.25,1.0):
    print("BASELINE",flush=True)
    red=snow_probe(baseline,dt)
    assert np.allclose(red[[0,2]],0,atol=1e-10)
    assert np.allclose(red[[1,3]],5/3,atol=1e-10)
    print("EXPERIMENTAL CANDIDATE",flush=True)
    green=snow_probe(patched,dt)
    assert np.allclose(green,0,atol=1e-10)
print("T0 snow expected RED / experimental GREEN only; no catchment evidence.",flush=True)

# Shared kinematic solver: ordinary converging D8 network and rainfall pulse.
kernel=load("kinematic_wave_parallel_tools",fetch("kinematic_wave_parallel_tools"))
up=np.array([[-1,-1],[-1,-1],[0,1],[2,-1]],dtype=np.int64)
count=np.array([0,0,2,1],dtype=np.int64)
order=np.arange(4,dtype=np.int64)
bounds=np.array([[0,2],[2,3],[3,4]],dtype=np.int64)
for dt in (3600.,21600.,86400.):
    q=np.array([0.1,0.2,0.3,0.4])
    avg=np.zeros(4)
    a_dx=np.array([1200.,1500.,1800.,2200.])
    beta=0.6
    max_res=0.
    for k in range(24):
        lateral=np.full(4,0.2 if 5<=k<10 else 0.01)
        storage_before=a_dx*q**beta
        c=a_dx/dt*q**beta+lateral
        kernel.kinematicRouting(avg,q,lateral,c,up,count,order,bounds,1/dt,beta,1/beta,beta-1,a_dx/dt,beta*a_dx/dt,a_dx)
        storage_after=a_dx*q**beta
        residual=storage_before.sum()+lateral.sum()*dt-storage_after.sum()-avg[-1]*dt
        max_res=max(max_res,abs(residual))
        assert np.all(q>=0) and np.all(avg>=0)
    print(f"routing dt={dt} max_network_balance_residual_m3={max_res:.12g}")
    assert max_res<1e-5
print("Routing positive-inflow control PASS; not a defect or complete routing verification.")
