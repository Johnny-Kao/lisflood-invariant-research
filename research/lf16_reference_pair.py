"""Collect actual failed golden comparisons from a pinned staging head.

Diagnostic only: run every comparator at its unchanged tolerance. If a tracked
reference differs, preserve the generated output for review, then continue to
enumerate other differences. Exit nonzero if any such mismatch was found.
Never change reference files in the checkout.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
# Match the import order of the successful paired native experiment.
from lisflood.hydrological_modules.waterabstraction import waterabstraction
from lisflood.Lisflood_dynamic import LisfloodModel_dyn
from lisflood.global_modules.settings import LisSettings
from osgeo import gdal
from lisfloodutilities.compare.nc import NetCDFComparator
from lisfloodutilities.compare.pcr import TSSComparator

root = Path.cwd().resolve()
dest = Path(os.environ["REF_ARTIFACT_DIR"]).resolve()
dest.mkdir(parents=True, exist_ok=True)
mask = root / "tests/data/LF_ETRS89_UseCase/maps/mask.map"
import hashlib
print("LF16_MASK_PROBE", json.dumps({"gdal":gdal.VersionInfo(), "driver_registered":gdal.GetDriverByName("PCRaster") is not None, "sha256":hashlib.sha256(mask.read_bytes()).hexdigest()}), flush=True)
dataset = gdal.Open(str(mask))
assert dataset is not None
print("LF16_MASK_OPEN",dataset.GetDriver().ShortName, dataset.RasterXSize,dataset.RasterYSize,flush=True)
dataset = None
tracked = set(subprocess.check_output(["git", "ls-files"], text=True).splitlines())
mismatches = {}

def wrap(original):
    def compare(self, *args, **kwargs):
        try:
            return original(self, *args, **kwargs)
        except AssertionError as exc:
            if len(args) < 2:
                raise
            paths = [Path(p).resolve() for p in args[:2]]
            refs = []
            for p in paths:
                if p.is_relative_to(root):
                    rel = p.relative_to(root)
                    if str(rel) in tracked and "reference" in rel.parts:
                        refs.append((p, rel))
            if len(refs) != 1:
                raise
            ref, rel = refs[0]
            actual = paths[1] if paths[0] == ref else paths[0]
            if not actual.is_file():
                raise
            out = dest / rel
            if out.exists():
                # Reject ambiguous provenance rather than overwrite.
                if out.read_bytes() != actual.read_bytes():
                    raise RuntimeError(f"Multiple different outputs for {rel}")
            else:
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(actual, out)
            mismatches[str(rel)] = {"test":os.environ.get("PYTEST_CURRENT_TEST",""),"output":str(actual.relative_to(root)) if actual.is_relative_to(root) else str(actual),"error":str(exc)[:1000]}
            print("LF16_REFERENCE_MISMATCH", str(rel), flush=True)
            return None
    return compare

NetCDFComparator.compare_files = wrap(NetCDFComparator.compare_files)
TSSComparator.compare_files = wrap(TSSComparator.compare_files)
code = pytest.main(["-o","addopts=-ra -l -vv --cov=lisflood --cov-config=.coveragerc -m 'slow or not slow'","--maxfail=0",*sys.argv[1:]])
summary={"pytest_exit":int(code),"reference_mismatches":mismatches}
(dest/"manifest.json").write_text(json.dumps(summary,indent=2))
print("LF16_REFERENCE_DIAGNOSTIC",json.dumps(summary),flush=True)
raise SystemExit(int(code) or bool(mismatches))
