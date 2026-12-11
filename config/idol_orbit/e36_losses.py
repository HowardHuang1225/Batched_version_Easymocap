"""E36: the SMPL-X pose priors (GMMPriorBody, HandPrior, JawPrior) for scripts in this folder.

The code lives in the repository at myeasymocap/operations/prior_smplx.py (used by the fitting configs). It is loaded here by file
path, without importing the myeasymocap package, so the scripts also run where only EasyMocap's body-model files are installed (the
3060's Windows env). Looked for in: this repo (../../myeasymocap/operations), EMC_ROOT, ./lab_patch (E36's local record).
"""
import importlib.util
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
_cands = [HERE.parents[1] / "myeasymocap/operations/prior_smplx.py",
          Path(os.environ.get("EMC_ROOT", "/workspace/EasyMocap")) / "myeasymocap/operations/prior_smplx.py",
          HERE / "lab_patch/myeasymocap/operations/prior_smplx.py"]
_src = next(p for p in _cands if p.exists())
_spec = importlib.util.spec_from_file_location("prior_smplx", _src); _mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)
GMMPriorBody, HandPrior, JawPrior = _mod.GMMPriorBody, _mod.HandPrior, _mod.JawPrior
