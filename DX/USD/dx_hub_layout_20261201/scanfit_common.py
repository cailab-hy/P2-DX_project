"""Shared paths and helpers for the 2026-12-01 scan-fitted DX Hub building (DX/USD/dx_hub_layout_20261201).
TWIN = the 11-02 scan layout of this branch, MAIN = the P2-DX main building. The merged FJD scan points are not in this
repository: set DXHUB_SCAN_NPZ, or keep the default next to this checkout (../skillforge/data/simulation/scan_20261102/work/)."""
import os
import numpy as np
from pxr import Usd, UsdGeom

HERE = os.path.dirname(os.path.abspath(__file__))
USD = os.path.abspath(os.path.join(HERE, '..'))                                     # DX/USD
TWIN = os.path.join(USD, 'DX_Hub_Building_add_obj_v1_layout_20261102', 'DX_Hub_Building_add_obj_v1_layout_20261102.usda')
MAIN = os.path.join(USD, 'DX_Hub_Building_add_obj_v1', 'DX_Hub_Building_add_obj_v1.usda')
SCAN = os.environ.get('DXHUB_SCAN_NPZ', os.path.abspath(os.path.join(
    USD, '..', '..', '..', 'skillforge', 'data', 'simulation', 'scan_20261102', 'work', 'merged_points.npz')))  # FJD 10/30 + 11/02, hub frame
LAYER = os.path.join(HERE, 'scanfit_building.usda')
SCENE = os.path.join(HERE, 'dx_hub_scanfit.usda')
BUILDING = '/DX_Hub_Building_add_obj/Building'


def sample(prim, rng, cache=None):
    """Surface points (~400 / m^2, 5 cm) and unit face normals of every mesh under prim, world frame."""
    cache = cache or UsdGeom.XformCache()
    P, N = [], []
    for p in Usd.PrimRange(prim):
        if not p.IsA(UsdGeom.Mesh): continue
        m = UsdGeom.Mesh(p)
        v = np.asarray(m.GetPointsAttr().Get() or [], dtype=np.float64)
        cnt = np.asarray(m.GetFaceVertexCountsAttr().Get() or [], dtype=np.int64)
        idx = np.asarray(m.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int64)
        if len(v) == 0 or len(cnt) == 0: continue
        M = np.asarray(cache.GetLocalToWorldTransform(p), dtype=np.float64)
        v = v @ M[:3, :3] + M[3, :3]
        tris, s0 = [], 0
        for c in cnt:
            f = idx[s0:s0 + c]; tris += [(f[0], f[k], f[k + 1]) for k in range(1, c - 1)]; s0 += c
        t = np.asarray(tris); a, b, c3 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        cr = np.cross(b - a, c3 - a); area = 0.5 * np.linalg.norm(cr, axis=1)
        n = rng.poisson(area / 0.0025)
        if n.sum() == 0: continue
        k = np.repeat(np.arange(len(t)), n); r1, r2 = rng.random((2, len(k))); s = np.sqrt(r1)
        P.append((1 - s)[:, None] * a[k] + (s * (1 - r2))[:, None] * b[k] + (s * r2)[:, None] * c3[k])
        N.append(cr[k] / np.maximum(np.linalg.norm(cr[k], axis=1, keepdims=True), 1e-12))
    return (np.concatenate(P), np.concatenate(N)) if P else (None, None)


def load_scan(zlo=None, zhi=None):
    S = np.load(SCAN)['points'].astype(np.float64)
    if zlo is not None: S = S[(S[:, 2] > zlo) & (S[:, 2] < zhi)]
    return S
