"""DX Hub building fitted to the user's FJD scan (10/30 + 11/02 merged), objects / glass panes / ceiling / unscanned rooms
from P2-DX main (2026-12-01). TEST scene: dx_hub_scanfit.usda = this layer over DX_Hub_Building_add_obj_v1_layout_20261102; the
11-02 layout and P2-DX main are not changed.
Per element the scanner saw (walls / columns / glass): 2D rigid fit (yaw about the element centre + x/y shift) of its seen
faces to the scan, point-to-plane, started from the median offset along the seen face normal (results/layout/twin_vs_real.json),
inlier gate 6 -> 4 -> 3 cm, only scan points in front of the face. One face direction seen: shift across the face only.
Kept only if closer to the scan than main by > 0.2 cm, |yaw| <= 2 deg, shift <= 10 cm. Window sills / piers (curtains,
blinds) and wall_064 are left as main. Colliders (Building/Collision, by name) and doors in moved door headers follow.
    python compare_twin_real.py ../DX_Hub_Building_add_obj_v1_layout_20261102/DX_Hub_Building_add_obj_v1_layout_20261102.usda results/layout
    python make_scanfit.py                                              -> scanfit_building.usda, dx_hub_scanfit.usda, results/scanfit_moves.json"""
import json, math, os, re, sys
import numpy as np
from pxr import Sdf, Usd, UsdGeom, Gf
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scanfit_common import BUILDING as B, HERE, LAYER, SCENE, TWIN, load_scan, sample as _sample

S3 = load_scan(0.3, 2.2)
tree3 = cKDTree(S3)
st = Usd.Stage.Open(TWIN); cache = UsdGeom.XformCache(); rng = np.random.default_rng(0)
bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy', 'guide'])
sample = lambda prim: _sample(prim, rng, cache)

SKIP = re.compile(r'sill|pier')                                      # window sills / piers: curtains, blinds (12-01 group B)
SKIP_NAMES = {'Walls/wall_064'}


def residual(P, N, gate):
    d, i = tree3.query(P, distance_upper_bound=gate); ok = np.isfinite(d)
    if ok.sum() == 0: return None, ok, i
    sd = np.einsum('ij,ij->i', S3[np.where(ok, i, 0)] - P, N)
    ok &= sd > -0.03                                                 # scan point in front of (or on) the face
    return sd, ok, i


def apply(P, N, c, th, t):
    R = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
    return (P - c) @ R.T + c + t, N @ R.T


def fit(P, N, t0):
    c = P.mean(0); th = 0.0; t = np.array([t0[0], t0[1], 0.0])
    for gate in (0.06, 0.06, 0.04, 0.04, 0.03, 0.03, 0.03):
        Q, NQ = apply(P, N, c, th, t)
        sd, ok, _ = residual(Q, NQ, gate)
        if sd is None or ok.sum() < 50: return None
        q = Q[ok] - c; n = NQ[ok]
        A = np.stack([-q[:, 1] * n[:, 0] + q[:, 0] * n[:, 1], n[:, 0], n[:, 1]], 1)
        lam = 1e-3 * len(A)
        x = np.linalg.solve(A.T @ A + lam * np.eye(3), A.T @ sd[ok])
        th += x[0]; t[:2] += x[1:]
    # only one face direction seen (a long wall from one side): the scan fixes the shift across the face, not along it ->
    # keep the normal part only, so the wall does not slide into its neighbours
    Q, NQ = apply(P, N, c, th, t); sd, ok, _ = residual(Q, NQ, 0.03)
    n2 = NQ[ok][:, :2]
    w, v = np.linalg.eigh(n2.T @ n2 / max(len(n2), 1))
    if w[0] < 0.05:
        nrm = v[:, 1]; t[:2] = nrm * (t[:2] @ nrm)
    return c, th, t


def score(Q, NQ, face):
    """median |distance along the normal| on the face direction the scanner saw (no front gate: a wall whose real surface
    is behind the model face must still count), scan points within 15 cm"""
    m = NQ[:, :2] @ face > 0.9
    d, i = tree3.query(Q[m], distance_upper_bound=0.15); ok = np.isfinite(d)
    if ok.sum() < 50: return None, 0
    sd = np.einsum('ij,ij->i', S3[i[ok]] - Q[m][ok], NQ[m][ok])
    return float(np.median(np.abs(sd))) * 100, int(ok.sum())


V1 = {e['name']: e for e in json.load(open(os.path.join(HERE, 'results', 'layout', 'twin_vs_real.json')))}
colls = [c for c in st.GetPrimAtPath(B + '/Collision').GetChildren()]
doors = [d for g in ('Doors', 'Windows') for d in st.GetPrimAtPath(f'{B}/Openings/{g}').GetChildren()] if st.GetPrimAtPath(f'{B}/Openings/Doors') else []


def partners(grp, name, prim):
    if grp == 'Columns':
        k = 'column_' + str(int(name[1:])) + '_'
        out = [c for c in colls if c.GetName().startswith(k)]
    elif grp == 'Glass':
        out = [c for c in colls if name in c.GetName()]
    else:
        out = [c for c in colls if re.fullmatch(re.escape(name) + r'_\d+', c.GetName())]
    if name.startswith('header'):
        r = bc.ComputeWorldBound(prim).ComputeAlignedRange(); mn, mx = r.GetMin(), r.GetMax()
        def inside(p):
            q = bc.ComputeWorldBound(p).ComputeAlignedRange()
            return not q.IsEmpty() and all(q.GetMin()[k] >= mn[k] - 0.08 and q.GetMax()[k] <= mx[k] + 0.08 for k in (0, 1))
        out += [d for d in doors if inside(d)] + [c for c in colls if c.GetName().startswith('door_') and inside(c)]
    return out


rows, lay_path = [], LAYER
if os.path.exists(lay_path): os.remove(lay_path)
lay = Sdf.Layer.CreateNew(lay_path)
lay.documentation = 'DX Hub building fitted (x, y, yaw) to the FJD scan 10/30 + 11/02 (2026-12-01); objects, glass panes, ceiling, unscanned rooms: P2-DX main. Test scene only.'
ost = Usd.Stage.Open(lay)
for grp in ('Walls', 'Columns', 'Glass'):
    for prim in st.GetPrimAtPath(f'{B}/{grp}').GetChildren():
        nm = f'{grp}/{prim.GetName()}'
        v1 = V1.get(nm)
        if not prim.IsActive() or not v1 or not v1.get('seen') or SKIP.search(prim.GetName()) or nm in SKIP_NAMES: continue
        P, N = sample(prim)
        k = (P[:, 2] > 0.3) & (P[:, 2] < 2.2) & (np.abs(N[:, 2]) < 0.3); P, N = P[k], N[k]
        face = np.array([v1['nx'], v1['ny']]) / max(math.hypot(v1['nx'], v1['ny']), 1e-9)
        base, nb = score(P, N, face)
        t0 = face * v1['signed_cm'] / 100
        f = fit(P, N, t0)
        if f is None: rows.append({'name': nm, 'main_cm': base, 'kept': 'main (fit failed)'}); continue
        c, th, t = f
        Q, NQ = apply(P, N, c, th, t)
        fr = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) @ face
        after, na = score(Q, NQ, fr)
        ok = (after is not None and base is not None and after < base - 0.2 and abs(math.degrees(th)) <= 2.0
              and math.hypot(t[0], t[1]) <= 0.10)
        rows.append({'name': nm, 'main_cm': round(base, 2) if base else None, 'fit_cm': round(after, 2) if after else None,
                     'shift_cm': [round(t[0] * 100, 2), round(t[1] * 100, 2)], 'yaw_deg': round(math.degrees(th), 3),
                     'kept': 'scan fit' if ok else 'main', 'cx': round(float(c[0]), 3), 'cy': round(float(c[1]), 3)})
        if not ok: continue
        # world matrix (row vectors): p' = (p - c) R + c + t
        M = (Gf.Matrix4d().SetTranslate(Gf.Vec3d(-c[0], -c[1], 0)) * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(th)))
             * Gf.Matrix4d().SetTranslate(Gf.Vec3d(c[0] + t[0], c[1] + t[1], 0)))
        moved = [prim] + partners(grp, prim.GetName(), prim)
        rows[-1]['moved_with'] = [m.GetName() for m in moved[1:]]
        for m in moved:
            old = list(m.GetAttribute('xformOpOrder').Get() or [])
            o = ost.OverridePrim(m.GetPath()); x = UsdGeom.Xformable(o)
            x.AddTransformOp(opSuffix='scanfit').Set(M)              # parents are identity: world = parent frame
            x.GetXformOpOrderAttr().Set(['xformOp:transform:scanfit'] + old)
lay.Save()
scene = SCENE
if os.path.exists(scene): os.remove(scene)
sl = Sdf.Layer.CreateNew(scene); sl.subLayerPaths.append('./scanfit_building.usda'); sl.subLayerPaths.append(os.path.relpath(TWIN, HERE))
sl.defaultPrim = 'DX_Hub_Building_add_obj'; sl.documentation = 'TEST scene 2026-12-01: DX Hub 11-02 layout + FJD-scan-fitted building (scanfit_building.usda).'; sl.Save()
os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
json.dump(rows, open(os.path.join(HERE, 'results', 'scanfit_moves.json'), 'w'), indent=1, ensure_ascii=False, default=float)
kept = [r for r in rows if r['kept'] == 'scan fit']
print('elements fitted', len(rows), 'kept scan fit', len(kept), 'kept main', len(rows) - len(kept))
for r in sorted(kept, key=lambda r: -(r['main_cm'] - r['fit_cm']))[:25]: print(r)
