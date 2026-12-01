"""v2c (2026-12-01): two entrances set to the tape widths, over the scan-fitted building (scanfit_building.usda).
The v2 rigid fits move whole elements, so they kept P2-DX main's doorway post spacing; checked against the scan and tape:
  care room west entrance (Glass/G_CareRoomWest), black post <-> black post: main / v2 140.0 cm, tape 148 (direct) /
      149.5 (robot side) / 147.8 (lidar), FJD scan 151-157 by height (sparse edge points widen it). Set to 148.0 cm
      from the north black jamb: its face toward the doorway in the scan is y 18.265 (0.1-0.45 m: 18.27, 0.7-1.9 m: 18.26;
      it stands 2-3 cm south of the wall end on the hall side, 4-5 cm on the room side), south jamb 148 cm south of it
      (16.785): middle post -10.3 cm, north post -2.2 cm along the wall; glass pane 58 -> 47.7 cm; frame mesh points,
      pane, header and their six colliders.
  kitchen entrance, wall_052 <-> bar counter Section_2 north end: v2 122.2 cm, tape 121 / 121.5 / 120.0, scan 121.2
      (band medians). wall_052 face 12.7175 -> 12.705 (mesh + collider).
      Counter north end as ONE plane (proposal 1, user 12-01): main builds the 3 cm top slab 1.5 cm larger than the body
      (P2-DX 08_building_v3_usd.py, buffer 0.015) and the collider at the body size, so the top ended at y 11.495 and the
      body + collider at 11.480; the real counter is flush (scan 11.502 at all heights). Top, body and collider -> 11.500,
      giving 120.5 cm at every height (tape 121).
Writes entrance_fix_tape.usda and rewrites the test scene with it on top:  scene = entrance_fix_tape + scanfit_building + base.
    python make_entrance_fix.py          (after make_scanfit.py)"""
import os, sys
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scanfit_common import BUILDING as B, HERE, LAYER, SCENE, TWIN

ENTRANCE = os.path.join(HERE, 'entrance_fix_tape.usda')
G = f'{B}/Glass/G_CareRoomWest'
N_FACE = 18.265                           # scan face of the north black jamb toward the doorway (anchor)
TAPE_DOOR = 1.480                         # care room west entrance, tape (direct)
COUNTER_END, TAPE_KITCHEN = 11.495, 1.210 # Section_2 north end (kept), kitchen tape (direct)

root = Sdf.Layer.CreateAnonymous('.usda')  # the scan-fitted scene WITHOUT the entrance layer (current values)
root.subLayerPaths.append(LAYER); root.subLayerPaths.append(TWIN)
src = Usd.Stage.Open(root)
bc = UsdGeom.BBoxCache(0, ['default', 'render', 'guide', 'proxy'])
def wr(path):
    r = bc.ComputeWorldBound(src.GetPrimAtPath(path)).ComputeAlignedRange(); return r.GetMin(), r.GetMax()

S_IN, N_IN = N_FACE - TAPE_DOOR, N_FACE
cur_s = wr(f'{B}/Collision/glass_post_G_CareRoomWest_0_16850_316')[1][1]
cur_n = wr(f'{B}/Collision/glass_post_G_CareRoomWest_1_18300_319')[0][1]
dS, dN = S_IN - cur_s, N_IN - cur_n
print(f'care room: middle post {cur_s:.4f} -> {S_IN:.4f} ({dS * 100:+.1f} cm), north post {cur_n:.4f} -> {N_IN:.4f} ({dN * 100:+.1f} cm)')

if os.path.exists(ENTRANCE): os.remove(ENTRANCE)
lay = Sdf.Layer.CreateNew(ENTRANCE)
lay.documentation = ('v2c 2026-12-01: care room west entrance 148.0 cm; kitchen wall_052 at the tape width and the counter north end flush (120.5 cm), '
                     'set to the tape widths (make_entrance_fix.py). Test scene only.')
ost = Usd.Stage.Open(lay)


def shift_points(rel, rules):
    p = src.GetPrimAtPath(f'{G}/{rel}'); v = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=np.float64)
    for lo, hi, d in rules:
        k = (v[:, 1] > lo) & (v[:, 1] < hi); v[k, 1] += d
    mo = UsdGeom.Mesh(ost.OverridePrim(p.GetPath())); mo.CreatePointsAttr([Gf.Vec3f(*x) for x in v])
    mo.CreateExtentAttr([Gf.Vec3f(*v.min(0)), Gf.Vec3f(*v.max(0))])  # keep the bounds in step with the moved points


MID, NOR = (16.82, 16.88), (18.27, 18.33)  # local (main-frame) y of the middle / north post vertices
shift_points('Frames', [(*MID, dS), (*NOR, dN)]); shift_points('Pane_00', [(*MID, dS)]); shift_points('Header', [(*NOR, dN)])


def span(rel):
    p = src.GetPrimAtPath(f'{B}/Collision/{rel}'); t = p.GetAttribute('xformOp:translate').Get(); s = p.GetAttribute('xformOp:scale').Get()
    return p, t, s, t[1] - s[1] / 2, t[1] + s[1] / 2


def set_span(rel, y0, y1):
    p, t, s, _, _ = span(rel); o = ost.OverridePrim(p.GetPath())
    o.CreateAttribute('xformOp:translate', Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(t[0], (y0 + y1) / 2, t[2]))
    o.CreateAttribute('xformOp:scale', Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(s[0], abs(y1 - y0), s[2]))


for rel, d in [('glass_post_G_CareRoomWest_0_16850_316', dS), ('glass_post_G_CareRoomWest_1_16850_318', dS),
               ('glass_post_G_CareRoomWest_1_18300_319', dN)]:
    _, _, _, a0, a1 = span(rel); set_span(rel, a0 + d, a1 + d)
for rel, d0, d1 in [('glass_G_CareRoomWest_0_317', 0, dS), ('doorway_head_G_CareRoomWest_1_320', dS, dN),
                    ('glass_header_G_CareRoomWest_314', 0, dN)]:
    _, _, _, a0, a1 = span(rel); set_span(rel, a0 + d0, a1 + d1)

W_TARGET = COUNTER_END + TAPE_KITCHEN
cur_w = wr(f'{B}/Walls/wall_052')[0][1]; dW = W_TARGET - cur_w
for path in (f'{B}/Walls/wall_052', f'{B}/Collision/wall_052_52'):
    p = src.GetPrimAtPath(path); old = list(p.GetAttribute('xformOpOrder').Get() or [])
    x = UsdGeom.Xformable(ost.OverridePrim(p.GetPath()))
    x.AddTranslateOp(opSuffix='entrance').Set(Gf.Vec3d(0, dW, 0)); x.GetXformOpOrderAttr().Set(['xformOp:translate:entrance'] + old)
print(f'kitchen: wall_052 face {cur_w:.4f} -> {W_TARGET:.4f} ({dW * 100:+.2f} cm)')

COUNTER_N = 11.500                        # proposal 1: the counter north end flush at the scan face
sec = src.GetPrimAtPath(f'{B}/Fixtures/U_table_north_bar/Section_2')
v = np.array(UsdGeom.Mesh(sec).GetPointsAttr().Get(), dtype=np.float64)   # world == local for this prim
kn = v[:, 1] > 11.47                                                        # north-end vertices (body 11.480, top 11.495)
v[kn, 1] = COUNTER_N
mo = UsdGeom.Mesh(ost.OverridePrim(sec.GetPath())); mo.CreatePointsAttr([Gf.Vec3f(*x) for x in v])
mo.CreateExtentAttr([Gf.Vec3f(*v.min(0)), Gf.Vec3f(*v.max(0))])
_, _, _, c0, c1 = span('U_table_north_bar_2_323'); set_span('U_table_north_bar_2_323', c0, COUNTER_N)
print(f'kitchen: counter Section_2 north end {int(kn.sum())} vertices -> {COUNTER_N}, collider {c1:.3f} -> {COUNTER_N}')
lay.Save()

if os.path.exists(SCENE): os.remove(SCENE)
sl = Sdf.Layer.CreateNew(SCENE)
for p in ('./entrance_fix_tape.usda', './scanfit_building.usda', os.path.relpath(TWIN, HERE)): sl.subLayerPaths.append(p)
sl.defaultPrim = 'DX_Hub_Building_add_obj'
sl.documentation = 'TEST scene v2c 2026-12-01: base + FJD-scan-fitted building (scanfit_building.usda) + entrances at the tape widths (entrance_fix_tape.usda).'
sl.Save()

chk = Usd.Stage.Open(SCENE); bc2 = UsdGeom.BBoxCache(0, ['default', 'render', 'guide', 'proxy'])
def cr(path):
    r = bc2.ComputeWorldBound(chk.GetPrimAtPath(path)).ComputeAlignedRange(); return r.GetMin(), r.GetMax()
w = (cr(f'{B}/Collision/glass_post_G_CareRoomWest_1_18300_319')[0][1] - cr(f'{B}/Collision/glass_post_G_CareRoomWest_0_16850_316')[1][1]) * 100
k = (cr(f'{B}/Walls/wall_052')[0][1] - cr(f'{B}/Fixtures/U_table_north_bar/Section_2')[1][1]) * 100
print(f'check: care room entrance {w:.1f} cm, kitchen entrance {k:.1f} cm')
