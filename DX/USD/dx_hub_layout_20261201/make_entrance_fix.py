"""v2c (2026-12-01, updated 2026-12-02): tape-measured lengths, doorways and doors over the scan-fitted building (scanfit_building.usda).
Reference order: tape > FJD scan > P2-DX main. 12-02: Composition team tape spans (S1 1206, S2 1131, S3B 656, S4 801, S7' 281, S1' 830 cm),
the care room east double door moved (main's "wall" gap_fill_159 is its closed leaf), two stairs doors and the outdoor-unit room door
(main had filled them flat), under-window walls, window piers, the desks / bed that stand against those walls, and one corridor desk.
Writes entrance_fix_tape.usda and rewrites the test scene with it on top:  scene = entrance_fix_tape + scanfit_building + base.
    python make_entrance_fix.py          (after make_scanfit.py)"""
import os, sys
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scanfit_common import BUILDING as B, HERE, LAYER, SCENE, TWIN

G = f'{B}/Glass/G_CareRoomWest'
root = Sdf.Layer.CreateAnonymous('.usda')  # the scan-fitted scene WITHOUT the entrance layer (current values)
root.subLayerPaths.append(LAYER); root.subLayerPaths.append(TWIN)
src = Usd.Stage.Open(root)
bc = UsdGeom.BBoxCache(0, ['default', 'render', 'guide', 'proxy'])


def world_range(path):
    r = bc.ComputeWorldBound(src.GetPrimAtPath(path)).ComputeAlignedRange(); return r.GetMin(), r.GetMax()


C_SCAN, W_TAPE = (16.739 + 18.262) / 2, 1.480                  # scan opening centre, tape width (direct)
N_FACE = 18.265   # 12-01 (2): scan face of the north black jamb toward the doorway (0.1-0.45 m: 18.27, 0.7-1.9 m: 18.26);
                  # it stands 2-3 cm south of the wall end on the hall side, 4-5 cm on the room side (was centred on 17.5005)
S_IN, N_IN = N_FACE - W_TAPE, N_FACE                            # tape 148.0 cm south of it
cur_s = world_range(f'{B}/Collision/glass_post_G_CareRoomWest_0_16850_316')[1][1]   # middle post north face (world)
cur_n = world_range(f'{B}/Collision/glass_post_G_CareRoomWest_1_18300_319')[0][1]   # north post south face (world)
dS, dN = S_IN - cur_s, N_IN - cur_n                            # along the wall (group yaw 0.37 deg: local y = wall)
print(f'middle post {cur_s:.4f} -> {S_IN} ({dS * 100:+.1f} cm), north post {cur_n:.4f} -> {N_IN} ({dN * 100:+.1f} cm)')

lay_path = os.path.join(HERE, 'entrance_fix_tape.usda')
if os.path.exists(lay_path): os.remove(lay_path)
lay = Sdf.Layer.CreateNew(lay_path)
lay.documentation = 'v2c 2026-12-02: tape-measured lengths, doorways and doors over the scan-fitted building (make_entrance_fix.py).'
ost = Usd.Stage.Open(lay)


def shift_points(rel, rules):
    p = src.GetPrimAtPath(f'{G}/{rel}'); v = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=np.float64)
    n = 0
    for lo, hi, d in rules:
        k = (v[:, 1] > lo) & (v[:, 1] < hi); v[k, 1] += d; n += int(k.sum())
    mo = UsdGeom.Mesh(ost.OverridePrim(p.GetPath())); mo.CreatePointsAttr([Gf.Vec3f(*x) for x in v])
    mo.CreateExtentAttr([Gf.Vec3f(*v.min(0)), Gf.Vec3f(*v.max(0))])  # keep the bounds in step with the moved points
    return n


MID, NOR = (16.82, 16.88), (18.27, 18.33)                     # local y of the middle / north post vertices (main frame)
print('Frames verts moved', shift_points('Frames', [(*MID, dS), (*NOR, dN)]))
print('Pane_00 verts moved', shift_points('Pane_00', [(*MID, dS)]))
print('Header verts moved', shift_points('Header', [(*NOR, dN)]))


def cube(rel, y0, y1):  # collider cube (local translate / scale ops under the v2 transform): new local span y0..y1
    p = src.GetPrimAtPath(f'{B}/Collision/{rel}')
    t = p.GetAttribute('xformOp:translate').Get(); s = p.GetAttribute('xformOp:scale').Get()
    o = ost.OverridePrim(p.GetPath())
    o.CreateAttribute('xformOp:translate', Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(t[0], (y0 + y1) / 2, t[2]))
    o.CreateAttribute('xformOp:scale', Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(s[0], abs(y1 - y0), s[2]))
    return t[1] - s[1] / 2, t[1] + s[1] / 2


for rel, d in [('glass_post_G_CareRoomWest_0_16850_316', dS), ('glass_post_G_CareRoomWest_1_16850_318', dS),
               ('glass_post_G_CareRoomWest_1_18300_319', dN)]:
    p = src.GetPrimAtPath(f'{B}/Collision/{rel}'); t = p.GetAttribute('xformOp:translate').Get(); s = p.GetAttribute('xformOp:scale').Get()
    cube(rel, t[1] - s[1] / 2 + d, t[1] + s[1] / 2 + d)
a0, a1 = cube('glass_G_CareRoomWest_0_317', 0, 0)              # read span, then set
cube('glass_G_CareRoomWest_0_317', a0, a1 + dS)
a0, a1 = cube('doorway_head_G_CareRoomWest_1_320', 0, 0)
cube('doorway_head_G_CareRoomWest_1_320', a0 + dS, a1 + dN)
a0, a1 = cube('glass_header_G_CareRoomWest_314', 0, 0)
cube('glass_header_G_CareRoomWest_314', a0, a1 + dN)

# kitchen: wall_052 (mesh without ops, collider with ops; parents identity) -> world translate prepended
W_TARGET = 11.500 + 1.210  # 2026-12-02 (user): tape 121.0 cm from the flush counter Section_2 north end (y 11.500), was 12.705 = 120.5 cm. Scan variant: passage-side (outer) edge of the scan band: 5th percentile (x -0.45..0.10, z 0.3-2.2), user 12-01; band median was 12.7146
cur_w = world_range(f'{B}/Walls/wall_052')[0][1]
dW = W_TARGET - cur_w
for path in (f'{B}/Walls/wall_052', f'{B}/Collision/wall_052_52'):
    p = src.GetPrimAtPath(path); old = list(p.GetAttribute('xformOpOrder').Get() or [])
    x = UsdGeom.Xformable(ost.OverridePrim(p.GetPath()))
    x.AddTranslateOp(opSuffix='entrance').Set(Gf.Vec3d(0, dW, 0))
    x.GetXformOpOrderAttr().Set(['xformOp:translate:entrance'] + old)
print(f'wall_052 south face {cur_w:.4f} -> {W_TARGET} ({dW * 100:+.2f} cm)')
# proposal 1 (user 2026-12-01): the bar counter Section_2 north end as ONE plane at the scan face (y 11.502 -> 11.500).
# main builds the 3 cm top slab 1.5 cm larger than the body (08_building_v3_usd.py buffer 0.015) and the collider at the
# body size, so the top ended at 11.495 and the body + collider at 11.480; the real counter is flush (scan 11.502 at all
# heights). The wall stays (W_TARGET above).
COUNTER_N = 11.500
sec = src.GetPrimAtPath(f'{B}/Fixtures/U_table_north_bar/Section_2')
v = np.array(UsdGeom.Mesh(sec).GetPointsAttr().Get(), dtype=np.float64)   # world == local for this prim
kn = v[:, 1] > 11.47                                                        # the north-end vertices (11.480 body, 11.495 top)
v[kn, 1] = COUNTER_N
mo = UsdGeom.Mesh(ost.OverridePrim(sec.GetPath())); mo.CreatePointsAttr([Gf.Vec3f(*x) for x in v])
mo.CreateExtentAttr([Gf.Vec3f(*v.min(0)), Gf.Vec3f(*v.max(0))])
cp = src.GetPrimAtPath(f'{B}/Collision/U_table_north_bar_2_323')
t = cp.GetAttribute('xformOp:translate').Get(); sc = cp.GetAttribute('xformOp:scale').Get()
y0 = t[1] - sc[1] / 2
oc = ost.OverridePrim(cp.GetPath())
oc.CreateAttribute('xformOp:translate', Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(t[0], (y0 + COUNTER_N) / 2, t[2]))
oc.CreateAttribute('xformOp:scale', Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(sc[0], COUNTER_N - y0, sc[2]))
print(f'counter Section_2 north end: {int(kn.sum())} vertices -> y {COUNTER_N}, collider {y0 + sc[1]:.3f} -> {COUNTER_N}')
# 2026-12-02: the two remaining walls (free-space check) are recesses up to ~2.1 m that main's gap filler covered from floor
# to ceiling (P2-DX 08_building_v3_usd.py gap closing: pieces 0..H_TOP, thickness of the neighbour). Each piece is split at
# the step height: the original prim keeps the upper part, an internal-reference copy "<name>_lower" is the lower part;
# x faces from the FJD scan (histogram peaks, y band of the recess). Colliders split the same way.
#   (W1 gap_fill_159 is not a wall but the closed south leaf of the double door: see the door block below)
#   W2 gap_fill_166 + wall_fill_072 (hall east wall recess): below 2.12 m hall face 6.105 (gap_fill_166 keeps its east
#      face 6.220, wall_fill_072 has no lower part); above: hall face 5.945
def _to_local(prim, xw, yw, zw):
    M = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(prim)); Mi = np.linalg.inv(M)
    return (np.array([xw, yw, zw, 1.0]) @ Mi)[0]


def split_piece(name, zs, upper, lower):
    p = src.GetPrimAtPath(f'{B}/Walls/{name}'); v0 = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=np.float64)
    yc, xlo, xhi = v0[:, 1].mean(), v0[:, 0].min(), v0[:, 0].max()
    def faces(v, xw):  # move the west / east vertex columns to the given world x
        v = v.copy()
        if xw is not None:
            w, e = _to_local(p, xw[0], yc, 1.0), _to_local(p, xw[1], yc, 1.0)
            v[np.isclose(v[:, 0], xlo, atol=1e-3), 0] = w; v[np.isclose(v[:, 0], xhi, atol=1e-3), 0] = e
        return v
    vu = faces(v0, upper); vu[vu[:, 2] < 0.01, 2] = zs
    mo = UsdGeom.Mesh(ost.OverridePrim(p.GetPath())); mo.CreatePointsAttr([Gf.Vec3f(*x) for x in vu])
    mo.CreateExtentAttr([Gf.Vec3f(*vu.min(0)), Gf.Vec3f(*vu.max(0))])
    col = [c for c in src.GetPrimAtPath(f'{B}/Collision').GetChildren() if c.GetName().startswith(name + '_')][0]
    t = col.GetAttribute('xformOp:translate').Get(); sc = col.GetAttribute('xformOp:scale').Get()
    def cbox(path_prim, xw, z0, z1):
        cx0, cx1 = (t[0] - sc[0] / 2, t[0] + sc[0] / 2)
        if xw is not None: cx0, cx1 = (t[0] + sc[0] * _to_local(col, w, t[1], 1.0) for w in xw)   # unit cube -> op frame
        o = ost.GetPrimAtPath(path_prim) or ost.OverridePrim(path_prim)
        o.CreateAttribute('xformOp:translate', Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d((cx0 + cx1) / 2, t[1], (z0 + z1) / 2))
        o.CreateAttribute('xformOp:scale', Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(abs(cx1 - cx0), sc[1], z1 - z0))
    top = t[2] + sc[2] / 2
    cbox(col.GetPath(), upper, zs, top)
    if lower is None: return
    lp = ost.DefinePrim(f'{B}/Walls/{name}_lower'); lp.GetReferences().AddInternalReference(p.GetPath())
    vl = faces(v0, lower); vl[vl[:, 2] > 0.01, 2] = zs
    ml = UsdGeom.Mesh(lp); ml.CreatePointsAttr([Gf.Vec3f(*x) for x in vl]); ml.CreateExtentAttr([Gf.Vec3f(*vl.min(0)), Gf.Vec3f(*vl.max(0))])
    lc = ost.DefinePrim(str(col.GetPath()) + '_lower'); lc.GetReferences().AddInternalReference(col.GetPath())
    cbox(lc.GetPath(), lower, 0.0, zs)
    print(f'recess: {name} split at z {zs}: upper x {upper}, lower x {lower}')



# 2026-12-02 (user): care room east double door Door_00. main put the clear opening at y 17.300..18.880; the scan shows the closed
# south leaf 16.42..17.26, the open doorway 17.26..18.10 and the north leaf swung open on the corridor side: clear 16.42..18.10
# (leaf 0.84 m). 18.10..18.88 is wall. Leaf x: scan 3.757..3.797 (main 3.705..3.755).
OLD_S, OLD_N, NEW_S, NEW_N = 17.300, 18.880, 16.420, 18.100
X_LEAF = 0.0495
xc = UsdGeom.XformCache()


def remap(y):
    y = np.asarray(y, dtype=np.float64)
    return np.where(y <= OLD_S + .01, y + NEW_S - OLD_S, np.where(y >= OLD_N - .01, y + NEW_N - OLD_N,
                    NEW_S + (y - OLD_S) * (NEW_N - NEW_S) / (OLD_N - OLD_S)))


def mesh_world(rel, fn):  # edit the points in world coordinates, write local points + extent
    p = src.GetPrimAtPath(f'{B}/{rel}'); M = np.array(xc.GetLocalToWorldTransform(p))
    v = np.c_[np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=np.float64), np.ones(len(UsdGeom.Mesh(p).GetPointsAttr().Get()))]
    w = fn((v @ M)[:, :3].copy()); l = (np.c_[w, np.ones(len(w))] @ np.linalg.inv(M))[:, :3]
    mo = UsdGeom.Mesh(ost.OverridePrim(p.GetPath())); mo.CreatePointsAttr([Gf.Vec3f(*x) for x in l])
    mo.CreateExtentAttr([Gf.Vec3f(*l.min(0)), Gf.Vec3f(*l.max(0))])


def box_world(rel, x=None, y=None, z=None):  # collider cube: new world spans (None = keep)
    p = src.GetPrimAtPath(f'{B}/Collision/{rel}'); M = np.array(xc.GetLocalToWorldTransform(p)); Mi = np.linalg.inv(M)
    t = np.array(p.GetAttribute('xformOp:translate').Get()); sc = np.array(p.GetAttribute('xformOp:scale').Get())
    a, b = world_range(f'{B}/Collision/{rel}'); a, b = np.array(a), np.array(b)
    ends = np.array([[u if u is not None else (a[i], b[i]) for i, u in enumerate((x, y, z))]][0], dtype=np.float64)
    c0, c1 = ends[:, 0], ends[:, 1]
    cen = (np.r_[(c0 + c1) / 2, 1] @ Mi)[:3]; ratio = (c1 - c0) / (b - a)
    o = ost.OverridePrim(p.GetPath())
    o.CreateAttribute('xformOp:translate', Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*(t + cen * sc)))
    o.CreateAttribute('xformOp:scale', Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*(sc * ratio)))


def set_ends(lo, hi, y0, y1):  # move the vertices at the south (lo) / north (hi) world end
    def f(w):
        k0, k1 = np.abs(w[:, 1] - lo) < 0.02, np.abs(w[:, 1] - hi) < 0.02
        w[k0, 1] = y0; w[k1, 1] = y1; return w
    return f


mesh_world('Walls/wall_020', set_ends(18.880, 23.0, NEW_N, 23.0)); box_world('wall_020_20', y=(NEW_N, 23.0))
mesh_world('Walls/header_074', set_ends(17.300, 18.881, NEW_S, NEW_N)); box_world('header_074_74', y=(NEW_S, NEW_N))


def jamb(w):
    w = set_ends(16.341, 17.321, 16.316, NEW_S)(w); mid = w[:, 0].mean(); k = w[:, 0] < mid; w[k, 0] = 3.640; w[~k, 0] = 3.800; return w


mesh_world('Walls/gap_fill_159', jamb); box_world('gap_fill_159_159', x=(3.640, 3.800), y=(16.316, NEW_S))


def ymap(dx):
    def f(w): w[:, 1] = remap(w[:, 1]); w[:, 0] += dx; return w
    return f


mesh_world('Openings/Doors/Door_00/Frame', ymap(0.0))
for leaf in ('Leaf0', 'Leaf1'): mesh_world(f'Openings/Doors/Door_00/{leaf}', ymap(X_LEAF))
for rel in ('door_0_0_188', 'door_0_1_189'):
    a, b = world_range(f'{B}/Collision/{rel}')
    box_world(rel, x=(a[0] + X_LEAF, b[0] + X_LEAF), y=tuple(remap([a[1], b[1]])))


def base(w):  # baseboards (one merged mesh, no collider): the two south strips ran to the old frame (17.24) across the new
    k = (w[:, 0] > 3.58) & (w[:, 0] < 3.84) & (w[:, 2] < 0.1)        # doorway -> cut to the jamb; north strips 18.94 -> new frame 18.16
    ks, kn = k & (np.abs(w[:, 1] - 17.24) < 0.01), k & (np.abs(w[:, 1] - 18.94) < 0.01)
    w[ks, 1] = 16.33; w[kn, 1] = 18.16; print('baseboard vertices: south', int(ks.sum()), 'north', int(kn.sum())); return w


mesh_world('Baseboards/Baseboards_kitchen', base)
print(f'Door_00: clear y {OLD_S}..{OLD_N} -> {NEW_S}..{NEW_N}')

split_piece('gap_fill_166', 2.12, (5.945, 6.220), None)
split_piece('wall_fill_072', 2.12, (5.945, 6.102), None)

# 2026-12-02 (user photo): W2 is the STAIRS fire door (single leaf, always closed -> not in the 'doors' variant). Scan: recess
# y 6.47..7.47 (jamb middle), leaf face x 6.085 (low) .. 6.109 (high) -> 6.097, top 2.12. Sizes of bar / closer / sign: from
# the photo, approximate. main's jog piece 151 covered the north 10 cm of the door -> reduced to the north jamb.
D_S, D_N, D_X = 6.51, 7.43, 6.097
mesh_world('Walls/gap_fill_jog_151', set_ends(7.331, 7.444, D_N, 7.46)); box_world('gap_fill_jog_151_151', y=(D_N, 7.46))


def lintel_north(w):
    w[:, 2] = np.where(w[:, 2] < 0.01, 2.12, w[:, 2])
    mid = w[:, 0].mean(); west = w[:, 0] < mid; w[west, 0], w[~west, 0] = 5.945, 6.220
    w[w[:, 1] > 7.0, 1] = D_N; return w


mesh_world('Walls/gap_fill_166', lintel_north); box_world('gap_fill_166_166', x=(5.945, 6.220), y=(6.5125, D_N), z=(2.12, 2.7437))
DD = f'{B}/Openings/Doors/Door_02_stairs'
UsdGeom.Xform.Define(ost, DD)


def part(name, lo, hi, look):
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    m = UsdGeom.Mesh.Define(ost, f'{DD}/{name}')
    m.CreatePointsAttr([Gf.Vec3f(x, y, z) for z in (z0, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
    m.CreateFaceVertexCountsAttr([4] * 6)
    m.CreateFaceVertexIndicesAttr([0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7])
    m.CreateSubdivisionSchemeAttr('none'); m.CreateExtentAttr([Gf.Vec3f(*lo), Gf.Vec3f(*hi)])
    m.GetPrim().AddAppliedSchema('MaterialBindingAPI')
    m.GetPrim().CreateRelationship('material:binding', False).SetTargets([f'{B}/Looks/{look}'])


part('Leaf', (D_X, D_S + .004, .010), (D_X + .045, D_N - .004, 2.075), 'door_leaf')
part('Frame_S', (5.930, 6.468, 0.0), (6.140, D_S, 2.12), 'door_frame')
part('Frame_N', (5.930, D_N, 0.0), (6.140, 7.472, 2.12), 'door_frame')
part('Frame_Top', (5.930, 6.468, 2.08), (6.140, 7.472, 2.13), 'door_frame')
part('Threshold', (6.040, D_S, 0.0), (6.140, D_N, .010), 'door_handle')
part('PushBar', (D_X - .06, D_S + .06, .95), (D_X - .025, D_N - .12, 1.00), 'door_handle')
part('PushBar_Latch', (D_X - .07, D_S + .01, .90), (D_X, D_S + .07, 1.07), 'door_handle')
part('PushBar_End', (D_X - .06, D_N - .17, .95), (D_X, D_N - .12, 1.00), 'door_handle')
part('Closer', (D_X - .06, D_N - .34, 1.96), (D_X, D_N - .04, 2.03), 'door_handle')
part('Sign', (D_X - .003, 6.91, 1.55), (D_X, 7.03, 1.67), 'baseboard')
w32 = src.GetPrimAtPath(f'{B}/Collision/wall_032_32')
dc = ost.DefinePrim(f'{B}/Collision/door_2_stairs'); dc.GetReferences().AddInternalReference(w32.GetPath())
dc.CreateAttribute('xformOp:translate', Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d((D_X + 6.22) / 2, (D_S + D_N) / 2, 1.06))
dc.CreateAttribute('xformOp:scale', Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(6.22 - D_X, D_N - D_S, 2.12))
dc.CreateAttribute('semantics:labels:class', Sdf.ValueTypeNames.TokenArray).Set(['door'])


_base1 = base


def base2(w):  # both doors edit the same merged baseboard mesh
    w = _base1(w); lowk = w[:, 2] < 0.1
    k = lowk & (w[:, 0] > 6.08) & (w[:, 0] < 6.105) & (w[:, 1] > 6.5) & (w[:, 1] < 7.35)   # strip across the door -> inside the wall
    j = lowk & (w[:, 0] > 5.92) & (w[:, 0] < 5.945) & (w[:, 1] > 7.32) & (w[:, 1] < 7.46)  # jog strips -> the north jamb
    w[k] = (6.16, 6.9, 0.02); w[j & (w[:, 1] < 7.35), 1] = 7.472; w[j & (w[:, 1] < 7.46) , 1] = 7.472
    js = lowk & (w[:, 0] > 5.92) & (w[:, 0] < 5.945) & (w[:, 1] > 6.465) & (w[:, 1] < 6.53); w[js, 1] = 6.468
    for i in range(len(w) // 24):   # 24 vertices per strip: the ones that cross the doorway (fill 072 / 166 strips) -> inside the wall
        b = w[i * 24:i * 24 + 24]
        if b[:, 0].min() > 5.9 and b[:, 0].max() < 6.1 and b[:, 1].min() < 6.6 and b[:, 1].max() > 7.3 and b[:, 1].min() > 6.4 and b[:, 1].max() < 7.5:
            w[i * 24:i * 24 + 24] = (6.16, 6.9, 0.02); print('baseboard W2 strip removed', i)
    print('baseboard W2: removed', int(k.sum()), 'jog N', int(j.sum()), 'jog S', int(js.sum())); return w


mesh_world('Baseboards/Baseboards_kitchen', base2)

# 2026-12-02 (user photo): second STAIRS fire door, hall east wall just north of the restroom corridor. Scan: recess y -12.75..-11.75,
# leaf face x 6.043, top ~2.11, wall face 5.895 above it and 5.888 south of it (main had the whole piece, floor to ceiling, at
# x 6.036 / 6.054). Latch on the north (left when facing it), closer on the south. Always closed.
E_S, E_N, E_X = -12.71, -11.79, 6.043


def lintel2(w):
    w[:, 2] = np.where(w[:, 2] < 0.01, 2.12, w[:, 2]); mid = w[:, 0].mean(); west = w[:, 0] < mid
    w[west, 0], w[~west, 0] = 5.895, 6.169
    n = w[:, 1] > w[:, 1].mean(); w[n, 1], w[~n, 1] = -11.70, -12.74; return w


mesh_world('Walls/wall_fill_073', lintel2); box_world('wall_fill_073_73', x=(5.895, 6.169), y=(-12.74, -11.70), z=(2.12, 2.7437))


def south_wall(w):
    west = w[:, 0] < w[:, 0].mean(); w[west, 0], w[~west, 0] = 5.888, 6.174
    n = w[:, 1] > w[:, 1].mean(); w[n, 1], w[~n, 1] = -12.74, -13.43; return w


mesh_world('Walls/gap_fill_165', south_wall); box_world('gap_fill_165_165', x=(5.888, 6.174), y=(-13.43, -12.74))
mesh_world('Walls/wall_024', set_ends(-11.663, -4.929, -11.76, -4.929)); box_world('wall_024_24', y=(-11.76, -4.929))
DD = f'{B}/Openings/Doors/Door_03_stairs'
UsdGeom.Xform.Define(ost, DD)
part('Leaf', (E_X, E_S + .004, .010), (E_X + .045, E_N - .004, 2.075), 'door_leaf')
part('Frame_S', (5.878, -12.752, 0.0), (6.090, E_S, 2.12), 'door_frame')
part('Frame_N', (5.878, E_N, 0.0), (6.090, -11.748, 2.12), 'door_frame')
part('Frame_Top', (5.878, -12.752, 2.08), (6.090, -11.748, 2.13), 'door_frame')
part('Threshold', (5.990, E_S, 0.0), (6.090, E_N, .010), 'door_handle')
part('PushBar', (E_X - .06, E_S + .12, .95), (E_X - .025, E_N - .06, 1.00), 'door_handle')
part('PushBar_Latch', (E_X - .07, E_N - .07, .90), (E_X, E_N - .01, 1.07), 'door_handle')
part('PushBar_End', (E_X - .06, E_S + .12, .95), (E_X, E_S + .17, 1.00), 'door_handle')
part('Closer', (E_X - .06, E_S + .04, 1.96), (E_X, E_S + .34, 2.03), 'door_handle')
part('Sign', (E_X - .003, -12.31, 1.55), (E_X, -12.19, 1.67), 'baseboard')
dc = ost.DefinePrim(f'{B}/Collision/door_3_stairs'); dc.GetReferences().AddInternalReference(w32.GetPath())
dc.CreateAttribute('xformOp:translate', Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d((E_X + 6.169) / 2, (E_S + E_N) / 2, 1.06))
dc.CreateAttribute('xformOp:scale', Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(6.169 - E_X, E_N - E_S, 2.12))
dc.CreateAttribute('semantics:labels:class', Sdf.ValueTypeNames.TokenArray).Set(['door'])


def base3(w):
    w = base2(w)
    for i in range(len(w) // 24):
        b = w[i * 24:i * 24 + 24]; lo, hi = b.min(0), b.max(0)
        near = lambda q, r: np.allclose(q, r, atol=0.012)
        if near(lo[:2], (6.042, -12.682)) and near(hi[:2], (6.054, -11.692)): b[:] = (6.10, -12.2, 0.02); print('door 3: strip removed', i)
        elif near(lo[:2], (6.042, -13.277)) and near(hi[:2], (6.054, -12.677)):
            b[:, 0] += 5.882 - b[:, 0].mean(); b[b[:, 1] > -12.9, 1] = -12.752; b[b[:, 1] < -13.2, 1] = -13.43; print('door 3: strip moved', i)
        elif near(hi[1], -4.929) and near(lo[1], -11.663): b[b[:, 1] < -11.6, 1] = -11.748; print('door 3: strip extended', i)
    return w


mesh_world('Baseboards/Baseboards_kitchen', base3)

# 2026-12-02 (user photo): outdoor-unit room door (lever handle on the north = left side, no bar / closer), corridor east wall by
# the window. Scan: opening y 19.22..20.12, leaf face x 6.25, top 2.11, wall face above 6.046. Not in the 'doors' variant (closed).
H_S, H_N, H_X, H_T = 19.26, 20.08, 6.247, 2.11
split_piece('wall_fill_067', H_T, (6.060, 6.250), None)


def lintel3(w):
    w[:, 2] = np.where(w[:, 2] < 0.01, H_T, w[:, 2]); n = w[:, 1] > w[:, 1].mean(); w[~n, 1] = 19.256; return w


mesh_world('Walls/gap_fill_168', lintel3); box_world('gap_fill_168_168', y=(19.256, 20.109), z=(H_T, 2.7437))
mesh_world('Walls/gap_fill_jog_152', set_ends(19.250, 19.304, 19.250, H_S)); box_world('gap_fill_jog_152_152', y=(19.250, H_S))
mesh_world('Walls/gap_fill_jog_153', set_ends(20.104, 20.140, H_N, 20.140)); box_world('gap_fill_jog_153_153', y=(H_N, 20.140))
DD = f'{B}/Openings/Doors/Door_04_outdoor_unit'
UsdGeom.Xform.Define(ost, DD)
part('Leaf', (H_X, H_S + .004, .010), (H_X + .045, H_N - .004, 2.065), 'door_leaf')
part('Frame_S', (6.034, 19.222, 0.0), (6.300, H_S, H_T), 'door_frame')
part('Frame_N', (6.034, H_N, 0.0), (6.300, 20.118, H_T), 'door_frame')
part('Frame_Top', (6.034, 19.222, 2.07), (6.300, 20.118, H_T + .01), 'door_frame')
part('Threshold', (6.190, H_S, 0.0), (6.300, H_N, .010), 'door_handle')
part('Lever_Rose', (H_X - .012, H_N - .085, .92), (H_X, H_N - .035, .98), 'door_handle')
part('Lever', (H_X - .055, H_N - .18, .94), (H_X - .012, H_N - .05, .96), 'door_handle')
part('Sign', (H_X - .003, 19.61, 1.55), (H_X, 19.73, 1.67), 'baseboard')
dc = ost.DefinePrim(f'{B}/Collision/door_4_outdoor_unit'); dc.GetReferences().AddInternalReference(w32.GetPath())
dc.CreateAttribute('xformOp:translate', Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d((H_X + 6.372) / 2, (H_S + H_N) / 2, H_T / 2))
dc.CreateAttribute('xformOp:scale', Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(6.372 - H_X, H_N - H_S, H_T))
dc.CreateAttribute('semantics:labels:class', Sdf.ValueTypeNames.TokenArray).Set(['door'])

# 2026-12-02 (user): the wall under the corridor window to its scan face y 20.92 (main 21.116; ledge 21.096 -> flush 20.92) and, as in
# the scan, across the whole corridor (x 3.819..6.05; main left the pier and the strip east of 5.831 open)
W_FACE = 20.920


def sill(x0, x1, y_old):
    def f(w):
        e = w[:, 0] > w[:, 0].mean(); w[~e, 0], w[e, 0] = x0, x1; w[np.abs(w[:, 1] - y_old) < 0.01, 1] = W_FACE; return w
    return f


for nm, i, y_old in (('sill_wall', 0, 21.116), ('sill_ledge', 1, 21.096)):
    for k, x0, x1 in ((134 + i, 3.819, 4.831), (139 + i, 4.831, 6.050)):
        mesh_world(f'Walls/{nm}_{k}', sill(x0, x1, y_old)); box_world(f'{nm}_{k}_{k}', x=(x0, x1), y=(W_FACE, 21.471))


def base4(w):
    w = base3(w)
    for i, act in {52: 'x', 104: 'x', 160: 'x', 139: 'x', 140: 'x', 172: 'x', 174: 'x', 47: 'n', 159: 'n', 49: 's', 127: 'w', 129: 'e'}.items():
        b = w[i * 24:i * 24 + 24]
        if act == 'x': b[:] = (6.30, 19.7, 0.02) if i not in (172, 174) else (4.78, 21.3, 0.02)
        elif act == 'n': assert abs(b[:, 1].max() - 19.255) < .01; b[b[:, 1] > 19.2, 1] = 19.222
        elif act == 's': assert abs(b[:, 1].min() - 20.135) < .01; b[b[:, 1] < 20.2, 1] = 20.118
        else:
            assert abs(b[:, 1].min() - 21.104) < .01; b[:, 1] -= 21.116 - W_FACE; e = b[:, 0] > b[:, 0].mean()
            b[~e, 0], b[e, 0] = (3.819, 4.831) if act == 'w' else (4.831, 6.050)
    return w


mesh_world('Baseboards/Baseboards_kitchen', base4)


# 2026-12-02 (user tape): desk 110 x 60 cm at the north end of the east corridor, 50.5 cm from the left (west) wall. 60 cm across,
# 110 cm toward the window; front edge from the scan y 19.82 (back 20.92 = scan window wall face). Same desk asset as Scan_Desk6_1.
WALL_W = world_range(f'{B}/Walls/wall_020')[1][0]   # corridor face of wall_020 (x 3.819)
F = '/DX_Hub_Building_add_obj/Furniture/Hall'
dk = ost.DefinePrim(f'{F}/Scan_CorridorDesk_1'); dk.GetReferences().AddInternalReference(f'{F}/Scan_Desk6_1')
dk.CreateAttribute('xformOp:translate', Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(WALL_W + 0.505 + 0.30, 19.82 + 0.55, 0.0))
dk.CreateAttribute('xformOp:rotateZ', Sdf.ValueTypeNames.Float).Set(90.0)
dk.CreateAttribute('xformOp:scale', Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(1.10 / 1.80, 0.60 / 0.80, 1.0))

# 2026-12-02 (user tape at the foot of the walls): west office under-window wall to 830.0 cm from the care room west entrance corner
# (x -4.366 -> -12.666; main -12.806, scan -12.69..-12.67) and north under-window wall to 656.0 cm from the column north face
# (y 14.524 -> 21.084; main 21.116, scan ~21.09). Ledges keep 2 cm in front. Desks that stood against them move with the wall.
WW, NW = -12.666, 21.092   # S3B 656.0 from the column face at x -12.0 (y 14.532); scan 21.09


def set_face(ax, old, new, others=()):
    def f(w):
        w[np.abs(w[:, ax] - old) < 0.008, ax] = new
        for a, lo, nlo in others: w[np.abs(w[:, a] - lo) < 0.008, a] = nlo
        return w
    return f


mesh_world('Walls/sill_wall_114', set_face(0, -12.806, WW, [(1, 14.557, 14.530)])); box_world('sill_wall_114_114', x=(-13.131, WW), y=(14.530, 20.590))
mesh_world('Walls/sill_ledge_115', set_face(0, -12.786, WW + .02, [(1, 14.557, 14.530)])); box_world('sill_ledge_115_115', x=(-13.131, WW + .02), y=(14.530, 20.457))
mesh_world('Walls/sill_wall_119', set_face(1, 21.116, NW)); box_world('sill_wall_119_119', y=(NW, 21.471))
mesh_world('Walls/sill_ledge_120', set_face(1, 21.096, NW - .02)); box_world('sill_ledge_120_120', y=(NW - .02, 21.471))


def base5(w):
    w = base4(w)
    for i, ax, d in ((123, 0, WW + 12.806), (169, 0, WW + 12.806), (124, 1, NW - 21.116)): w[i * 24:i * 24 + 24, ax] += d
    return w


mesh_world('Baseboards/Baseboards_kitchen', base5)
for names, ax, edge in ((('OfficeDesk_1', 'OfficeDesk_2', 'Scan_OfficeDesk_4', 'Scan_OfficeDesk_5'), 0, WW + .004),
                        (('OfficeDesk_4', 'OfficeDesk_6', 'OfficeDesk_8', 'OfficeDesk_10'), 1, NW - .004)):
    for nm in names:
        q = src.GetPrimAtPath(f'{F}/{nm}'); a, b = world_range(f'{F}/{nm}')
        d = edge - a[0] if ax == 0 else edge - b[1]
        t = Gf.Vec3d(*q.GetAttribute('xformOp:translate').Get()); t[ax] += d
        ost.OverridePrim(q.GetPath()).CreateAttribute('xformOp:translate', Sdf.ValueTypeNames.Double3).Set(t)
        print(f'desk moved: {nm} {"xy"[ax]} {d * 100:+.1f} cm')

# 2026-12-02 (user ok: rest of the wall faces to the scan where > 2 cm, taped places untouched). Under-window walls: care room tilted
# y 21.066 (x 0.281) .. 21.028 (x 3.681); north middle 21.088; hall west tilted x -12.772 (y 5.607) .. -12.722 (y 13.607); east
# corridor end 12.537. Mullion piers 179 / 180 back to y 21.380. gap_fill_161 west face 5.840.


def tilted(ax, old, e0, f0, e1, f1, extra):   # front face (coordinate ax == old) -> f0 at the end e0, f1 at e1 (other axis); extra = ledge overhang
    def f(w):
        q = 1 - ax; k = np.abs(w[:, ax] - old) < 0.008
        w[k, ax] = f0 + (w[k, q] - e0) * (f1 - f0) / (e1 - e0) + extra; return w
    return f


def box_tilted(rel, ax, back, e0, f0, e1, f1, extra, z):   # collider with the tilted front face: rotated box through the front face
    q = src.GetPrimAtPath(f'{B}/Collision/{rel}'); f0, f1 = f0 + extra, f1 + extra
    fc = (f0 + f1) / 2; th = abs(fc - back); L = abs(e1 - e0); sl = (f1 - f0) / (e1 - e0)
    c = [0, 0]; c[ax] = (fc + back) / 2; c[1 - ax] = (e0 + e1) / 2
    ang = np.degrees(np.arctan(sl)) * (-1 if ax == 0 else 1)
    o = ost.OverridePrim(q.GetPath())
    o.CreateAttribute('xformOp:translate', Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(c[0], c[1], (z[0] + z[1]) / 2))
    o.CreateAttribute('xformOp:rotateZ', Sdf.ValueTypeNames.Float).Set(float(ang))
    sz = [0, 0, z[1] - z[0]]; sz[ax] = th; sz[1 - ax] = L
    o.CreateAttribute('xformOp:scale', Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*[float(v) for v in sz]))
    o.CreateAttribute('xformOpOrder', Sdf.ValueTypeNames.TokenArray, False, Sdf.VariabilityUniform).Set(['xformOp:translate', 'xformOp:rotateZ', 'xformOp:scale'])


T129, T109 = (0.281, 21.066, 3.681, 21.028), (5.607, -12.7744, 13.607, -12.7244)   # tape S1 1206 / D1 67.7 / D2 70.5 balanced (S1 1204.8); scan -12.772 .. -12.722
mesh_world('Walls/sill_wall_129', tilted(1, 21.116, *T129, 0)); box_tilted('sill_wall_129_129', 1, 21.471, *T129, 0, (0, .783))
mesh_world('Walls/sill_ledge_130', tilted(1, 21.096, *T129, -.02)); box_tilted('sill_ledge_130_130', 1, 21.471, *T129, -.02, (.783, .813))
mesh_world('Walls/sill_wall_124', set_face(1, 21.116, 21.088)); box_world('sill_wall_124_124', y=(21.088, 21.471))
mesh_world('Walls/sill_ledge_125', set_face(1, 21.096, 21.068)); box_world('sill_ledge_125_125', y=(21.068, 21.471))
mesh_world('Walls/sill_wall_079', set_face(0, 12.616, 12.537)); box_world('sill_wall_079_79', x=(12.537, 13.091))
mesh_world('Walls/sill_ledge_080', set_face(0, 12.597, 12.517)); box_world('sill_ledge_080_80', x=(12.517, 13.092))
for k in (179, 180): mesh_world(f'Walls/gap_fill_pier_{k}', set_face(1, 21.116, 21.380)); box_world(f'gap_fill_pier_{k}_{k}', y=(21.380, 21.721))
mesh_world('Walls/gap_fill_161', set_face(0, 5.928, 5.840)); box_world('gap_fill_161_161', x=(5.840, 6.048))


def base6(w):
    w = base5(w)
    for i, ax, d in ((125, 1, -.028), (113, 0, -.079), (165, 0, -.079), (153, 0, -.088)): w[i * 24:i * 24 + 24, ax] += d
    for i, ax, (e0, f0, e1, f1), old in ((126, 1, T129, 21.116), (122, 0, T109, -12.806)):
        b = w[i * 24:i * 24 + 24]; b[:, ax] += f0 + (b[:, 1 - ax] - e0) * (f1 - f0) / (e1 - e0) - old
    return w


mesh_world('Baseboards/Baseboards_kitchen', base6)
q = src.GetPrimAtPath('/DX_Hub_Building_add_obj/Furniture/CareRoom/Bed'); t = Gf.Vec3d(*q.GetAttribute('xformOp:translate').Get())
t[1] += 21.010 - world_range(str(q.GetPath()))[1][1]   # head end just before the ledge (21.008 + at the bed)
ost.OverridePrim(q.GetPath()).CreateAttribute('xformOp:translate', Sdf.ValueTypeNames.Double3).Set(t)

# 2026-12-02 (user: the tape is the reference): S2 1131, S4 801, S7' 281 cm. The 1.4-1.7 cm left are split over the two end faces (each
# within 1 cm of the scan): C01 east / north, C02 west, wall_054 south, wall_007 west, glass post D_GlassDoorCorridor_7 east.
H2 = 0.0085


def face_shift(rel, ax, hi, d):   # move the vertices on the high / low side of axis ax by d
    def f(w):
        m = (w[:, ax].max() + w[:, ax].min()) / 2; k = (w[:, ax] > m) if hi else (w[:, ax] < m); w[k, ax] += d; return w
    return f


def col_of(rel):   # collider whose box equals the mesh box
    a, b = (np.array(v) for v in world_range(f'{B}/{rel}'))
    for c in src.GetPrimAtPath(f'{B}/Collision').GetChildren():
        ca, cb = (np.array(v) for v in world_range(str(c.GetPath())))
        if np.abs(ca - a).max() < .02 and np.abs(cb - b).max() < .02: return c.GetName()
    raise RuntimeError(rel)


def faces_both(rel, moves):
    def f(w):
        for ax, hi, d in moves: w = face_shift(rel, ax, hi, d)(w)
        return w
    mesh_world(rel, f); cn = col_of(rel); a, b = (list(v) for v in world_range(f'{B}/Collision/{cn}'))
    for ax, hi, d in moves: (b if hi else a)[ax] += d
    box_world(cn, x=(a[0], b[0]), y=(a[1], b[1])); print('tape face:', rel, cn, moves)


faces_both('Columns/C01', [(0, True, H2), (1, True, H2)])
faces_both('Columns/C02', [(0, False, -H2)])
faces_both('Walls/wall_054', [(1, False, -H2)])
faces_both('Walls/wall_007', [(0, False, -.007)])


def post(w):
    k = (w[:, 1] > -4.03) & (w[:, 0] > -3.600); w[k, 0] += .007; print('glass post vertices', int(k.sum())); return w


mesh_world('Glass/D_GlassDoorCorridor/Frames', post)
a, b = world_range(f'{B}/Collision/glass_post_D_GlassDoorCorridor_7_m4000_286')
box_world('glass_post_D_GlassDoorCorridor_7_m4000_286', x=(a[0], b[0] + .007))

# 2026-12-02 (user: kitchen entrance 121.0): the south end of wall_008 stood 1 cm proud of wall_052 at the corner (scan 12.715): same plane
wa, wb = world_range(f'{B}/Walls/wall_008')
mesh_world('Walls/wall_008', set_ends(wa[1], wb[1], W_TARGET, wb[1])); box_world('wall_008_8', y=(W_TARGET, wb[1]))

# 2026-12-02 (user tape + photos): hall west window bay 109 / 110 / Window_06. Ledge front 3.5 cm in front of the wall, top 83 (kept 83.3),
# front board .69 - .833 (scan .66 - .80); from the ledge front: mullion 31.5, glass 44 (sash 34.5 not modelled apart). The window line is
# tilted like the wall (scan blind plane -13.059 .. -13.018). South ends reach the columns: 109 -> C01, 104 -> C00 (main left gaps after
# the columns moved to the scan).
def w109(y): return T109[1] + (y - T109[0]) * (T109[3] - T109[1]) / (T109[2] - T109[0])
OVER, MULL, GLAS, S109, S104 = .035, .315, .44, 5.555, -.150


def bay(old_front, extra, back=None, z_low=None, old_s=5.607, new_s=S109):
    def f(w):
        fr = np.abs(w[:, 0] - old_front) < 0.008; lo = np.abs(w[:, 1] - old_s) < 0.008; w[lo, 1] = new_s
        w[fr, 0] = w109(w[fr, 1]) + extra
        if back is not None: w[~fr, 0] = back
        if z_low is not None: w[w[:, 2] < 0.81, 2] = z_low
        return w
    return f


BACK109 = -13.230
TT = (S109, w109(S109), 13.607, w109(13.607))
mesh_world('Walls/sill_wall_109', bay(-12.806, 0)); box_tilted('sill_wall_109_109', 0, -13.131, *TT, 0, (0, .803))
mesh_world('Walls/sill_ledge_110', bay(-12.786, OVER, BACK109, .690)); box_tilted('sill_ledge_110_110', 0, BACK109, *TT, OVER, (.690, .833))


def window6(kind):
    def f(w):
        front = w109(w[:, 1]) + OVER
        if kind == 'Frame': w[:, 0] = np.where(w[:, 0] > -13.131, front - MULL, front - GLAS - .020)
        elif kind == 'Glass': w[:, 0] = np.where(w[:, 0] > -13.131, front - GLAS, front - GLAS - .008)
        else: w[:, 0] = front - MULL + .004 + (w[:, 0] + 13.084)
        return w
    return f


for kind in ('Frame', 'Glass', 'Blind_Down'): mesh_world(f'Openings/Windows/Window_06/{kind}', window6(kind))
box_tilted('window_glass_6_198', 0, w109(9.607) + OVER - GLAS - .008, 5.587, w109(5.587), 13.627, w109(13.627), OVER - GLAS, (.833, 2.522))
def ends104(w): w[np.abs(w[:, 1] + .093) < .008, 1] = S104; return w


for nm in ('sill_wall_104', 'sill_ledge_105'):
    mesh_world(f'Walls/{nm}', ends104); a, b = world_range(f'{B}/Walls/{nm}'); box_world(f'{nm}_{nm[-3:]}', y=(S104, b[1]))


def base7(w):
    w = base6(w)
    b = w[122 * 24:123 * 24]; k = np.abs(b[:, 1] - 5.607) < .01; b[k, 1] = S109; b[k, 0] += w109(S109) - w109(5.607)
    b = w[121 * 24:122 * 24]; b[np.abs(b[:, 1] + .093) < .01, 1] = S104
    return w


mesh_world('Baseboards/Baseboards_kitchen', base7)
lay.Save()

if os.path.exists(SCENE): os.remove(SCENE)
sl = Sdf.Layer.CreateNew(SCENE)
for p in ('./entrance_fix_tape.usda', './scanfit_building.usda', os.path.relpath(TWIN, HERE)): sl.subLayerPaths.append(p)
sl.defaultPrim = 'DX_Hub_Building_add_obj'
sl.documentation = 'Scene v2c 2026-12-02: base + FJD-scan-fitted building (scanfit_building.usda) + tape lengths, doorways and doors (entrance_fix_tape.usda).'
sl.Save()

chk = Usd.Stage.Open(SCENE); bc2 = UsdGeom.BBoxCache(0, ['default', 'render', 'guide', 'proxy'])
def cr(path):
    r = bc2.ComputeWorldBound(chk.GetPrimAtPath(path)).ComputeAlignedRange(); return r.GetMin(), r.GetMax()
w = (cr(f'{B}/Collision/glass_post_G_CareRoomWest_1_18300_319')[0][1] - cr(f'{B}/Collision/glass_post_G_CareRoomWest_0_16850_316')[1][1]) * 100
k = (cr(f'{B}/Walls/wall_052')[0][1] - cr(f'{B}/Fixtures/U_table_north_bar/Section_2')[1][1]) * 100
print(f'check: care room entrance {w:.1f} cm, kitchen entrance {k:.1f} cm')
