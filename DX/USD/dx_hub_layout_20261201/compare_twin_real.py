"""Building <-> FJD scan per element (walls / columns / glass, z 0.3-2.2 m, only the face the scanner saw), with a plan figure.
Per element: faces grouped by horizontal normal (8 directions), the seen face = the group with most model points within 5 cm
of the scan; median distance along that face's outward normal to the nearest scan point (<= 15 cm).
signed > 0: the real (scanned) surface stands in front of the model face, < 0: behind it. coverage < 30 %: not seen.
    python compare_twin_real.py SCENE.usda OUT_DIR [title]      (SCENE: main building, the 11-02 layout or dx_hub_scanfit.usda)
Writes OUT_DIR/twin_vs_real.json (per element), OUT_DIR/stats.json, OUT_DIR/plan.png."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from pxr import Usd, UsdGeom
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scanfit_common import BUILDING, load_scan, sample

scene, OUT = sys.argv[1], sys.argv[2]; title = sys.argv[3] if len(sys.argv) > 3 else os.path.basename(scene)
os.makedirs(OUT, exist_ok=True)
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
if os.path.exists(FONT):
    font_manager.fontManager.addfont(FONT); plt.rcParams['font.family'] = 'Noto Sans CJK JP'
plt.rcParams['axes.unicode_minus'] = False
S = load_scan(); tree = cKDTree(S)
st = Usd.Stage.Open(scene); cache = UsdGeom.XformCache(); rng = np.random.default_rng(0)

EL = []
for grp in ('Walls', 'Columns', 'Glass'):
    for c in st.GetPrimAtPath(f'{BUILDING}/{grp}').GetChildren():
        if not c.IsActive(): continue
        P, N = sample(c, rng, cache)
        if P is None: continue
        k = (P[:, 2] > 0.3) & (P[:, 2] < 2.2) & (np.abs(N[:, 2]) < 0.3); P, N = P[k], N[k]
        if len(P) < 20: continue
        d, i = tree.query(P, distance_upper_bound=0.15); ok = np.isfinite(d)
        ang = np.round(np.degrees(np.arctan2(N[:, 1], N[:, 0])) / 45) % 8
        best = None
        for a in np.unique(ang):
            g = ang == a
            if g.sum() < 20 or (g & ok).sum() < 20: continue
            sd = np.einsum('ij,ij->i', S[i[g & ok]] - P[g & ok], N[g & ok])
            c2 = {'n_close': int((g & (d < 0.05)).sum()), 'face_cov': float(np.mean(d[g] < 0.10)),
                  'signed_cm': float(np.median(sd)) * 100, 'mask': g, 'normal': N[g].mean(0)}
            if best is None or c2['n_close'] > best['n_close']: best = c2
        e = {'name': f'{grp}/{c.GetName()}', 'cx': float(P[:, 0].mean()), 'cy': float(P[:, 1].mean()),
             'seen': bool(best and best['face_cov'] >= 0.3)}
        if best:
            e.update(signed_cm=round(best['signed_cm'], 2), face_cov=round(best['face_cov'], 3),
                     nx=float(best['normal'][0]), ny=float(best['normal'][1]))
        EL.append((e, P[:, :2], best['mask'] if best else None))
json.dump([e for e, _, _ in EL], open(f'{OUT}/twin_vs_real.json', 'w'), indent=1, ensure_ascii=False)
seen = [e for e, _, _ in EL if e['seen']]
a = np.array([abs(e['signed_cm']) for e in seen])
stats = {'scene': os.path.relpath(scene, os.path.dirname(os.path.abspath(__file__))), 'n_seen': len(seen), 'n_unseen': len(EL) - len(seen),
         'mean_cm': round(float(a.mean()), 2), 'median_cm': round(float(np.median(a)), 2), 'max_cm': round(float(a.max()), 1),
         'bins_lt2_2to5_5to10_ge10': [int(((a >= lo) & (a < hi)).sum()) for lo, hi in [(0, 2), (2, 5), (5, 10), (10, 99)]]}
json.dump(stats, open(f'{OUT}/stats.json', 'w'), indent=1, ensure_ascii=False)

COL = [(2, '#2E8B57', '2 cm 미만'), (5, '#C9A227', '2 ~ 5 cm'), (10, '#7B2CBF', '5 ~ 10 cm'), (99, '#111111', '10 cm 이상')]
def colour(v):
    for hi, c, _ in COL:
        if v < hi: return c
sl = S[(S[:, 2] > 0.8) & (S[:, 2] < 1.8)]
bg = sl[rng.choice(len(sl), min(len(sl), 400000), replace=False)]
top = sorted([e for e in seen if abs(e['signed_cm']) >= 4.0], key=lambda e: -abs(e['signed_cm']))
fig, ax = plt.subplots(figsize=(15, 15), dpi=120)
ax.scatter(bg[:, 0], bg[:, 1], s=0.05, c='#BBBBBB', lw=0, rasterized=True)
for e, xy, m in EL:
    if not e['seen']: ax.scatter(xy[::3, 0], xy[::3, 1], s=0.3, c='#E2E2E2', lw=0, rasterized=True)
for e, xy, m in EL:
    if e['seen']: ax.scatter(xy[m][::2, 0], xy[m][::2, 1], s=1.2, c=colour(abs(e['signed_cm'])), lw=0, rasterized=True)
for j, e in enumerate(top):
    ax.annotate(f"{j + 1}", (e['cx'], e['cy']), xytext=(9, 9), textcoords='offset points', fontsize=11, weight='bold',
                bbox=dict(boxstyle='circle,pad=0.2', fc='white', ec='#7B2CBF'), arrowprops=dict(arrowstyle='-', color='#7B2CBF'))
ax.plot([-3.47], [14.51], marker='*', ms=16, color='#1F4E9C')
ax.annotate('로봇 책상', (-3.47, 14.51), xytext=(10, -14), textcoords='offset points', fontsize=11, color='#1F4E9C')
for hi, c, lab in COL: ax.scatter([], [], c=c, s=40, label=lab)
ax.scatter([], [], c='#E2E2E2', s=40, label='스캔에 안 보임 (스캔 안 한 방 · 가려짐)')
ax.scatter([], [], c='#BBBBBB', s=40, label='FJD 스캔 (높이 0.8 ~ 1.8 m)')
ax.legend(loc='lower left', fontsize=11, title='건물 ↔ 스캔 (스캐너가 본 면, 중앙값)', title_fontsize=11, framealpha=0.95)
ax.set_xlim(-16, 16); ax.set_ylim(-25, 25); ax.set_aspect('equal'); ax.grid(alpha=0.25)
ax.set_xlabel('x (m, 건물 좌표)'); ax.set_ylabel('y (m)')
ax.set_title(f"{title} ↔ FJD 스캔 — {stats['n_seen']}개: 평균 {stats['mean_cm']} cm, 중앙값 {stats['median_cm']} cm\n"
             f"2 cm 미만 {stats['bins_lt2_2to5_5to10_ge10'][0]} · 2~5 cm {stats['bins_lt2_2to5_5to10_ge10'][1]} · "
             f"5~10 cm {stats['bins_lt2_2to5_5to10_ge10'][2]} · 10 cm 이상 {stats['bins_lt2_2to5_5to10_ge10'][3]}  (번호 = 4 cm 이상)", fontsize=13)
fig.tight_layout(); fig.savefig(f'{OUT}/plan.png'); plt.close(fig)
print(json.dumps(stats, ensure_ascii=False))
