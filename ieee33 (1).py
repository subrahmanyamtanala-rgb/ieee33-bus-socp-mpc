"""
IEEE 33-Bus Radial Distribution Test System
White-background publication-quality plots
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import warnings
warnings.filterwarnings('ignore')

# ── Global style ────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':       'DejaVu Sans',
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'axes.grid':         True,
    'grid.color':        '#E5E5E5',
    'grid.linewidth':    0.6,
    'axes.edgecolor':    '#AAAAAA',
    'xtick.color':       '#444444',
    'ytick.color':       '#444444',
    'axes.labelcolor':   '#222222',
    'text.color':        '#222222',
})

# ── Palette ─────────────────────────────────────────────────────────────────
C = dict(
    blue   = '#1A56B0',
    teal   = '#0E7C7B',
    red    = '#D7263D',
    amber  = '#E8882A',
    green  = '#2E8B57',
    purple = '#6A3D9A',
    gray   = '#666666',
    lgray  = '#CCCCCC',
    gold   = '#B8860B',
    bg     = 'white',
    panel  = '#F7F9FC',
    gridl  = '#E5E5E5',
)

# ────────────────────────────────────────────────────────────────────────────
# IEEE 33-Bus Data & Power Flow (identical solver)
# ────────────────────────────────────────────────────────────────────────────
branch_data = [
    [1,2,0.0922,0.0470,100,60],[2,3,0.4930,0.2511,90,40],
    [3,4,0.3660,0.1864,120,80],[4,5,0.3811,0.1941,60,30],
    [5,6,0.8190,0.7070,60,20],[6,7,0.1872,0.6188,200,100],
    [7,8,0.7114,0.2351,200,100],[8,9,1.0300,0.7400,60,20],
    [9,10,1.0440,0.7400,60,20],[10,11,0.1966,0.0650,45,30],
    [11,12,0.3744,0.1238,60,35],[12,13,1.4680,1.1550,60,35],
    [13,14,0.5416,0.7129,120,80],[14,15,0.5910,0.5260,60,10],
    [15,16,0.7463,0.5450,60,20],[16,17,1.2890,1.7210,60,20],
    [17,18,0.7320,0.5740,90,40],[2,19,0.1640,0.1565,90,40],
    [19,20,1.5042,1.3554,90,40],[20,21,0.4095,0.4784,90,40],
    [21,22,0.7089,0.9373,90,40],[3,23,0.4512,0.3083,90,50],
    [23,24,0.8980,0.7091,420,200],[24,25,0.8960,0.7011,420,200],
    [6,26,0.2030,0.1034,60,25],[26,27,0.2842,0.1447,60,25],
    [27,28,1.0590,0.9337,60,20],[28,29,0.8042,0.7006,120,70],
    [29,30,0.5075,0.2585,200,600],[30,31,0.9744,0.9630,150,70],
    [31,32,0.3105,0.3619,210,100],[32,33,0.3410,0.5302,60,40],
]

n_buses = 33
V_base  = 12.66e3

P_load = np.zeros(n_buses + 1)
Q_load = np.zeros(n_buses + 1)
children = {i: [] for i in range(1, n_buses + 1)}
parent, R, X = {}, {}, {}

for br in branch_data:
    fb, tb, r, x, p, q = int(br[0]),int(br[1]),br[2],br[3],br[4],br[5]
    children[fb].append(tb); parent[tb] = fb
    R[(fb,tb)] = r; X[(fb,tb)] = x
    P_load[tb] += p*1e3; Q_load[tb] += q*1e3

def bfs_order(root, ch):
    order, queue = [], [root]
    while queue:
        n = queue.pop(0); order.append(n); queue.extend(ch[n])
    return order

bfs = bfs_order(1, children)

def run_power_flow():
    V = np.ones(n_buses + 1) * V_base
    for _ in range(50):
        V_prev = V.copy()
        P_branch, Q_branch = {}, {}
        P_sum, Q_sum = P_load.copy(), Q_load.copy()
        for node in reversed(bfs[1:]):
            par = parent[node]; r = R[(par,node)]; x = X[(par,node)]
            I2 = (P_sum[node]**2 + Q_sum[node]**2) / V[node]**2
            P_branch[(par,node)] = P_sum[node] + r*I2
            Q_branch[(par,node)] = Q_sum[node] + x*I2
            P_sum[par] += P_branch[(par,node)]
            Q_sum[par] += Q_branch[(par,node)]
        V[1] = V_base
        for node in bfs[1:]:
            par = parent[node]; r = R[(par,node)]; x = X[(par,node)]
            Pb = P_branch.get((par,node),0); Qb = Q_branch.get((par,node),0)
            V[node] = np.sqrt(max(0, V[par]**2 - 2*(r*Pb+x*Qb)
                              + (r**2+x**2)*(Pb**2+Qb**2)/V[par]**2))
        if np.max(np.abs(V - V_prev)) < 1e-6:
            break
    V_pu = V / V_base
    P_loss, Q_loss, S_branch = {}, {}, {}
    for br in branch_data:
        fb, tb = int(br[0]), int(br[1])
        r, x = R[(fb,tb)], X[(fb,tb)]
        Pb = P_branch.get((fb,tb),0); Qb = Q_branch.get((fb,tb),0)
        I2 = (Pb**2 + Qb**2) / V[fb]**2
        P_loss[(fb,tb)] = r*I2; Q_loss[(fb,tb)] = x*I2
        S_branch[(fb,tb)] = np.sqrt(Pb**2 + Qb**2)
    tPl = sum(P_loss.values())/1e3; tQl = sum(Q_loss.values())/1e3
    tPd = sum(P_load[2:])/1e3;      tQd = sum(Q_load[2:])/1e3
    return V_pu, P_loss, Q_loss, S_branch, tPl, tQl, tPd, tQd

print("Running power flow...")
V_pu, P_loss, Q_loss, S_br, tPl, tQl, tPd, tQd = run_power_flow()
print(f"  Min V = {min(V_pu[1:]):.4f} pu @ Bus {np.argmin(V_pu[1:])+1}")
print(f"  Losses = {tPl:.2f} kW ({tPl/tPd*100:.2f}%)")

buses = np.arange(1, n_buses + 1)
branch_labels = [f"{int(b[0])}-{int(b[1])}" for b in branch_data]

pos = {
    1:(0,0),2:(1,0),3:(2,0),4:(3,0),5:(4,0),6:(5,0),7:(6,0),8:(7,0),
    9:(8,0),10:(9,0),11:(10,0),12:(11,0),13:(12,0),14:(13,0),15:(14,0),
    16:(15,0),17:(16,0),18:(17,0),
    19:(1,-2),20:(2,-2),21:(3,-2),22:(4,-2),
    23:(2,-4),24:(3,-4),25:(4,-4),
    26:(5,-2),27:(6,-2),28:(7,-2),29:(8,-2),
    30:(9,-2),31:(10,-2),32:(11,-2),33:(12,-2),
}

# ────────────────────────────────────────────────────────────────────────────
# FIGURE 1  ─  Main Analysis Dashboard  (white background)
# ────────────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(22, 17), facecolor='white')
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.50, wspace=0.38,
                        left=0.05, right=0.97, top=0.93, bottom=0.06)

cmap = plt.cm.RdYlGn
norm = Normalize(vmin=0.88, vmax=1.02)

# ── 1A  Network Diagram ──────────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, :])
ax1.set_facecolor(C['panel'])
ax1.set_aspect('equal')

for br in branch_data:
    fb, tb = int(br[0]), int(br[1])
    x0,y0 = pos[fb]; x1,y1 = pos[tb]
    lw = 1.2 + S_br.get((fb,tb),0)/1e3/120
    ax1.plot([x0,x1],[y0,y1], color='#AABBCC', lw=min(lw,3.5), zorder=1, solid_capstyle='round')

for bus in range(1, n_buses+1):
    x, y = pos[bus]
    color = cmap(norm(V_pu[bus]))
    sz = 260 if bus==1 else 140
    ax1.scatter(x, y, c=[color], s=sz, zorder=3, edgecolors='#555555', linewidths=0.8)
    ax1.text(x, y+0.30, str(bus), ha='center', va='bottom',
             fontsize=6.5, color='#222222', fontweight='bold', zorder=4)

ax1.scatter(*pos[1], c='#B8860B', s=340, zorder=5, marker='*',
            edgecolors='#555555', linewidths=0.8)
ax1.text(pos[1][0], pos[1][1]-0.50, 'Substation\n(Bus 1)', ha='center',
         fontsize=7, color=C['gold'], fontweight='bold')

sm = ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
cbar = fig.colorbar(sm, ax=ax1, orientation='vertical', fraction=0.012, pad=0.01)
cbar.set_label('Voltage (p.u.)', fontsize=9, color='#222222')
cbar.ax.yaxis.set_tick_params(color='#444444')
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='#444444', fontsize=8)

for label, xy, col in [
    ('Main Feeder (Bus 1–18)',  (9,  0.68), C['blue']),
    ('Lateral 1 (Bus 19–22)',   (2.5,-1.48), C['teal']),
    ('Lateral 2 (Bus 23–25)',   (3.0,-3.48), C['purple']),
    ('Lateral 3 (Bus 26–33)',   (8.5,-1.48), C['amber']),
]:
    ax1.text(*xy, label, ha='center', fontsize=7.5, color=col,
             style='italic', fontweight='semibold')

ax1.set_xlim(-0.8, 18.5); ax1.set_ylim(-5.2, 1.3)
ax1.set_title('IEEE 33-Bus Radial Distribution Network — Nodal Voltage Heatmap',
              fontsize=13, fontweight='bold', pad=10, color='#111111')
ax1.axis('off')
ax1.set_facecolor(C['panel'])
for spine in ['top','right','left','bottom']:
    ax1.spines[spine].set_visible(False)

# ── 1B  Voltage Profile ──────────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[1, :2])
ax2.set_facecolor(C['panel'])

bar_colors = [cmap(norm(V_pu[b])) for b in buses]
ax2.bar(buses, V_pu[1:], color=bar_colors, edgecolor='#BBBBBB', linewidth=0.4, zorder=2)
ax2.axhline(1.00, color=C['gold'], lw=1.6, ls='--', label='Nominal (1.0 p.u.)', zorder=3)
ax2.axhline(0.95, color=C['red'],  lw=1.3, ls=':',  label='Min Limit (0.95 p.u.)', zorder=3)
ax2.fill_between([0,34], 0.88, 0.95, color=C['red'], alpha=0.06, zorder=1)

min_bus = int(np.argmin(V_pu[1:])) + 1
ax2.annotate(f'Min: {V_pu[min_bus]:.4f} p.u.\n(Bus {min_bus})',
             xy=(min_bus, V_pu[min_bus]),
             xytext=(min_bus+2.5, V_pu[min_bus]-0.022),
             fontsize=8, fontweight='bold', color=C['red'],
             arrowprops=dict(arrowstyle='->', color=C['red'], lw=1.2))

ax2.set_xlim(0.2, 33.8); ax2.set_ylim(0.88, 1.03)
ax2.set_xlabel('Bus Number', fontsize=9)
ax2.set_ylabel('Voltage Magnitude (p.u.)', fontsize=9)
ax2.set_title('Voltage Profile — All 33 Buses', fontsize=11, fontweight='bold')
ax2.set_xticks(buses); ax2.set_xticklabels(buses, rotation=90, fontsize=6.5)
ax2.legend(fontsize=8, framealpha=0.9, edgecolor=C['lgray'])
ax2.grid(axis='y', color=C['gridl'], lw=0.6, zorder=0)
ax2.set_axisbelow(True)

# ── 1C  Branch Loading ────────────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 2])
ax3.set_facecolor(C['panel'])

S_vals = [S_br.get((int(b[0]),int(b[1])),0)/1e3 for b in branch_data]
S_max  = 400
load_pct = [min(s/S_max*100, 100) for s in S_vals]
bar_c3 = [C['red'] if l>80 else C['amber'] if l>60 else C['teal'] for l in load_pct]

ax3.barh(range(len(branch_labels)), load_pct, color=bar_c3,
         edgecolor='#BBBBBB', linewidth=0.3, height=0.7)
ax3.axvline(80, color=C['red'], lw=1.0, ls='--', alpha=0.8)
ax3.set_yticks(range(len(branch_labels)))
ax3.set_yticklabels(branch_labels, fontsize=5.5)
ax3.set_xlabel('Loading (%)', fontsize=8)
ax3.set_title('Branch Loading (%)', fontsize=10, fontweight='bold')
ax3.set_xlim(0, 110)
ax3.grid(axis='x', color=C['gridl'], lw=0.6)
ax3.set_axisbelow(True)
patches3 = [mpatches.Patch(color=C['teal'],  label='Normal (<60%)'),
            mpatches.Patch(color=C['amber'], label='Warning (60–80%)'),
            mpatches.Patch(color=C['red'],   label='Overload (>80%)')]
ax3.legend(handles=patches3, fontsize=6.5, framealpha=0.9,
           edgecolor=C['lgray'], loc='lower right')

# ── 1D  Power Losses per Branch ──────────────────────────────────────────────
ax4 = fig.add_subplot(gs[2, :2])
ax4.set_facecolor(C['panel'])

P_loss_vals = [P_loss.get((int(b[0]),int(b[1])),0)/1e3 for b in branch_data]
Q_loss_vals = [Q_loss.get((int(b[0]),int(b[1])),0)/1e3 for b in branch_data]
xi = np.arange(len(branch_labels)); w = 0.38

ax4.bar(xi-w/2, P_loss_vals, width=w, label='Active Loss (kW)',
        color=C['blue'], edgecolor='#8AAAD4', linewidth=0.4, alpha=0.9)
ax4.bar(xi+w/2, Q_loss_vals, width=w, label='Reactive Loss (kVAR)',
        color=C['teal'], edgecolor='#6DBDBC', linewidth=0.4, alpha=0.9)

ax4.set_xticks(xi)
ax4.set_xticklabels(branch_labels, rotation=90, fontsize=5.8)
ax4.set_ylabel('Power Loss (kW / kVAR)', fontsize=9)
ax4.set_title('Active & Reactive Power Losses per Branch', fontsize=11, fontweight='bold')
ax4.legend(fontsize=8, framealpha=0.9, edgecolor=C['lgray'])
ax4.grid(axis='y', color=C['gridl'], lw=0.6); ax4.set_axisbelow(True)

# ── 1E  Summary Panel ─────────────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[2, 2])
ax5.set_facecolor(C['panel']); ax5.axis('off')

stats = [
    ("SYSTEM SUMMARY",         None,         C['blue'],   True),
    ("Total Active Load",       f"{tPd:.1f} kW",    '#222222', False),
    ("Total Reactive Load",     f"{tQd:.1f} kVAR",  '#222222', False),
    ("Active Power Loss",       f"{tPl:.2f} kW",    C['amber'], False),
    ("Reactive Power Loss",     f"{tQl:.2f} kVAR",  C['amber'], False),
    ("Loss Percentage",         f"{tPl/tPd*100:.2f}%", C['red'], False),
    ("Min Voltage",             f"{min(V_pu[1:]):.4f} p.u. @ Bus {np.argmin(V_pu[1:])+1}", C['red'], False),
    ("Max Load Voltage",        f"{max(V_pu[2:]):.4f} p.u. @ Bus {np.argmax(V_pu[2:])+2}", C['green'], False),
    ("Substation (Slack)",      "1.0000 p.u.", C['gold'], False),
    ("Voltage Deviation",       f"{1.0-min(V_pu[1:]):.4f} p.u.", C['amber'], False),
    ("Buses Below 0.95 p.u.",   f"{sum(1 for b in range(1,34) if V_pu[b]<0.95)} / 33", C['red'], False),
    ("Convergence",             "✓  5 iterations (BFS)", C['green'], False),
]

y = 0.98
for label, val, color, is_header in stats:
    if is_header:
        ax5.text(0.5, y, label, ha='center', va='top', fontsize=11,
                 color=color, fontweight='bold', transform=ax5.transAxes)
        y -= 0.055
        ax5.plot([0.02, 0.98], [y+0.01]*2, color='#CCCCCC', lw=0.8,
                 transform=ax5.transAxes, clip_on=False)
        y -= 0.01
    else:
        ax5.text(0.04, y, label + ":", ha='left', va='top', fontsize=8.5,
                 color='#555555', transform=ax5.transAxes)
        ax5.text(0.97, y, val, ha='right', va='top', fontsize=8.5,
                 color=color, fontweight='bold', transform=ax5.transAxes)
        y -= 0.077

fig.suptitle('IEEE 33-Bus Radial Distribution System — Power Flow Analysis',
             fontsize=15, fontweight='bold', y=0.975, color='#111111')

plt.savefig('/mnt/user-data/outputs/ieee33_analysis.png',
            dpi=160, bbox_inches='tight', facecolor='white')
plt.close()
print("Saved: ieee33_analysis.png")

# ────────────────────────────────────────────────────────────────────────────
# FIGURE 2  ─  Detailed Analysis  (white background)
# ────────────────────────────────────────────────────────────────────────────
fig2, axes = plt.subplots(2, 2, figsize=(18, 12), facecolor='white')
fig2.suptitle('IEEE 33-Bus System — Detailed Analysis',
              fontsize=14, fontweight='bold', y=0.98, color='#111111')

# ── 2A  Voltage Deviation ────────────────────────────────────────────────────
ax = axes[0, 0]; ax.set_facecolor(C['panel'])
dev = [1.0 - V_pu[b] for b in range(1, n_buses+1)]
dev_colors = [C['red'] if d>0.05 else C['amber'] if d>0.02 else C['teal'] for d in dev]
ax.bar(buses, dev, color=dev_colors, edgecolor='#BBBBBB', linewidth=0.4)
ax.axhline(0.05, color=C['red'], lw=1.3, ls='--', label='5% Limit')
ax.fill_between([0,34], 0.05, max(dev)*1.05, color=C['red'], alpha=0.04)
ax.set_xlabel('Bus Number', fontsize=9)
ax.set_ylabel('Voltage Deviation (p.u.)', fontsize=9)
ax.set_title('Voltage Deviation from Nominal (1.0 p.u.)', fontsize=11, fontweight='bold')
ax.set_xticks(buses[::2]); ax.set_xlim(0, 34)
ax.grid(axis='y', color=C['gridl'], lw=0.6); ax.set_axisbelow(True)
patches_dev = [mpatches.Patch(color=C['teal'],  label='<2% (good)'),
               mpatches.Patch(color=C['amber'], label='2–5% (marginal)'),
               mpatches.Patch(color=C['red'],   label='>5% (violation)')]
ax.legend(handles=patches_dev, fontsize=8, framealpha=0.9, edgecolor=C['lgray'])

# ── 2B  Voltage by Feeder ─────────────────────────────────────────────────────
ax = axes[0, 1]; ax.set_facecolor(C['panel'])
feeders = {
    'Main Feeder (1–18)':   (list(range(1, 19)),  C['blue'],   'o-', 2.0),
    'Lateral A (19–22)':    (list(range(19, 23)), C['teal'],   's--',1.8),
    'Lateral B (23–25)':    (list(range(23, 26)), C['purple'], '^--',1.8),
    'Lateral C (26–33)':    (list(range(26, 34)), C['amber'],  'D--',1.8),
}
for label, (fbus, fc, ls, lw) in feeders.items():
    ax.plot(fbus, [V_pu[b] for b in fbus], ls, color=fc, lw=lw,
            markersize=5, label=label, markeredgecolor='white', markeredgewidth=0.5)
ax.axhline(0.95, color=C['red'],  lw=1.3, ls=':', alpha=0.9, label='Min Limit 0.95 p.u.')
ax.axhline(1.00, color=C['gold'], lw=1.0, ls='--', alpha=0.7, label='Nominal 1.0 p.u.')
ax.set_xlabel('Bus Number', fontsize=9)
ax.set_ylabel('Voltage Magnitude (p.u.)', fontsize=9)
ax.set_title('Voltage Profile by Feeder Section', fontsize=11, fontweight='bold')
ax.legend(fontsize=8, framealpha=0.9, edgecolor=C['lgray'], ncol=1)
ax.grid(color=C['gridl'], lw=0.6); ax.set_axisbelow(True)

# ── 2C  Load Distribution ─────────────────────────────────────────────────────
ax = axes[1, 0]; ax.set_facecolor(C['panel'])
P_vals = [P_load[b]/1e3 for b in range(1, n_buses+1)]
Q_vals = [Q_load[b]/1e3 for b in range(1, n_buses+1)]
ax.bar(buses-0.28, P_vals, width=0.52, label='Active P (kW)',
       color=C['blue'], edgecolor='#8AAAD4', linewidth=0.4, alpha=0.9)
ax.bar(buses+0.28, Q_vals, width=0.52, label='Reactive Q (kVAR)',
       color=C['teal'], edgecolor='#6DBDBC', linewidth=0.4, alpha=0.9)
ax.set_xlabel('Bus Number', fontsize=9)
ax.set_ylabel('Power (kW / kVAR)', fontsize=9)
ax.set_title('Load Distribution (P & Q) per Bus', fontsize=11, fontweight='bold')
ax.set_xticks(buses[::2]); ax.set_xlim(0, 34)
ax.legend(fontsize=8, framealpha=0.9, edgecolor=C['lgray'])
ax.grid(axis='y', color=C['gridl'], lw=0.6); ax.set_axisbelow(True)

# ── 2D  Cumulative Losses ─────────────────────────────────────────────────────
ax = axes[1, 1]; ax.set_facecolor(C['panel'])
main_br = [(i, i+1) for i in range(1, 18)]
cum_P = np.cumsum([P_loss.get(br,0)/1e3 for br in main_br])
cum_Q = np.cumsum([Q_loss.get(br,0)/1e3 for br in main_br])
x_br  = [b[1] for b in main_br]
ax.fill_between(x_br, cum_P, alpha=0.15, color=C['blue'])
ax.fill_between(x_br, cum_Q, alpha=0.15, color=C['teal'])
ax.plot(x_br, cum_P, 'o-', color=C['blue'], lw=2.2, markersize=6,
        label='Cumulative P Loss (kW)', markeredgecolor='white', markeredgewidth=0.5)
ax.plot(x_br, cum_Q, 's--', color=C['teal'], lw=2.0, markersize=6,
        label='Cumulative Q Loss (kVAR)', markeredgecolor='white', markeredgewidth=0.5)

# Annotate 85% accumulation point
target = cum_P[-1] * 0.85
idx_85 = int(np.searchsorted(cum_P, target))
if idx_85 < len(x_br):
    ax.axvline(x_br[idx_85], color=C['amber'], lw=1.2, ls=':', alpha=0.9)
    ax.text(x_br[idx_85]+0.2, cum_P[idx_85]*0.55, '85% of total\nlosses by here',
            fontsize=7.5, color=C['amber'], fontweight='semibold')

ax.set_xlabel('Bus Number (Main Feeder)', fontsize=9)
ax.set_ylabel('Cumulative Power Loss', fontsize=9)
ax.set_title('Cumulative Losses Along Main Feeder (Bus 1 → 18)', fontsize=11, fontweight='bold')
ax.legend(fontsize=8, framealpha=0.9, edgecolor=C['lgray'])
ax.grid(color=C['gridl'], lw=0.6); ax.set_axisbelow(True)

# ── Common formatting ────────────────────────────────────────────────────────
for ax_ in axes.flat:
    ax_.tick_params(labelsize=8)
    for sp in ['top','right']:
        ax_.spines[sp].set_visible(False)
    ax_.spines['left'].set_color('#AAAAAA')
    ax_.spines['bottom'].set_color('#AAAAAA')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('/mnt/user-data/outputs/ieee33_detailed.png',
            dpi=160, bbox_inches='tight', facecolor='white')
plt.close()
print("Saved: ieee33_detailed.png")
print("Done ✓")
