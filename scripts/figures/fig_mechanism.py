"""Schematic of the visit-ledger mechanism (illustrative, not simulated).

(a) visits are booked at the estimated pose; (b) the belief map is complete
and no frontier remains; (c) a revisit after a position fix enters the
missed cells. No data are read.

Usage:
    python scripts/figures/fig_mechanism.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures"

plt.rcParams.update({"font.family":"serif","font.size":8,"legend.fontsize":7,
                     "pdf.fonttype":42,"ps.fonttype":42})
W,H=12,8
OBST=set()
C_OBS="0.25"; C_TRUE="#cfe3f3"; C_MISS="#d62728"; C_BOOK="0.90"
def lawn(rows):
    pts=[]
    for k,r in enumerate(rows):
        xs=range(W) if k%2==0 else range(W-1,-1,-1)
        pts+= [(x,r) for x in xs if (x,r) not in OBST]
    return pts
# believed path: rows 0..7; drift: estimate one row ahead of truth from believed row 5 on
bel=lawn(range(H))
off=[0 if y<5 else 1 for (_,y) in bel]
tru=[(x,y-o) for (x,y),o in zip(bel,off)]
booked={p for p in bel}; visited={p for p in tru}
trav={(x,y) for x in range(W) for y in range(H)}-OBST
missed=trav-visited            # booked but never entered (top row)
def grid(ax,title):
    ax.set_xlim(-0.5,W-0.5); ax.set_ylim(-0.5,H-0.5); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title,fontsize=8)
    for x in range(W):
        for y in range(H):
            ax.add_patch(Rectangle((x-.5,y-.5),1,1,fill=False,lw=0.2,ec="0.75"))
    for (x,y) in OBST: ax.add_patch(Rectangle((x-.5,y-.5),1,1,color=C_OBS))
def cells(ax,S,c,**kw):
    for (x,y) in S: ax.add_patch(Rectangle((x-.5,y-.5),1,1,color=c,lw=0,**kw))
def path(ax,P,**kw):
    xs,ys=zip(*P); ax.plot(xs,ys,**kw)
fig,axs=plt.subplots(1,3,figsize=(7.0,2.15))
# (a)
ax=axs[0]; grid(ax,"(a) Visits are booked at the estimate")
cells(ax,visited,C_TRUE); cells(ax,missed,C_MISS,alpha=0.85)
path(ax,[(x,y-0.12) for x,y in tru],color="k",lw=0.9); path(ax,[(x,y+0.12) for x,y in bel],color="#ff7f0e",lw=0.9,ls="--")
ax.annotate("estimate drifts one row ahead",xy=(11,5.1),xytext=(5.0,3.5),fontsize=6,ha="center",
            bbox=dict(fc="white",ec="none",alpha=0.9,pad=1),arrowprops=dict(arrowstyle="->",lw=0.5))
# (b)
ax=axs[1]; grid(ax,"(b) Frontier: no frontier left")
cells(ax,visited,C_TRUE); cells(ax,missed,C_MISS,alpha=0.85)
for (x,y) in booked: ax.plot(x,y,marker=".",ms=1.6,color="0.35",lw=0)
ax.text(5.5,3.5,"belief coverage 100%\ntrue coverage 87.5%",ha="center",va="center",
        fontsize=6,bbox=dict(fc="white",ec="none",alpha=0.85,pad=1))
# (c)
ax=axs[2]; grid(ax,"(c) Revisits and a position fix")
cells(ax,visited,C_TRUE); cells(ax,missed,C_MISS,alpha=0.30)
rv=[(x,7) for x in range(W-1,-1,-1)]
path(ax,rv,color="#2ca02c",lw=1.2)
ax.add_patch(FancyArrowPatch((10.5,5.6),(10.5,6.8),arrowstyle="->",mutation_scale=7,lw=0.8,color="#2ca02c"))
ax.text(8.6,4.9,"scan-to-map fix\nrealigns the estimate",fontsize=6,color="#2ca02c",ha="center",
        bbox=dict(fc="white",ec="none",alpha=0.85,pad=1))
leg=[Line2D([],[],color="k",lw=0.9,label="true path"),
     Line2D([],[],color="#ff7f0e",lw=0.9,ls="--",label="estimated path"),
     Rectangle((0,0),1,1,color=C_TRUE,label="truly visited"),
     Rectangle((0,0),1,1,color=C_MISS,alpha=0.85,label="booked, never entered"),
     Line2D([],[],marker=".",ms=4,color="0.35",lw=0,label="booked in the ledger"),
     Line2D([],[],color="#2ca02c",lw=1.2,label="revisit")]
fig.legend(handles=leg,loc="lower center",ncol=6,frameon=False,fontsize=6,bbox_to_anchor=(0.5,0.005))
fig.tight_layout(rect=(0,0.06,1,1),w_pad=0.6)
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "fig0_mechanism.pdf", bbox_inches="tight")
print(f"wrote {(OUT / 'fig0_mechanism.pdf').relative_to(ROOT)}")
