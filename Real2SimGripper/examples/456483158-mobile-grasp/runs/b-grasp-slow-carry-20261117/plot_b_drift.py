import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/456483158-mobile-grasp/runs/b-grasp-slow-carry-20261117")
rows=list(csv.DictReader(open(run/"b-f90-135-diagnostic.csv")))
rows=[r for r in rows if 90<=int(r["source_frame"])<=135]
f=[int(r["source_frame"]) for r in rows]
rel=[float(r["relative_drift_from_F82_mm"]) for r in rows]
left=[float(r["left_finger_mean_force_N"]) for r in rows]
right=[float(r["right_finger_mean_force_N"]) for r in rows]
actual=[float(r["actual_total_opening_mm"]) for r in rows]
target=[float(r["target_total_opening_mm"]) for r in rows]

fig,axs=plt.subplots(3,1,figsize=(10,8),sharex=True,constrained_layout=True)
axs[0].plot(f,rel,color="#2c6e9b",linewidth=2,label="Box-to-pad translation drift")
for y,label in [(5,"5 mm"),(10,"10 mm")]:
    axs[0].axhline(y,color="#68747d",linewidth=1,linestyle="--")
    axs[0].text(135.5,y,label,va="center",fontsize=9,color="#4d565c")
axs[0].set_ylabel("Relative drift (mm)")
axs[0].legend(loc="upper left",frameon=False)

axs[1].plot(f,left,color="#2c6e9b",linewidth=1.8,label="Left fingertip mean force")
axs[1].plot(f,right,color="#d07a28",linewidth=1.8,label="Right fingertip mean force")
axs[1].set_ylabel("Mean contact force (N)")
axs[1].legend(loc="upper left",frameon=False,ncol=2)

axs[2].plot(f,actual,color="#2c6e9b",linewidth=1.8,label="Measured two-joint sum")
axs[2].plot(f,target,color="#d07a28",linewidth=1.5,linestyle="--",label="Commanded two-joint sum")
axs[2].set_ylabel("Finger travel sum (mm)")
axs[2].set_xlabel("Original source frame (30 fps)")
axs[2].legend(loc="upper left",frameon=False,ncol=2)

for ax in axs:
    ax.axvline(129,color="#b23a48",linewidth=1.2,linestyle=":",label="F129 drift onset")
    ax.axvline(135,color="#6b4c9a",linewidth=1.2,linestyle="-.",label="F135 bilateral contact loss")
    ax.grid(axis="y",color="#d6dce0",linewidth=.7)
    ax.set_xlim(90,136)
axs[0].set_title("B strict-window run: F90-135 carry slip and contact loss",loc="left",fontsize=12)
axs[2].annotate("F129: first 3 rows >=5 mm drift",xy=(129,rel[f.index(129)]),xytext=(116,28),
                arrowprops=dict(arrowstyle="->",color="#b23a48"),fontsize=9)
axs[2].annotate("F135: one finger contact disappears",xy=(135,actual[-1]),xytext=(124,39),
                arrowprops=dict(arrowstyle="->",color="#6b4c9a"),fontsize=9)
out=run/"b-f90-135-diagnostic.png"
fig.savefig(out,dpi=160)
print(out, out.stat().st_size)
