"""Borehole profile figure: continuum-removed SWIR absorption depth next to paired QXRD mineralogy.

Usage: python scripts/make_borehole_profile.py [BOREHOLE_ID]   (default PDC4306)
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BH = sys.argv[1] if len(sys.argv) > 1 else "PDC4306"


def canonical_id(s):
    s = str(s).strip().upper()
    s = re.sub(r"\[5X5AVG\]", "", s).strip()
    m = re.match(r"^([A-Z0-9]+?)S0*(\d+)(.*)$", s)
    return f"{m.group(1)}S{int(m.group(2)):02d}{m.group(3)}" if m else s


def continuum_removal(y, wls):
    upper = []
    for p in zip(wls, y):
        while len(upper) >= 2:
            o, a = upper[-2], upper[-1]
            if (a[0] - o[0]) * (p[1] - o[1]) - (a[1] - o[1]) * (p[0] - o[0]) >= 0:
                upper.pop()
            else:
                break
        upper.append(p)
    ux, uy = np.array(upper).T
    return np.clip(y / (np.interp(wls, ux, uy) + 1e-8), 0.0, 1.05)


spec = pd.read_csv(os.path.join(ROOT, "data", "powder_spectra.csv"))
q7 = pd.read_csv(os.path.join(ROOT, "data", "QXRD_results_retained_7_minerals.csv"))
spec = spec.copy()
spec["cid"] = spec[spec.columns[0]].apply(canonical_id)
q7["cid"] = q7["Sample_ID"].apply(canonical_id)
wl_cols = [c for c in spec.columns[1:] if c != "cid"]
wls = np.array([float(c) for c in wl_cols])

df = (spec.drop_duplicates("cid")[["cid"] + wl_cols]
      .merge(q7.drop_duplicates("cid"), on="cid"))
df = df[df["cid"].str.match(rf"^{BH}S\d+$")].sort_values("cid").reset_index(drop=True)
if df.empty:
    sys.exit(f"No paired samples for borehole {BH}")

depth = 1.0 - np.vstack([continuum_removal(r, wls) for r in df[wl_cols].values.astype(float)])
labels = [c.replace(BH, "") for c in df["cid"]]

minerals = ["Kaolinite", "Illite", "Calcite", "Dolomite", "Chlorite", "Diaspore", "Montmorillonite"]
colors = ["#2a7f78", "#3b6ea8", "#d99a3a", "#c4622d", "#6a8f4e", "#6b5b95", "#b5838d"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 0.22 * len(df) + 2.6),
                               gridspec_kw={"width_ratios": [2.2, 1]}, sharey=True)
im = ax1.imshow(depth, aspect="auto", cmap="magma_r", interpolation="nearest",
                extent=[wls[0], wls[-1], len(df) - 0.5, -0.5], vmin=0, vmax=np.percentile(depth, 99.5))
for wl, name, ha in [(1410, "OH 1410", "center"), (1910, "H$_2$O 1910", "center"),
                     (2205, "Al-OH 2205", "right"), (2335, "CO$_3$ 2335", "left")]:
    ax1.axvline(wl, color="0.3", lw=0.7, ls="--")
    ax1.text(wl, -0.9, name, ha=ha, va="bottom", fontsize=8)
ax1.set_yticks(range(len(df)))
ax1.set_yticklabels(labels, fontsize=7)
ax1.set_xlabel("Wavelength (nm)")
ax1.set_ylabel(f"Sample, borehole {BH} (sampling order)")
cax = ax1.inset_axes([0.0, -0.085, 1.0, 0.016])
fig.colorbar(im, cax=cax, orientation="horizontal", label="Continuum-removed absorption depth")

left = np.zeros(len(df))
for m, c in zip(minerals, colors):
    v = df[m].values.astype(float)
    ax2.barh(range(len(df)), v, left=left, color=c, height=0.85, label=m)
    left += v
ax2.set_xlim(0, 100)
ax1.set_ylim(len(df) - 0.5, -0.5)
ax2.set_xlabel("QXRD abundance (wt%)")
ax2.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False)
fig.suptitle(f"Borehole {BH}: SWIR absorption features and paired QXRD mineralogy (n = {len(df)})",
             fontsize=11, y=0.995)
fig.tight_layout()
out = os.path.join(ROOT, "figures", f"fig0_borehole_{BH}_profile.png")
fig.savefig(out, dpi=200, bbox_inches="tight")
print("Saved", out)
