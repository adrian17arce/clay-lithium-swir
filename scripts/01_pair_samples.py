import os
import re
import json
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = ROOT + "/data"
OUT_DIR = ROOT + "/results"
os.makedirs(OUT_DIR, exist_ok=True)

spec = pd.read_csv(os.path.join(DATA_DIR, "powder_spectra.csv"))
q7 = pd.read_csv(os.path.join(DATA_DIR, "QXRD_results_retained_7_minerals.csv"))
q24 = pd.read_csv(os.path.join(DATA_DIR, "QXRD_results_retained_24_minerals.csv"))
geo = pd.read_csv(os.path.join(DATA_DIR, "geochem.csv"))

# Normalize Sample_ID cleanly
spec_id_col = spec.columns[0]
spec["Sample_ID_clean"] = spec[spec_id_col].astype(str).str.replace(r"\[5x5avg\]", "", regex=True).str.strip()
q7["Sample_ID_clean"] = q7["Sample_ID"].astype(str).str.strip()
q24["Sample_ID_clean"] = q24["Sample_ID"].astype(str).str.strip()
geo["Sample_ID_clean"] = geo["Sample_ID"].astype(str).str.strip()

print("Raw counts:")
print(f"  Spectra: {len(spec)} rows, unique IDs: {spec['Sample_ID_clean'].nunique()}")
print(f"  QXRD-7:  {len(q7)} rows, unique IDs: {q7['Sample_ID_clean'].nunique()}")
print(f"  QXRD-24: {len(q24)} rows, unique IDs: {q24['Sample_ID_clean'].nunique()}")
print(f"  Geochem: {len(geo)} rows, unique IDs: {geo['Sample_ID_clean'].nunique()}")

# Check ID formatting mismatches (e.g. S1 vs S01)
def canonical_id(s):
    s = str(s).strip().upper()
    m = re.match(r"^([A-Z0-9]+?)S0*(\d+)(.*)$", s)
    if m:
        return f"{m.group(1)}S{int(m.group(2)):02d}{m.group(3)}"
    return s

def extract_borehole(s):
    s = str(s).strip().upper()
    m = re.match(r"^([A-Z0-9]+?)S\d+", s)
    if m:
        return m.group(1)
    return s[:6]

def extract_series(s):
    s = str(s).strip().upper()
    m = re.match(r"^([A-Z]+)", s)
    return m.group(1) if m else "OTHER"

for name, d in [("spec", spec), ("q7", q7), ("geo", geo)]:
    d["cid"] = d["Sample_ID_clean"].apply(canonical_id)
    print(f"  {name} unique canonical IDs: {d['cid'].nunique()}")

ov_raw_q7 = len(set(spec["Sample_ID_clean"]) & set(q7["Sample_ID_clean"]))
ov_cid_q7 = len(set(spec["cid"]) & set(q7["cid"]))
ov_cid_geo = len(set(spec["cid"]) & set(geo["cid"]))
ov_all3 = len(set(spec["cid"]) & set(q7["cid"]) & set(geo["cid"]))

print(f"\nOverlap Spectra & QXRD-7: raw={ov_raw_q7}, canonical={ov_cid_q7}")
print(f"Overlap Spectra & Geochem: canonical={ov_cid_geo}")
print(f"Overlap ALL 3 (Spectra + QXRD-7 + Geochem): canonical={ov_all3}")

# Merge on canonical ID (drop any duplicate canonical IDs if present)
spec_u = spec.drop_duplicates("cid", keep="first").copy()
q7_u = q7.drop_duplicates("cid", keep="first").copy()
q24_u = q24.drop_duplicates("cid", keep="first").copy() if "cid" in q24.columns else q24.assign(cid=q24["Sample_ID_clean"].apply(canonical_id)).drop_duplicates("cid", keep="first")
geo_u = geo.drop_duplicates("cid", keep="first").copy()

wl_cols = [c for c in spec.columns if c not in [spec_id_col, "Sample_ID_clean", "cid"]]
wls = np.array([float(c) for c in wl_cols])
print(f"\nSpectral bands: n={len(wls)}, range={wls.min():.2f} to {wls.max():.2f} nm, step={np.median(np.diff(wls)):.3f} nm")

X_raw = spec_u[wl_cols].apply(pd.to_numeric, errors="coerce").values
print(f"Spectra NaN count: {np.isnan(X_raw).sum()}, min={np.nanmin(X_raw):.4f}, max={np.nanmax(X_raw):.4f}, neg={(X_raw < 0).sum()}, gt1={(X_raw > 1).sum()}")

# Merge Spectra + QXRD-7
m = spec_u[["cid", "Sample_ID_clean"] + wl_cols].merge(
    q7_u.drop(columns=["Sample_ID", "Sample_ID_clean"]), on="cid", how="inner"
)
m["borehole"] = m["cid"].apply(extract_borehole)
m["series"] = m["cid"].apply(extract_series)

print(f"\nMerged Spectra + QXRD-7: n={len(m)}")
print(f"Unique boreholes/profiles: {m['borehole'].nunique()}")
print("Series counts:\n", m["series"].value_counts())
print("Top 15 boreholes:\n", m["borehole"].value_counts().head(15))

min_cols = ["Calcite", "Dolomite", "Chlorite", "Kaolinite", "Montmorillonite", "Diaspore", "Illite"]
print("\nQXRD-7 Mineral Abundance Summary (wt%):")
stats_m = pd.DataFrame({
    "non_zero_n": (m[min_cols] > 0).sum(),
    "non_zero_pct": (m[min_cols] > 0).mean() * 100,
    "mean": m[min_cols].mean(),
    "std": m[min_cols].std(),
    "median": m[min_cols].median(),
    "p90": m[min_cols].quantile(0.90),
    "max": m[min_cols].max(),
})
print(stats_m.round(2))
print("Sum of 7 retained minerals (wt%): med=", m[min_cols].sum(axis=1).median().round(2), "p10=", m[min_cols].sum(axis=1).quantile(0.1).round(2), "p90=", m[min_cols].sum(axis=1).quantile(0.9).round(2))

# Check Hectorite (Li-clay) and Quartz in QXRD-24
m24 = spec_u[["cid"]].merge(q24_u, on="cid", how="inner")
print("\nQXRD-24 selected phases (non-zero count, mean, max):")
for col in ["Hectorite", "Quartz", "Pyrite", "Hematite", "Goethite", "Kaolinite_ordered", "Kaolinite_disordered", "Dickite", "Gibbsite", "Fe_Chlorite", "Mg_Chlorite"]:
    if col in m24.columns:
        s = pd.to_numeric(m24[col], errors="coerce")
        print(f"  {col:22s}: nz={(s>0).sum():3d} ({(s>0).mean()*100:4.1f}%), mean={s.mean():5.2f}, max={s.max():5.2f}")

# Check Geochem columns numeric cleanup
print("\nGeochem columns dtypes and non-null after numeric coercion:")
geo_m = spec_u[["cid"]].merge(geo_u, on="cid", how="inner")
for col in ["Al", "K", "Fe", "Ca", "Mg", "Sr", "Mn", "Ti"]:
    s = pd.to_numeric(geo_m[col].astype(str).str.replace("<", "", regex=False).str.strip(), errors="coerce")
    print(f"  {col:4s}: valid={s.notna().sum():3d}/{len(geo_m)}, mean={s.mean():6.2f}, med={s.median():6.2f}, p90={s.quantile(0.9):6.2f}, max={s.max():6.2f}")
