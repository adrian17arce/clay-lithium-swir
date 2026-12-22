import os
import re
import json
import time
import warnings
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.spatial import ConvexHull
from scipy.stats import spearmanr
from sklearn.model_selection import KFold, GroupKFold
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
import torch
import torch.nn as nn
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

warnings.filterwarnings("ignore")
torch.set_num_threads(2)
np.random.seed(42)
torch.manual_seed(42)

t0 = time.time()
DATA_DIR = ROOT + "/data"
OUT_DIR = ROOT + "/results"
os.makedirs(OUT_DIR, exist_ok=True)

# -------------------------------------------------------------------------
# 1. Load & Merge Paired SWIR + QXRD-7 + QXRD-24 + Geochemistry
# -------------------------------------------------------------------------
spec = pd.read_csv(os.path.join(DATA_DIR, "powder_spectra.csv"))
q7 = pd.read_csv(os.path.join(DATA_DIR, "QXRD_results_retained_7_minerals.csv"))
q24 = pd.read_csv(os.path.join(DATA_DIR, "QXRD_results_retained_24_minerals.csv"))
geo = pd.read_csv(os.path.join(DATA_DIR, "geochem.csv"))

spec_id_col = spec.columns[0]
def canonical_id(s):
    s = str(s).strip().upper()
    s = re.sub(r"\[5X5AVG\]", "", s).strip()
    m = re.match(r"^([A-Z0-9]+?)S0*(\d+)(.*)$", s)
    if m:
        return f"{m.group(1)}S{int(m.group(2)):02d}{m.group(3)}"
    return s

def extract_borehole(s):
    m = re.match(r"^([A-Z0-9]+?)S\d+", s)
    return m.group(1) if m else s[:6]

def extract_series(s):
    m = re.match(r"^([A-Z]+)", s)
    return m.group(1) if m else "OTHER"

spec["cid"] = spec[spec_id_col].apply(canonical_id)
q7["cid"] = q7["Sample_ID"].apply(canonical_id)
q24["cid"] = q24["Sample_ID"].apply(canonical_id)
geo["cid"] = geo["Sample_ID"].apply(canonical_id)

spec_u = spec.drop_duplicates("cid", keep="first").copy()
q7_u = q7.drop_duplicates("cid", keep="first").copy()
q24_u = q24.drop_duplicates("cid", keep="first").copy()
geo_u = geo.drop_duplicates("cid", keep="first").copy()

wl_cols = [c for c in spec.columns if c not in [spec_id_col, "cid"]]
wls = np.array([float(c) for c in wl_cols])

MINERALS = ["Calcite", "Dolomite", "Chlorite", "Kaolinite", "Montmorillonite", "Diaspore", "Illite"]
MAJOR_5 = ["Calcite", "Dolomite", "Chlorite", "Kaolinite", "Illite"]

df_m = (
    spec_u[["cid"] + wl_cols]
    .merge(q7_u[["cid"] + MINERALS], on="cid", how="inner")
    .merge(q24_u[["cid", "Pyrite", "Goethite", "Hematite", "Quartz", "Hectorite"]], on="cid", how="left")
    .reset_index(drop=True)
)
df_m["borehole"] = df_m["cid"].apply(extract_borehole)
df_m["series"] = df_m["cid"].apply(extract_series)

X_raw = df_m[wl_cols].values.astype(np.float64)
Y_min = df_m[MINERALS].values.astype(np.float64)
groups = df_m["borehole"].values
series = df_m["series"].values

print(f"Paired SWIR + QXRD-7: n={len(df_m)}, bands={len(wls)}, boreholes={df_m['borehole'].nunique()}")

# -------------------------------------------------------------------------
# 2. Spectral Physics Preprocessing
# -------------------------------------------------------------------------
def snv(X):
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True) + 1e-8
    return (X - mu) / sd

def sg_first_deriv(X, window=11, poly=2):
    return savgol_filter(X, window_length=window, polyorder=poly, deriv=1, axis=1)

def continuum_removal(X, wls):
    """Upper convex hull continuum removal per spectrum."""
    n, m = X.shape
    cr = np.ones_like(X)
    for i in range(n):
        y = X[i]
        # Build upper hull using monotone chain (Andrew's algorithm)
        pts = list(zip(wls, y))
        upper = []
        for p in pts:
            while len(upper) >= 2:
                o, a, b = upper[-2], upper[-1], p
                cross = (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
                if cross >= 0:
                    upper.pop()
                else:
                    break
            upper.append(p)
        ux = np.array([p[0] for p in upper])
        uy = np.array([p[1] for p in upper])
        cont = np.interp(wls, ux, uy)
        cr[i] = np.clip(y / (cont + 1e-8), 0.0, 1.05)
    return cr

X_snv = snv(X_raw)
X_d1 = sg_first_deriv(X_snv, window=11, poly=2)
X_cr = continuum_removal(X_raw, wls)

# Physics Spectral Indices Baseline (12 classical exploration-geology features)
def extract_physics_indices(X_raw, X_cr, wls):
    def depth_at(target_nm, half_w=12.0):
        mask = (wls >= target_nm - half_w) & (wls <= target_nm + half_w)
        return 1.0 - np.min(X_cr[:, mask], axis=1)

    def min_wl_in(lo, hi):
        mask = (wls >= lo) & (wls <= hi)
        sub_wl = wls[mask]
        idx = np.argmin(X_cr[:, mask], axis=1)
        return sub_wl[idx]

    feats = pd.DataFrame({
        "albedo_mean": X_raw.mean(axis=1),
        "albedo_1650": X_raw[:, np.argmin(np.abs(wls - 1650))],
        "D1400_OH": depth_at(1410, 20),
        "D1900_H2O": depth_at(1910, 25),
        "D2165_Kao": depth_at(2165, 10),
        "D2205_AlOH": depth_at(2205, 15),
        "D2250_FeOH": depth_at(2255, 15),
        "D2320_Dol": depth_at(2320, 10),
        "D2340_Cal": depth_at(2340, 10),
        "D2350_Ill": depth_at(2350, 12),
        "WL_AlOH": min_wl_in(2180, 2225),
        "WL_Carb": min_wl_in(2305, 2360),
    })
    feats["Kao_idx"] = feats["D2165_Kao"] / (feats["D2205_AlOH"] + 1e-4)
    feats["Carb_ratio"] = feats["D2320_Dol"] / (feats["D2340_Cal"] + 1e-4)
    return feats.values

X_phys = extract_physics_indices(X_raw, X_cr, wls)

# -------------------------------------------------------------------------
# 3. 1D-CNN Architecture (PyTorch, lightweight & regularized)
# -------------------------------------------------------------------------
class SpectralCNN(nn.Module):
    def __init__(self, n_bands, n_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 24, kernel_size=9, padding=4),
            nn.BatchNorm1d(24),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(24, 48, kernel_size=7, padding=3),
            nn.BatchNorm1d(48),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(48, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(64 * 8, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, n_out),
        )

    def forward(self, x):
        return self.net(x)

def train_predict_cnn(X_tr_2ch, y_tr, X_te_2ch, epochs=110, seed=42):
    torch.manual_seed(seed)
    # Standardize each channel using training stats
    mu = X_tr_2ch.mean(axis=(0, 2), keepdims=True)
    sd = X_tr_2ch.std(axis=(0, 2), keepdims=True) + 1e-6
    Xtr = torch.tensor((X_tr_2ch - mu) / sd, dtype=torch.float32)
    Xte = torch.tensor((X_te_2ch - mu) / sd, dtype=torch.float32)
    # Scale targets by 100
    Ytr = torch.tensor(y_tr / 100.0, dtype=torch.float32)

    model = SpectralCNN(X_tr_2ch.shape[2], y_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.SmoothL1Loss(beta=0.05)

    n = len(Xtr)
    bs = 32
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i+bs]
            opt.zero_grad()
            pred = model(Xtr[idx])
            loss = loss_fn(pred, Ytr[idx])
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        preds = model(Xte).numpy() * 100.0
    return np.clip(preds, 0.0, 100.0)

# -------------------------------------------------------------------------
# 4. Evaluation Harness: Random CV vs Borehole-Grouped CV vs Cross-Series
# -------------------------------------------------------------------------
def run_cv_suite(splitter, split_name, X_in, Y, groups_arr=None, run_cnn=False):
    oof = {
        "Physics_Indices": np.zeros_like(Y),
        "PLSR_Raw": np.zeros_like(Y),
        "PLSR_SNV_D1": np.zeros_like(Y),
        "Ridge_SNV_D1": np.zeros_like(Y),
        "Ridge_CR": np.zeros_like(Y),
    }
    if run_cnn:
        oof["CNN_1D"] = np.zeros_like(Y)

    X_2ch = np.stack([X_snv, X_d1], axis=1)

    splits = list(splitter.split(X_in, Y, groups_arr)) if groups_arr is not None else list(splitter.split(X_in, Y))
    for f, (tr, te) in enumerate(splits):
        # 1. Physics Indices + RidgeCV
        mu_p, sd_p = X_phys[tr].mean(0), X_phys[tr].std(0) + 1e-8
        m_p = RidgeCV(alphas=np.logspace(-2, 4, 25))
        m_p.fit((X_phys[tr] - mu_p) / sd_p, Y[tr])
        oof["Physics_Indices"][te] = np.clip(m_p.predict((X_phys[te] - mu_p) / sd_p), 0, 100)

        # 2. PLSR on raw reflectance (fixed 14 latent components)
        pls_raw = PLSRegression(n_components=14)
        pls_raw.fit(X_raw[tr], Y[tr])
        oof["PLSR_Raw"][te] = np.clip(pls_raw.predict(X_raw[te]), 0, 100)

        # 3. PLSR on SNV + SG 1st Derivative
        pls_d1 = PLSRegression(n_components=14)
        pls_d1.fit(X_d1[tr], Y[tr])
        oof["PLSR_SNV_D1"][te] = np.clip(pls_d1.predict(X_d1[te]), 0, 100)

        # 4. RidgeCV on SNV + SG 1st Derivative
        mu_d, sd_d = X_d1[tr].mean(0), X_d1[tr].std(0) + 1e-8
        rd_d1 = RidgeCV(alphas=np.logspace(-1, 5, 30))
        rd_d1.fit((X_d1[tr] - mu_d) / sd_d, Y[tr])
        oof["Ridge_SNV_D1"][te] = np.clip(rd_d1.predict((X_d1[te] - mu_d) / sd_d), 0, 100)

        # 5. RidgeCV on Continuum Removal
        mu_c, sd_c = X_cr[tr].mean(0), X_cr[tr].std(0) + 1e-8
        rd_cr = RidgeCV(alphas=np.logspace(-1, 5, 30))
        rd_cr.fit((X_cr[tr] - mu_c) / sd_c, Y[tr])
        oof["Ridge_CR"][te] = np.clip(rd_cr.predict((X_cr[te] - mu_c) / sd_c), 0, 100)

        # 6. 1D-CNN on [SNV, SG 1st Deriv]
        if run_cnn:
            oof["CNN_1D"][te] = train_predict_cnn(X_2ch[tr], Y[tr], X_2ch[te], epochs=110, seed=42 + f)

    metrics = {}
    for m_name, pred in oof.items():
        per_min = {}
        for j, m_col in enumerate(MINERALS):
            per_min[m_col] = {
                "r2": float(r2_score(Y[:, j], pred[:, j])),
                "mae": float(mean_absolute_error(Y[:, j], pred[:, j])),
                "rmse": float(root_mean_squared_error(Y[:, j], pred[:, j])),
            }
        avg_r2_all7 = float(np.mean([per_min[c]["r2"] for c in MINERALS]))
        avg_mae_all7 = float(np.mean([per_min[c]["mae"] for c in MINERALS]))
        avg_r2_maj5 = float(np.mean([per_min[c]["r2"] for c in MAJOR_5]))
        avg_mae_maj5 = float(np.mean([per_min[c]["mae"] for c in MAJOR_5]))
        metrics[m_name] = {
            "mean_r2_all7": avg_r2_all7,
            "mean_mae_all7": avg_mae_all7,
            "mean_r2_maj5": avg_r2_maj5,
            "mean_mae_maj5": avg_mae_maj5,
            "per_mineral": per_min,
        }
    return metrics, oof

print("\n=== Running 10-Fold RANDOM CV (Leakage Benchmark) ===")
res_rand, oof_rand = run_cv_suite(KFold(n_splits=10, shuffle=True, random_state=42), "Random10", X_raw, Y_min, None, run_cnn=False)

print("=== Running 10-Fold BOREHOLE-GROUPED CV (Strict Zero-Leakage) ===")
res_grp, oof_grp = run_cv_suite(GroupKFold(n_splits=10), "BoreholeGroup10", X_raw, Y_min, groups, run_cnn=True)

for m_name in ["Physics_Indices", "PLSR_Raw", "PLSR_SNV_D1", "Ridge_CR", "Ridge_SNV_D1", "CNN_1D"]:
    g = res_grp[m_name]
    r_str = f" | Rand R2(maj5)={res_rand[m_name]['mean_r2_maj5']:.3f}" if m_name in res_rand else ""
    print(f"  {m_name:16s}: Grp R2(maj5)={g['mean_r2_maj5']:.3f}, MAE(maj5)={g['mean_mae_maj5']:5.2f} wt% | R2(all7)={g['mean_r2_all7']:.3f}{r_str}")

print("\nPer-mineral Borehole-Grouped CV R2 (wt%):")
hdr = f"{'Mineral':16s} | {'PhysIdx':>8s} | {'PLSR_Raw':>8s} | {'PLSR_D1':>8s} | {'Ridge_D1':>8s} | {'CNN_1D':>8s} | {'Rand_RdD1':>9s}"
print(hdr)
print("-" * len(hdr))
for m_col in MINERALS:
    print(
        f"{m_col:16s} | "
        f"{res_grp['Physics_Indices']['per_mineral'][m_col]['r2']:8.3f} | "
        f"{res_grp['PLSR_Raw']['per_mineral'][m_col]['r2']:8.3f} | "
        f"{res_grp['PLSR_SNV_D1']['per_mineral'][m_col]['r2']:8.3f} | "
        f"{res_grp['Ridge_SNV_D1']['per_mineral'][m_col]['r2']:8.3f} | "
        f"{res_grp['CNN_1D']['per_mineral'][m_col]['r2']:8.3f} | "
        f"{res_rand['Ridge_SNV_D1']['per_mineral'][m_col]['r2']:9.3f}"
    )

# -------------------------------------------------------------------------
# 5. Cross-Deposit Transfer Test: Train on PDC (n=505) -> Test on ST+ET (n=198)
# -------------------------------------------------------------------------
print("\n=== Cross-Series Transfer Test: Train PDC (n=505) -> Test Unseen ST+ET (n=198) ===")
tr_pdc = (series == "PDC")
te_ste = (series != "PDC")
mu_d, sd_d = X_d1[tr_pdc].mean(0), X_d1[tr_pdc].std(0) + 1e-8
rd_tr = RidgeCV(alphas=np.logspace(-1, 5, 30)).fit((X_d1[tr_pdc] - mu_d) / sd_d, Y_min[tr_pdc])
pred_rd_ste = np.clip(rd_tr.predict((X_d1[te_ste] - mu_d) / sd_d), 0, 100)

X_2ch = np.stack([X_snv, X_d1], axis=1)
pred_cnn_ste = train_predict_cnn(X_2ch[tr_pdc], Y_min[tr_pdc], X_2ch[te_ste], epochs=110, seed=99)

transfer_res = {}
for m_col_i, m_col in enumerate(MINERALS):
    r2_rd = float(r2_score(Y_min[te_ste, m_col_i], pred_rd_ste[:, m_col_i]))
    mae_rd = float(mean_absolute_error(Y_min[te_ste, m_col_i], pred_rd_ste[:, m_col_i]))
    r2_cn = float(r2_score(Y_min[te_ste, m_col_i], pred_cnn_ste[:, m_col_i]))
    mae_cn = float(mean_absolute_error(Y_min[te_ste, m_col_i], pred_cnn_ste[:, m_col_i]))
    transfer_res[m_col] = {"ridge_r2": r2_rd, "ridge_mae": mae_rd, "cnn_r2": r2_cn, "cnn_mae": mae_cn}
    print(f"  {m_col:16s}: Ridge R2={r2_rd:+.3f} (MAE={mae_rd:5.2f}) | CNN_1D R2={r2_cn:+.3f} (MAE={mae_cn:5.2f})")

# -------------------------------------------------------------------------
# 6. Bonus Dual-Modality Test: SWIR -> Geochemistry (Al, Ca, Mg, K, Fe)
# -------------------------------------------------------------------------
print("\n=== Dual-Modality Borehole-Grouped CV: SWIR -> Geochemistry ===")
df_g = spec_u[["cid"] + wl_cols].merge(geo_u, on="cid", how="inner").reset_index(drop=True)
df_g["borehole"] = df_g["cid"].apply(extract_borehole)
ELEMENTS = ["Al", "Ca", "Mg", "K", "Fe", "Ti"]
for el in ELEMENTS:
    df_g[el] = pd.to_numeric(df_g[el].astype(str).str.replace("<", "", regex=False).str.strip(), errors="coerce")
df_g = df_g.dropna(subset=ELEMENTS).reset_index(drop=True)

Xg_raw = df_g[wl_cols].values.astype(np.float64)
Xg_d1 = sg_first_deriv(snv(Xg_raw), window=11, poly=2)
Yg = df_g[ELEMENTS].values.astype(np.float64)
g_groups = df_g["borehole"].values

oof_g = np.zeros_like(Yg)
for tr, te in GroupKFold(n_splits=10).split(Xg_d1, Yg, g_groups):
    mu, sd = Xg_d1[tr].mean(0), Xg_d1[tr].std(0) + 1e-8
    m = RidgeCV(alphas=np.logspace(-1, 5, 30)).fit((Xg_d1[tr] - mu) / sd, Yg[tr])
    oof_g[te] = np.clip(m.predict((Xg_d1[te] - mu) / sd), 0, None)

geo_res = {}
for j, el in enumerate(ELEMENTS):
    r2_el = float(r2_score(Yg[:, j], oof_g[:, j]))
    mae_el = float(mean_absolute_error(Yg[:, j], oof_g[:, j]))
    geo_res[el] = {"r2": r2_el, "mae": mae_el, "n": int(len(df_g))}
    print(f"  {el:4s} (n={len(df_g)}): Borehole-Grouped R2={r2_el:+.3f}, MAE={mae_el:.2f} wt%")

# -------------------------------------------------------------------------
# 7. Physical Interpretability & Error Audit (Sulfide/Albedo Quenching!)
# -------------------------------------------------------------------------
# Fit final Ridge on SNV+D1 for wavelength importance profile
mu_all, sd_all = X_d1.mean(0), X_d1.std(0) + 1e-8
rd_full = RidgeCV(alphas=np.logspace(-1, 5, 30)).fit((X_d1 - mu_all) / sd_all, Y_min)
# Save wavelength coefficients
coef_df = pd.DataFrame(rd_full.coef_.T, columns=MINERALS)
coef_df.insert(0, "wavelength_nm", wls)
coef_df.to_csv(os.path.join(OUT_DIR, "wavelength_coefficients_ridge_d1.csv"), index=False)

# Error audit on best Borehole-Grouped model (compare CNN_1D vs Ridge_SNV_D1)
best_model_name = max(["Ridge_SNV_D1", "CNN_1D", "PLSR_SNV_D1"], key=lambda k: res_grp[k]["mean_r2_maj5"])
best_pred = oof_grp[best_model_name]
sample_mae_maj5 = np.mean(np.abs(Y_min[:, [0,1,2,3,6]] - best_pred[:, [0,1,2,3,6]]), axis=1)

df_audit = df_m[["cid", "borehole", "series"] + MINERALS + ["Pyrite", "Goethite", "Hematite", "Quartz", "Hectorite"]].copy()
df_audit["albedo_mean"] = X_raw.mean(axis=1)
df_audit["mae_maj5"] = sample_mae_maj5
for j, m_col in enumerate(MINERALS):
    df_audit[f"pred_{m_col}"] = best_pred[:, j]
    df_audit[f"err_{m_col}"] = best_pred[:, j] - Y_min[:, j]

r_alb, p_alb = spearmanr(df_audit["albedo_mean"], df_audit["mae_maj5"])
r_pyr, p_pyr = spearmanr(df_audit["Pyrite"].fillna(0), df_audit["mae_maj5"])
r_feox, p_feox = spearmanr(df_audit["Goethite"].fillna(0) + df_audit["Hematite"].fillna(0), df_audit["mae_maj5"])

# Check dark-albedo (<0.20) vs bright-albedo (>=0.20) error
dark_mask = df_audit["albedo_mean"] < 0.20
err_audit = {
    "best_model_borehole_cv": best_model_name,
    "spearman_albedo_vs_mae": {"r": float(r_alb), "p": float(p_alb)},
    "spearman_pyrite_vs_mae": {"r": float(r_pyr), "p": float(p_pyr)},
    "spearman_feox_vs_mae": {"r": float(r_feox), "p": float(p_feox)},
    "n_dark_lt020": int(dark_mask.sum()),
    "mae_dark_lt020": float(df_audit.loc[dark_mask, "mae_maj5"].mean()),
    "mae_bright_ge020": float(df_audit.loc[~dark_mask, "mae_maj5"].mean()),
    "med_pyrite_dark": float(df_audit.loc[dark_mask, "Pyrite"].median()),
    "med_pyrite_bright": float(df_audit.loc[~dark_mask, "Pyrite"].median()),
}
print(f"\n=== Error & Physical Quenching Audit (best model: {best_model_name}) ===")
print(json.dumps(err_audit, indent=2))

# Save all results
summary = {
    "n_paired_qxrd": int(len(df_m)),
    "n_boreholes": int(df_m["borehole"].nunique()),
    "n_bands": int(len(wls)),
    "wl_min_nm": float(wls.min()),
    "wl_max_nm": float(wls.max()),
    "series_counts": df_m["series"].value_counts().to_dict(),
    "random_cv_10fold": res_rand,
    "borehole_grouped_cv_10fold": res_grp,
    "cross_series_transfer_pdc_to_ste": transfer_res,
    "geochem_borehole_cv": geo_res,
    "error_audit": err_audit,
}
with open(os.path.join(OUT_DIR, "spectral_model_results.json"), "w") as f:
    json.dump(summary, f, indent=2)

df_audit.to_csv(os.path.join(OUT_DIR, "swir_qxrd_audited_703.csv"), index=False)
print(f"\nCompleted full spectral pipeline in {time.time()-t0:.1f}s.")
