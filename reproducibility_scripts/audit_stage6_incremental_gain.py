import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.duration.hazard_regression import PHReg

OUT_DIR = r".\results\stage6_clinical"

# 1. Exact Analytical DeLong's Test (DeLong et al. 1988) for paired AUROC comparison (100% deterministic, zero RNG!)
def delong_paired(y_true, s1, s2):
    y = np.asarray(y_true, dtype=int)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    m, n = len(pos), len(neg)

    def struct_comp(s):
        sp, sn = s[pos], s[neg]
        # psi(x, y) = 1 if x > y, 0.5 if x == y, 0 if x < y
        diff = sp[:, None] - sn[None, :]
        psi = (diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)
        auc = psi.mean()
        v10 = psi.mean(axis=1)  # shape (m,)
        v01 = psi.mean(axis=0)  # shape (n,)
        return auc, v10, v01

    auc1, v10_1, v01_1 = struct_comp(np.asarray(s1, float))
    auc2, v10_2, v01_2 = struct_comp(np.asarray(s2, float))
    d10 = v10_1 - v10_2
    d01 = v01_1 - v01_2
    var_d = np.var(d10, ddof=1) / m + np.var(d01, ddof=1) / n
    se_d = np.sqrt(max(var_d, 1e-12))
    delta = auc1 - auc2
    z = delta / se_d
    p = 2.0 * stats.norm.sf(abs(z))
    return auc1, auc2, delta, delta - 1.96 * se_d, delta + 1.96 * se_d, p

m135 = pd.read_csv(os.path.join(OUT_DIR, "liver_gse135251_n216_scores.csv"), index_col=0).dropna(subset=["fibrosis", "Secreted10", "COL1A1"])
y = (m135["fibrosis"] >= 3).astype(int).values
print("=== 1. LIVER MASH (GSE135251, n=216) EXACT ANALYTICAL DELONG TEST (F3-4 vs F0-2) ===")
for name, sc in [("Secreted10 vs COL1A1", m135["Secreted10"].values), ("Attr4_UP_DN vs COL1A1", m135["Attr4_UP_DN"].values)]:
    a1, a2, d, lo, hi, p = delong_paired(y, sc, m135["COL1A1"].values)
    print(f"  {name:24s}: AUC={a1:.4f} vs {a2:.4f} | Delta-AUC={d:+.4f} (95% CI [{lo:+.4f}, {hi:+.4f}], DeLong p={p:.4e})")

# 2. Exact Harrell's C-index + Exact Leave-One-Patient-Out Jackknife SE/95%CI for Delta C-index (100% deterministic!)
def harrell_c(time, event, risk):
    num, den = 0.0, 0.0
    n = len(time)
    for i in range(n):
        if event[i] != 1: continue
        for j in range(n):
            if time[j] > time[i]:
                den += 1.0
                if risk[i] > risk[j]: num += 1.0
                elif risk[i] == risk[j]: num += 0.5
    return num / max(den, 1.0)

def jackknife_delta_c(time, event, r_comb, r_base):
    c_comb = harrell_c(time, event, r_comb)
    c_base = harrell_c(time, event, r_base)
    delta = c_comb - c_base
    n = len(time)
    jk = np.empty(n, dtype=np.float64)
    idx_all = np.arange(n)
    for i in range(n):
        m = idx_all != i
        jk[i] = harrell_c(time[m], event[m], r_comb[m]) - harrell_c(time[m], event[m], r_base[m])
    se = np.sqrt((n - 1.0) / n * np.sum((jk - jk.mean()) ** 2))
    z = delta / max(se, 1e-12)
    p = 2.0 * stats.norm.sf(abs(z))
    return c_base, c_comb, delta, delta - 1.96 * se, delta + 1.96 * se, p

print("\n=== 2. LUNG IPF MORTALITY (GSE70866) STRICT EXTERNAL INCREMENTAL C-INDEX (FROZEN COX WEIGHTS FROM FREIBURG+SIENA -> LEUVEN) ===")
disc = pd.read_csv(os.path.join(OUT_DIR, "lung_gse70866_GPL14550_ipf_survival.csv"), index_col=0).dropna(subset=["time_d", "event", "gap", "Secreted10"])
ext = pd.read_csv(os.path.join(OUT_DIR, "lung_gse70866_GPL17077_ipf_survival.csv"), index_col=0).dropna(subset=["time_d", "event", "gap", "Secreted10"])
disc["sec_z"] = (disc["Secreted10"] - disc["Secreted10"].mean()) / disc["Secreted10"].std()
ext["sec_z"] = (ext["Secreted10"] - ext["Secreted10"].mean()) / ext["Secreted10"].std()

b_gap = PHReg(disc["time_d"].values, disc[["gap"]].values, status=disc["event"].values).fit().params
b_comb = PHReg(disc["time_d"].values, disc[["gap", "sec_z"]].values, status=disc["event"].values).fit().params

for lbl, df in [("Discovery (Freiburg+Siena, n=112)", disc), ("Held-Out External (Leuven, n=64)", ext)]:
    r_gap = df[["gap"]].values @ b_gap
    r_sec = df["sec_z"].values
    r_comb = df[["gap", "sec_z"]].values @ b_comb
    c_sec = harrell_c(df["time_d"].values, df["event"].values, r_sec)
    cb, cc, d, lo, hi, p = jackknife_delta_c(df["time_d"].values, df["event"].values, r_comb, r_gap)
    print(f"  {lbl:34s} | C(GAP)={cb:.4f} | C(Sec10)={c_sec:.4f} | C(GAP+Sec10)={cc:.4f} | Delta-C={d:+.4f} (95% CI [{lo:+.4f}, {hi:+.4f}], JK p={p:.4f})")
