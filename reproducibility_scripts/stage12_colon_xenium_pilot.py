import os, gzip, urllib.request
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import stats
from scipy.spatial import cKDTree

OUT = r"./data_raw\stage12_nature_upgrade_pilot\colon_xenium"
os.makedirs(OUT, exist_ok=True)
BASE = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM8803nnn/GSM8803514/suppl"
FILES = [
    "GSM8803514_CD13_Inf_barcodes.tsv.gz",
    "GSM8803514_CD13_Inf_features.tsv.gz",
    "GSM8803514_CD13_Inf_cells.csv.gz",
    "GSM8803514_CD13_Inf_matrix.mtx.gz",
]
for fn in FILES:
    dst = os.path.join(OUT, fn)
    if not os.path.exists(dst) or os.path.getsize(dst) < 1000:
        print(f"Downloading {fn}...", flush=True)
        urllib.request.urlretrieve(f"{BASE}/{fn}", dst)
    print(f"  OK {fn} ({os.path.getsize(dst)/1e6:.2f} MB)", flush=True)

# Load Colon Crohn Xenium matrix & cell centroids!
with gzip.open(os.path.join(OUT, FILES[0]), "rt") as f: bcs = [l.strip() for l in f]
with gzip.open(os.path.join(OUT, FILES[1]), "rt") as f:
    feats = [l.strip().split("\t")[1] if "\t" in l else l.strip() for l in f]
cells = pd.read_csv(os.path.join(OUT, FILES[2]))
mat = sio.mmread(gzip.open(os.path.join(OUT, FILES[3]), "rb")).tocsr()
print(f"COLON XENIUM GSM8803514: matrix={mat.shape} (genes x cells) | cells_csv={cells.shape} | cols={list(cells.columns)[:10]}")

# Align cell order & QC (transcript_counts >= 10)
g2i = {g: i for i, g in enumerate(feats)}
X_c = mat.T.tocsc()  # cells x genes
tot = np.asarray(X_c.sum(axis=1)).ravel().astype(np.float64)
qc = tot >= 10.0
print(f"QC cells (>=10 transcripts): {qc.sum():,} / {len(tot):,}")

def get_g(g):
    if g not in g2i: return np.zeros(len(tot))
    v = X_c[:, g2i[g]].toarray().ravel().astype(np.float64)
    return np.log1p(v / np.maximum(tot, 1.0) * 1000.0)

# Strictly marker-gated epithelial vs FAP+/POSTN+ activated fibroblast vs SPP1+/CD68+ macrophage!
epcam = get_g("EPCAM")
fap_fb = get_g("FAP") + get_g("POSTN") + get_g("ACTA2")
mac_sc = get_g("SPP1") + get_g("CD68") + get_g("TREM2")
epi_m = qc & (epcam > 1.5) & (fap_fb < 0.5) & (mac_sc < 0.5)
fb_m = qc & (fap_fb > 2.5) & (epcam < 0.3)
mac_m = qc & (mac_sc > 2.5) & (epcam < 0.3)
print(f"Cell compartments: Pure Epi={epi_m.sum():,} | ActFB (FAP/POSTN/ACTA2)={fb_m.sum():,} | Mac (SPP1/CD68/TREM2)={mac_m.sum():,}")

# Epithelial-vs-Fibroblast specificity for the 10 overlapping 58-UP genes
up10 = ["ITGB6", "ITGAV", "SOX4", "KRT7", "ANXA1", "CXCL1", "ICAM1", "TPM1", "TMSB10", "TYMP"]
up10 = [g for g in up10 if g in g2i]
xy = cells[["x_centroid", "y_centroid"]].values
d_fb, _ = cKDTree(xy[fb_m]).query(xy, k=1)
d_mac, _ = cKDTree(xy[mac_m]).query(xy, k=1)

# Define failed-repair vs homeostatic epithelial cells within Pure Epi (e.g. ITGB6+/KRT7+ vs ITGB6-/KRT7-)
fr_epi = epi_m & ((get_g("ITGB6") > 0) | (get_g("KRT7") > 0))
hm_epi = epi_m & (get_g("ITGB6") == 0) & (get_g("KRT7") == 0)
print(f"  FR-Epi (ITGB6+ or KRT7+): n={fr_epi.sum():,} | med dist to ActFB={np.median(d_fb[fr_epi]):.1f} um | <=30um={100*(d_fb[fr_epi]<=30).mean():.1f}%")
print(f"  Homeostatic Epi (neg):    n={hm_epi.sum():,} | med dist to ActFB={np.median(d_fb[hm_epi]):.1f} um | <=30um={100*(d_fb[hm_epi]<=30).mean():.1f}%")

# Tile into 500x500 um spatial grids (avoiding cell-level pseudoreplication; note N=1 Crohn sample!)
tx = (xy[:, 0] // 500.0).astype(int); ty = (xy[:, 1] // 500.0).astype(int)
tile_id = tx * 10000 + ty

# Lateral-isolated homeostatic-like Epi (>30um from FR-Epi AND >20um from Mac) <=30um vs >80um from ActFB!
d_fr, _ = cKDTree(xy[fr_epi]).query(xy, k=1)
iso_epi = epi_m & (d_mac > 20.0)
print("\n=== COLON CROHN XENIUM (GSM8803514): EPITHELIAL-VS-FIBROBLAST SPECIFICITY & TILE-PAIRED <=30um vs >80um ActFB ===")
for g in up10:
    vg = get_g(g)
    ratio = vg[epi_m].mean() / max(vg[fb_m].mean(), 1e-5)
    # Tile-paired across non-overlapping 500um tiles inside Pure Epi (>20um from Mac)
    near_t, far_t = [], []
    for tid in np.unique(tile_id[iso_epi]):
        tm = iso_epi & (tile_id == tid)
        nm = tm & (d_fb <= 30.0)
        fm = tm & (d_fb > 80.0)
        if nm.sum() >= 5 and fm.sum() >= 5:
            near_t.append(vg[nm].mean()); far_t.append(vg[fm].mean())
    if len(near_t) >= 5:
        pw = stats.wilcoxon(near_t, far_t).pvalue
        up_t = sum(a > b for a, b in zip(near_t, far_t))
        print(f"  {g:8s} (Epi/FB={ratio:5.2f}x): n_tiles={len(near_t):3d} | near30={np.median(near_t):.4f} vs far80={np.median(far_t):.4f} | up={up_t}/{len(near_t)} ({100*up_t/len(near_t):.1f}%) | p={pw:.2e}")
