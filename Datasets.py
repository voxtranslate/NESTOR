"""
Dataset class of NESTOR: reads the DjadoFlood-30m archive (real data only) and provides everything the model needs:
daily climate drivers and GR4J discharge, 23 normalised terrain layers at 30 m, the HAND-FIM label generator
(flooded(p, t) = H_reach(t) - HAND_p >= 0.15 m), the 52 DEM-only reach descriptors, the spatial zones
(zone A = seen reaches, zone B = unseen 3 km blocks) and the exact critical discharge q*_p of every pixel.
Code copied unchanged from the NESTOR v3.1 script (class BertouaData).
"""
import glob
import os
import zipfile

import numpy as np
import pandas as pd


MARKER = os.path.join("jeux_entrainement", "variables_terrain_normalisees_30m.npz")


def find_root(c):
    """Folder of the dataset (the one that holds jeux_entrainement/ and sorties/). If only the zip is found
    (Config.DATASET_ZIP), it is extracted once into OUT_DIR/dataset."""
    if c.DATA_ROOT and os.path.exists(os.path.join(c.DATA_ROOT, MARKER)):
        return c.DATA_ROOT
    for r in c.SEARCH_ROOTS:
        hits = glob.glob(os.path.join(r, "**", MARKER), recursive=True)
        if hits:
            return os.path.dirname(os.path.dirname(hits[0]))
    for r in c.SEARCH_ROOTS:
        zips = glob.glob(os.path.join(r, "**", c.DATASET_ZIP), recursive=True)
        if zips:
            dest = os.path.join(c.OUT_DIR, "dataset")
            if not os.path.exists(os.path.join(dest, MARKER)) and not glob.glob(os.path.join(dest, "*", MARKER)):
                os.makedirs(dest, exist_ok=True)
                with zipfile.ZipFile(zips[0]) as z:
                    z.extractall(dest)
            hits = glob.glob(os.path.join(dest, "**", MARKER), recursive=True)
            return os.path.dirname(os.path.dirname(hits[0]))
    raise FileNotFoundError("DjadoFlood-30m not found: put DjadoFlood-30m.zip next to the code or set Config.DATA_ROOT")


def spatial_folds_full_grid(H, W, block, n, seed):
    """Exact re-implementation of lib_bertoua_ml.blocs_spatiaux applied to the full grid (Model 3 zones)."""
    rr, cc = np.mgrid[0:H, 0:W]
    b = (rr.ravel() // block) * 1000 + (cc.ravel() // block)
    ub = np.unique(b); rng = np.random.default_rng(seed); rng.shuffle(ub)
    pli = {k: i % n for i, k in enumerate(ub)}
    return np.array([pli[k] for k in b]).reshape(H, W)


class DjadoFloodDataset:
    """Everything the models need, read from the archive (no synthetic data)."""

    def __init__(self, c):
        self.c = c
        self.root = find_root(c)
        R = self.root; P1 = os.path.join(R, "sorties", "1_pretraitement")
        print("data root:", R, flush=True)
        # ---------------- climate and GR4J discharge (Model-1 conventions: P = forcing rainfall of GR4J)
        clim = pd.read_csv(os.path.join(P1, "climat_journalier_pretraite.csv"), parse_dates=["date"]).set_index("date")
        hyd = pd.read_csv(os.path.join(R, "sorties", "2_hydrologie", "debits_journaliers_Djadombe_1985_2026.csv"), index_col=0, parse_dates=True)
        df = clim.copy()
        df["P"] = hyd.P_forcage_mm.reindex(df.index).values
        df["Q"] = hyd.Q_Traverse_m3s.reindex(df.index).values
        df["q_mm"] = hyd.q_mm_j.reindex(df.index).values
        self.df = df; self.dates = df.index; self.N = len(df)
        jf = pd.to_datetime(pd.read_csv(os.path.join(P1, "fim_jours.csv")).iloc[:, 0])
        assert len(jf) == self.N and (jf.values == self.dates.values).all(), "HAND-FIM days and climate days differ"
        d = self.dates
        self.i_spin = int(np.searchsorted(d, pd.Timestamp(c.SPINUP_END), side="right"))
        self.i_tr = int(np.searchsorted(d, pd.Timestamp(c.TRAIN_END), side="right"))
        self.i_va = int(np.searchsorted(d, pd.Timestamp(c.VAL_END), side="right"))
        tr = slice(0, self.i_tr)
        X = df[c.CLIM_FEATS].values.astype("float64")
        self.mu_x = X[tr].mean(0); self.sd_x = X[tr].std(0) + 1e-6
        self.U = ((X - self.mu_x) / self.sd_x).astype("float32")
        self.Q = df.Q.values.astype("float64")
        ylog = np.log(self.Q + 1e-3)
        self.mu_y, self.sd_y = float(ylog[tr].mean()), float(ylog[tr].std())
        self.Yn = ((ylog - self.mu_y) / self.sd_y).astype("float32")
        self.var_Q = float(self.Q[tr].var())
        self.q_event = float(np.quantile(self.Q[tr], 0.95))
        Hm = max(c.HORIZONS)
        self.days_q = {"train": np.arange(self.i_spin, self.i_tr - Hm), "val": np.arange(self.i_tr, self.i_va - Hm),
                       "test": np.arange(self.i_va, self.N - Hm)}
        self.days_f = {"train": np.arange(self.i_spin, self.i_tr), "val": np.arange(self.i_tr, self.i_va), "test": np.arange(self.i_va, self.N)}
        qtr = self.Q[self.days_f["train"]]
        self.wet_train = self.days_f["train"][qtr >= np.quantile(qtr, c.WET_QUANTILE)]
        # ---------------- static terrain variables (23, z-scored, from the archive)
        z = np.load(os.path.join(R, "jeux_entrainement", "variables_terrain_normalisees_30m.npz"))
        self.Xs = z["X"]                       # float16 (1001, 1001, 23)
        self.noms = [str(n) for n in z["noms"]]
        self.H, self.W, self.Fs = self.Xs.shape
        self.Xs_flat = self.Xs.reshape(-1, self.Fs)
        self.hand_idx = self.noms.index("hand")
        self.ctx_idx = [i for i in range(self.Fs) if i != self.hand_idx]
        # ---------------- HAND-FIM label generator
        self.HSEG = np.load(os.path.join(P1, "fim_hauteur_troncons_jour.npy")).astype("float32")
        PSEG = np.load(os.path.join(P1, "fim_troncon_pixel.npy")); HAND = np.load(os.path.join(P1, "fim_hand.npy"))
        RIV = np.load(os.path.join(P1, "fim_lit_mineur.npy")); valide = np.load(os.path.join(P1, "masque_valide.npy"))
        self.OKF = (np.isfinite(HAND) & (PSEG >= 0) & ~RIV & valide)
        self.PS0 = np.where(self.OKF, PSEG, 0).ravel(); self.HAND0 = np.nan_to_num(HAND, nan=999).ravel()
        self.HAND_raw = HAND; self.PSEG = PSEG; self.RIV = RIV
        self.valide = valide
        self.n_seg = self.HSEG.shape[1]
        self.reach_sig, self.reach_names = self._reach_signatures()
        self.Fs_n = self.Fs + self.reach_sig.shape[1]
        self.noms_n = self.noms + self.reach_names
        self.reach_cols = list(range(self.Fs, self.Fs_n))
        # ---------------- zones (Zone B never touched in training or validation)
        self.pli = spatial_folds_full_grid(self.H, self.W, c.BLOCK_PX, c.N_FOLDS, c.SPLIT_SEED)
        zoneB = (self.pli == c.HOLDOUT_FOLD).ravel()
        okf = self.OKF.ravel()
        self.pix_A = np.where(okf & ~zoneB)[0]; self.pix_B = np.where(okf & zoneB)[0]
        self.zoneB_flat = zoneB
        # v3: every zone-A reach trains (no reach is held out); validation = zone-A pixels on 2013-2018 days
        self.pix_A_tr = self.pix_A; self.pix_A_va = self.pix_A
        hAtr = self.HAND0[self.pix_A_tr]; hAva = self.HAND0[self.pix_A_va]
        self.pools = {"uniform": self.pix_A_tr, "hand5": self.pix_A_tr[hAtr <= 5], "hand2": self.pix_A_tr[hAtr <= 2]}
        self.val_pools = {"uniform": self.pix_A_va, "hand5": self.pix_A_va[hAva <= 5], "hand2": self.pix_A_va[hAva <= 2]}
        # ---------------- exact critical discharge q*_p (label(p,t) == q_t >= q*_p, verified below)
        self.qstar = self._critical_discharge()
        self._verify_threshold_structure()
        print(f"days {self.N} | train {len(self.days_f['train'])} val {len(self.days_f['val'])} test {len(self.days_f['test'])} | "
              f"pixels zone A {len(self.pix_A)} (tr {len(self.pix_A_tr)}, val {len(self.pix_A_va)}) zone B {len(self.pix_B)} | "
              f"reach_feats {len(self.reach_names)} | ever-flooded {np.isfinite(self.qstar[okf]).sum()}", flush=True)

    # -- labels: flooded(p, t) = H_reach(t) - HAND_p >= 0.15 m  (HAND-FIM, exactly as the original pipeline)
    def labels(self, pix, days):
        h = self.HSEG[np.asarray(days)][:, self.PS0[pix]]               # (T, B)
        return ((h - self.HAND0[pix][None, :]) >= self.c.PROF_MIN).T      # (B, T)

    def _critical_discharge(self):
        q = self.df.q_mm.values; order = np.argsort(q, kind="stable"); qs = q[order]
        Hs = self.HSEG[order]
        out = np.full(self.H * self.W, np.inf, "float64")
        pix = np.where(self.OKF.ravel())[0]; seg = self.PS0[pix]; hd = self.HAND0[pix]
        for s in np.unique(seg):
            m = np.where(seg == s)[0]; col = np.maximum.accumulate(Hs[:, s])
            k = np.searchsorted(col, hd[m] + self.c.PROF_MIN - 1e-6, side="left"); k = np.minimum(k, len(col) - 1)
            for shift in (0, 1, 2):
                kk = np.minimum(k + shift, len(col) - 1)
                good = (col[kk] - hd[m]) >= self.c.PROF_MIN
                sel = good & ~np.isfinite(out[pix[m]])
                out[pix[m][sel]] = qs[kk[sel]]
        return out

    def _verify_threshold_structure(self, n=2000):
        rng = np.random.default_rng(0)
        ever = np.where(np.isfinite(self.qstar))[0]
        pick = rng.choice(ever, min(n, len(ever)), replace=False)
        lab = self.labels(pick, np.arange(self.N))
        pred = self.df.q_mm.values[None, :] >= self.qstar[pick][:, None]
        self.threshold_mismatch = int((lab != pred).sum())
        print(f"nested-threshold check: {self.threshold_mismatch} mismatches over {lab.size:,} pixel-days", flush=True)

    def static_n(self, pix):
        """Pixel terrain (23) + hypsometric & conveyance signature of the reach (NESTOR inputs)."""
        return np.concatenate([self.Xs_flat[pix].astype("float32"), self.reach_sig[self.PS0[pix]],
                               self.PS0[pix].astype("float32")[:, None]], 1)          # last column = reach id (not a feature)

    def _reach_signatures(self):
        """Full 52-feature hypsometric, conveyance (logK), and flooded-volume (logV) signature of each
        drainage reach from DEM products only (no labels)."""
        ok = (self.valide & np.isfinite(self.HAND_raw) & (self.PSEG >= 0)).ravel()
        seg = self.PSEG.ravel()[ok]; h = self.HAND_raw.ravel()[ok]; n = self.n_seg
        col = {nm: self.Xs_flat[ok, self.noms.index(nm)].astype("float64") for nm in
               ("altitude", "pente", "aire_drainee", "ruiss_T10", "cn2", "qp10_voisin", "ksat", "twi")}
        cnt = lambda m: np.bincount(seg[m], minlength=n).astype("float64")
        mean = lambda v, m: np.bincount(seg[m], weights=v[m], minlength=n) / np.maximum(cnt(m), 1)
        F, names = [], []
        for hk in self.c.REACH_HEIGHTS:
            F.append(np.log1p(cnt(h <= hk))); names.append(f"reach_area_HAND<={hk}m")
        for hk in (1.0, 3.0):
            F.append(mean(col["pente"], h <= hk)); names.append(f"reach_slope_HAND<={hk}m")
        riv = self.RIV.ravel()[ok]; nch = cnt(riv)
        zmax = np.full(n, -np.inf); zmin = np.full(n, np.inf); amax = np.full(n, -np.inf)
        np.maximum.at(zmax, seg[riv], col["altitude"][riv]); np.minimum.at(zmin, seg[riv], col["altitude"][riv])
        np.maximum.at(amax, seg[riv], col["aire_drainee"][riv])
        F.append(np.log1p(nch)); names.append("reach_channel_length")
        F.append(np.where(nch > 0, (zmax - zmin) / np.maximum(nch, 1), 0)); names.append("reach_channel_gradient")
        F.append(np.where(np.isfinite(amax), amax, 0)); names.append("reach_drainage_area")
        for nm in ("ruiss_T10", "cn2", "qp10_voisin", "ksat", "twi"):
            F.append(mean(col[nm], np.ones_like(seg, bool))); names.append(f"reach_mean_{nm}")
        F.append(np.log1p(cnt(np.ones_like(seg, bool)))); names.append("reach_n_pixels")
        # Full conveyance K(h) = (V/L) * (V/B)^(2/3) + flooded volume V(h) spectrum at 16 heights
        Lr = np.maximum(nch, 1) * 30.0 * 1.2
        for hk in self.c.CONVEYANCE_GRID:
            m = h < hk
            V = np.bincount(seg[m], weights=(hk - h[m]) * 900.0, minlength=n); B = cnt(m) * 900.0
            K = (V / Lr) * (V / np.maximum(B, 1.0)) ** (2.0 / 3.0)
            F.append(np.log1p(K)); names.append(f"reach_logK_h{hk:.2f}m")
            F.append(np.log1p(V)); names.append(f"reach_logV_h{hk:.2f}m")
        X = np.nan_to_num(np.column_stack(F))
        X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        return X.astype("float32"), names
