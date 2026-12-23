"""
Inferencer of NESTOR: every inference, evaluation and saving step needed to write the article, strictly on the
held-out test period (2019-2026) and, for spatial generalisation, on the unseen zone B:
  * discharge skill (NSE, KGE, event CSI) at the four lead times;
  * daily flood maps: AUC-ROC, AUC-PR, F1, CSI, Brier, ECE on four pixel sets (zone A / zone B x uniform / HAND <= 5 m);
  * 3-seed probability-average ensemble and validation-selected reference seed;
  * exhaustive pixel-day evaluation with the discharge-vs-threshold error decomposition (GR4J as oracle);
  * susceptibility, return-period (Gumbel) and onset-discharge maps, implied flood depth, flood duration maps;
  * interpretability: permutation importance, gradient x input, integrated gradients, impulse response,
    learned time constants, monotone onset curves;
  * complexity profile (parameters, size, GFLOPs, latency); LaTeX (booktabs) versions of the tables.
Maps are written as .npy and as GeoTIFF (when rasterio is available). Code copied unchanged from the NESTOR v3.1
script (class Inferencer), restricted to the final model.
"""
import json
import math
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn import metrics as M

from Utils import (StreamMetrics, gumbel_fit, gumbel_T, jdump, kge, model_megabytes, n_params, nse, regression_metrics, sigm,
                   to_latex_booktabs)

warnings.filterwarnings("ignore", category=UserWarning)


class Inferencer:
    def __init__(self, c, data):
        self.c, self.d = c, data
        self.out = c.OUT_DIR; self.fig = os.path.join(self.out, "figures"); self.tab = os.path.join(self.out, "tables")
        self.maps = os.path.join(self.out, "maps")
        for p in (self.fig, self.tab, self.maps):
            os.makedirs(p, exist_ok=True)
        rng = np.random.default_rng(2026)
        hA, hB = data.HAND0[data.pix_A], data.HAND0[data.pix_B]
        n = c.EVAL_PIX_PER_SET
        pick = lambda pool: rng.choice(pool, min(n, len(pool)), replace=False)
        self.eval_sets = {"zoneA_uniform": pick(data.pix_A), "zoneA_HAND5m": pick(data.pix_A[hA <= 5]),
                          "zoneB_uniform": pick(data.pix_B), "zoneB_HAND5m": pick(data.pix_B[hB <= 5])}
        self.test_days = data.days_f["test"][::c.TEST_DATE_STRIDE]
        self.allpix = np.where(data.OKF.ravel())[0]
        self.profile = None
        try:
            import rasterio
            with rasterio.open(os.path.join(data.root, "geotiff", "altitude_m.tif")) as s:
                self.profile = s.profile
        except Exception as e:
            print("rasterio unavailable or GeoTIFF missing -> maps saved as .npy only:", e, flush=True)

    @torch.no_grad()
    def nestor_cache(self, model):
        d, dev = self.d, self.c.DEVICE; model.eval()
        U = torch.from_numpy(d.U).to(dev); tout = model.run_temporal(U)
        logq = tout["logq"].cpu().numpy()
        Qhat = np.exp(logq * d.sd_y + d.mu_y) - 1e-3
        stages = [model.stage(tout, h).cpu().numpy() for h in range(len(self.c.HORIZONS))]
        return dict(tout=tout, Qhat=Qhat, stages=stages)

    @torch.no_grad()
    def theta_tau(self, model, pix):
        th, ta = [], []; fast = model.thresh.reach_only(self.d.reach_cols) and not model.thresh.training
        for k in range(0, len(pix), 65536):
            x = torch.from_numpy(self.d.static_n(pix[k:k + 65536])).to(self.c.DEVICE)
            a, b, _ = model.thresh.forward_reach_cached(x) if fast else model.thresh(x); th.append(a.cpu().numpy()); ta.append(b.cpu().numpy())
        return np.concatenate(th), np.concatenate(ta)

    def nestor_grid_prob(self, model, cache, pix, days, h=0):
        th, ta = self.theta_tau(model, pix); s = cache["stages"][h][days]
        return sigm((s[None, :] - th[:, None]) / ta[:, None])

    def nestor_pair_prob(self, model, cache, pix, days):
        out = []
        for k in range(0, len(pix), 65536):
            p, dd = pix[k:k + 65536], days[k:k + 65536]
            with torch.no_grad():
                x = torch.from_numpy(self.d.static_n(p)).to(self.c.DEVICE)
                out.append(torch.sigmoid(model.pair_logits(cache["tout"], torch.as_tensor(dd, device=self.c.DEVICE), x)).cpu().numpy())
        return np.concatenate(out)

    def ensemble_Q(self, cache_list):
        return np.mean([c["Qhat"] for c in cache_list], axis=0)

    def ensemble_grid_prob(self, models, cache_list, pix, days, h=0):
        return np.mean([self.nestor_grid_prob(m, c, pix, days, h=h) for m, c in zip(models, cache_list)], axis=0)

    def ensemble_pair_prob(self, models, cache_list, pix, days):
        return np.mean([self.nestor_pair_prob(m, c, pix, days) for m, c in zip(models, cache_list)], axis=0)

    def ensemble_susceptibility(self, models, cache_list, pix):
        return np.mean([self.nestor_susceptibility(m, c, pix) for m, c in zip(models, cache_list)], axis=0)

    # ------------------------------------------------------------------ v2: exhaustive evaluation (every pixel, every test day)
    def exhaustive_counts(self, th_all, s_test):
        """Hard decision (p >= 0.5 <=> s >= theta). Truth: flooded(p, t) <=> q_t >= q*_p (verified exactly on the
        labels). Returns per-pixel (true flooded days, predicted flooded days, hits) over the test days."""
        d = self.d; qte = d.df.q_mm.values[d.days_q["test"]]; qs = d.qstar[self.allpix]
        order = np.argsort(-qte, kind="stable"); s_ord = s_test[order]; q_ord = qte[order]
        m = np.searchsorted(-q_ord, -qs, side="right")
        pr = len(s_test) - np.searchsorted(np.sort(s_test), th_all, side="left")
        hits = np.zeros(len(self.allpix), np.int64)
        for mm in np.unique(m[m > 0]):
            idx = np.where(m == mm)[0]; srt = np.sort(s_ord[:mm])
            hits[idx] = mm - np.searchsorted(srt, th_all[idx], side="left")
        return m, pr, hits

    @staticmethod
    def _cont(m, pr, h, sel):
        TP = int(h[sel].sum()); FN = int((m - h)[sel].sum()); FP = int((pr - h)[sel].sum())
        return dict(TP=TP, FP=FP, FN=FN, POD=TP / max(TP + FN, 1), FAR=FP / max(TP + FP, 1), CSI=TP / max(TP + FP + FN, 1),
                    F1=2 * TP / max(2 * TP + FP + FN, 1))

    def exhaustive_eval(self, th_all, stages):
        """stages: {label: stage over days_q['test']} (e.g. predicted vs GR4J 'oracle' discharge) -> table and the
        per-pixel counts of the first label. With the oracle stage the remaining error is the threshold error only."""
        zB = self.d.zoneB_flat[self.allpix]; rows, first = [], None
        for lab, st in stages.items():
            m, pr, h = self.exhaustive_counts(th_all, st)
            first = first or (m, pr, h)
            for zn, sel in (("zone A (seen reaches)", ~zB), ("zone B (unseen)", zB)):
                rows.append(dict(stage=lab, set=zn, **self._cont(m, pr, h, sel)))
        return pd.DataFrame(rows), first

    def onset_ratio(self):
        q = self.d.df.q_mm.values; ok = q > 0.01
        return float(np.median(self.d.Q[ok] / q[ok]))           # GR4J: Q (m3/s) = constant x q (mm/d)

    def implied_depth(self, th_all, s_val):
        """Water level of each reach = highest HAND among its predicted-flooded pixels + PROF_MIN (the HAND-FIM rule);
        depth_p = level - HAND_p. Possible because theta is monotone in HAND inside a reach."""
        d = self.d; seg = d.PS0[self.allpix]; hand = d.HAND0[self.allpix]; fl = th_all <= s_val
        wl = np.full(d.n_seg, -np.inf); np.maximum.at(wl, seg[fl], hand[fl])
        return np.where(fl, wl[seg] + self.c.PROF_MIN - hand, np.nan)

    def reference_depth(self, day):
        d = self.d; dep = d.HSEG[day, d.PS0[self.allpix]] - d.HAND0[self.allpix]
        return np.where(dep >= self.c.PROF_MIN, dep, np.nan)

    # ------------------------------------------------------------------ v2: new maps and figures
    def _zone_contour(self, ax, box):
        zb = self.d.zoneB_flat.reshape(self.d.H, self.d.W)[box].astype(float)
        ax.contour(zb, levels=[0.5], colors="0.25", linewidths=0.5)


    def fig_split_map(self):
        d = self.d; cls = np.full(d.H * d.W, np.nan)
        cls[d.pix_A_tr] = 0; cls[d.pix_B] = 2
        ever = np.isfinite(d.qstar); cls[ever & (cls == 0)] = 3; cls[ever & (cls == 2)] = 5
        cls = cls.reshape(d.H, d.W); cls[d.RIV] = 6
        cols_ = ["#d9d9d9", "#fdd0a2", "#525252", "#d94801", "#000000"]
        labs_ = ["zone A, training reaches", "zone B (unseen, test)", "flood-prone, training", "flood-prone, zone B", "river channel"]
        code = [0, 2, 3, 5, 6]
        remap = np.full(7, np.nan); remap[code] = np.arange(len(code))
        cls2 = np.where(np.isfinite(cls), remap[np.nan_to_num(cls, nan=0).astype(int)], np.nan)
        cm = matplotlib.colors.ListedColormap(cols_)
        fig, ax = plt.subplots(figsize=(6.2, 5.4))
        im = ax.imshow(cls2, cmap=cm, norm=matplotlib.colors.BoundaryNorm(np.arange(-.5, len(code) + 0.5), len(code)), interpolation="nearest")
        cb = fig.colorbar(im, ax=ax, shrink=0.8, ticks=range(len(code)))
        cb.ax.set_yticklabels(labs_, fontsize=7)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title("spatial split (3 km blocks) and flood-prone pixels (flooded at least once 1985-2026)", fontsize=8)
        fig.savefig(os.path.join(self.fig, "F15_spatial_split_map.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

    def fig_onset_error(self, Qhat_c, ratio):
        d = self.d; qs = d.qstar[self.allpix]; ever = np.isfinite(qs)
        lr = np.full(len(self.allpix), np.nan); lr[ever] = np.log10(np.maximum(Qhat_c[ever], 1e-6) / (ratio * qs[ever]))
        G = self._grid(lr, self.allpix); self.save_map("onset_discharge_log10_error", G)
        box = self._flood_box([np.isfinite(G)])
        fig, axs = plt.subplots(1, 2, figsize=(12, 5.0), gridspec_kw=dict(width_ratios=[1.6, 1]))
        im = axs[0].imshow(G[box], cmap="RdBu_r", vmin=-0.5, vmax=0.5, interpolation="nearest"); self._zone_contour(axs[0], box)
        fig.colorbar(im, ax=axs[0], shrink=0.8, label="log10(predicted / true onset discharge)")
        axs[0].set_title("onset-discharge error, flood-prone pixels (red: threshold too high -> misses); line = zone B", fontsize=8)
        axs[0].set_xticks([]); axs[0].set_yticks([])
        zB = d.zoneB_flat[self.allpix]
        for sel, nm, col in ((~zB & ever, "zone A", "#2171b5"), (zB & ever, "zone B (unseen)", "#d94801")):
            axs[1].hist(np.clip(lr[sel], -1, 1), bins=80, histtype="step", color=col, lw=1.3, density=True,
                        label=f"{nm}: median {np.median(lr[sel]):+.3f}, within x1.25: {np.mean(np.abs(lr[sel]) <= np.log10(1.25)):.0%}")
        axs[1].axvline(0, c="0.3", lw=0.6); axs[1].set_xlabel("log10(predicted / true onset discharge)"); axs[1].set_ylabel("density")
        axs[1].legend(frameon=False, fontsize=7); axs[1].spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(self.fig, "F16_onset_discharge_error.png"), dpi=200); plt.close(fig)
        return lr

    def fig_depth(self, th_all, peak, s_peak, Ts_stage):
        d = self.d; ref = self.reference_depth(peak); hat = self.implied_depth(th_all, s_peak)
        Gr, Gh = self._grid(ref, self.allpix), self._grid(hat, self.allpix)
        both = np.isfinite(ref) & np.isfinite(hat); zB = d.zoneB_flat[self.allpix]; stats = {}
        for nm, sel in (("zone A", ~zB), ("zone B", zB)):
            e = hat[both & sel] - ref[both & sel]
            stats[nm] = dict(n_hits=int((both & sel).sum()), bias_m=float(e.mean()) if len(e) else np.nan,
                             RMSE_m=float(np.sqrt((e ** 2).mean())) if len(e) else np.nan, MAE_m=float(np.abs(e).mean()) if len(e) else np.nan)
        self.save_map("depth_reference_peak", Gr); self.save_map("depth_implied_peak", Gh)
        TT = {T: self._grid(self.implied_depth(th_all, sT), self.allpix) for T, sT in Ts_stage.items()}
        for T, g in TT.items():
            self.save_map(f"depth_implied_T{T}yr", g)
        # archive reference T-year depths (Gumbel on each reach's annual-max stage, etape1b_hand_fim.py)
        P1 = os.path.join(d.root, "sorties", "1_pretraitement"); arch = {}
        for T in (10, 100):
            f = os.path.join(P1, f"fim_profondeur_T{T}.npy")
            if os.path.exists(f) and T in TT:
                ref_T = np.load(f).astype("float32"); ref_T = np.where(d.OKF & (ref_T >= self.c.PROF_MIN), ref_T, np.nan); arch[T] = ref_T
                a_, b_ = np.isfinite(ref_T), np.isfinite(TT[T]); tp, fp, fn = (a_ & b_).sum(), (~a_ & b_).sum(), (a_ & ~b_).sum()
                e = (TT[T] - ref_T)[a_ & b_]
                stats[f"T{T}yr_vs_archive"] = dict(extent_CSI=float(tp / max(tp + fp + fn, 1)), area_ref_km2=float(a_.sum() * 9e-4),
                                                   area_pred_km2=float(b_.sum() * 9e-4), depth_RMSE_m=float(np.sqrt((e ** 2).mean())) if len(e) else np.nan,
                                                   depth_bias_m=float(e.mean()) if len(e) else np.nan)
        box = self._flood_box([np.isfinite(Gr), np.isfinite(Gh)] + [np.isfinite(g) for g in TT.values()])
        fig, axs = plt.subplots(2, 3, figsize=(13, 8.2)); vmax = float(np.nanpercentile(np.r_[ref[np.isfinite(ref)], 0.5], 99))
        for a, g, t in ((axs[0, 0], Gr, f"HAND-FIM reference depth {d.dates[peak].date()}"), (axs[0, 1], Gh, "NESTOR implied depth (same day)")):
            im = a.imshow(g[box], cmap="Blues", vmin=0, vmax=vmax, interpolation="nearest"); a.set_title(t, fontsize=8); fig.colorbar(im, ax=a, shrink=0.75, label="m")
        im = axs[0, 2].imshow((Gh - Gr)[box], cmap="RdBu_r", vmin=-0.3, vmax=0.3, interpolation="nearest")
        axs[0, 2].set_title(f"implied - reference (hits); RMSE A {stats['zone A']['RMSE_m']:.2f} m, B {stats['zone B']['RMSE_m']:.2f} m", fontsize=8)
        fig.colorbar(im, ax=axs[0, 2], shrink=0.75, label="m")
        row2 = ([(arch[10], "archive reference depth, 10-year (reach-stage Gumbel)")] if 10 in arch else []) + \
               [(g, f"NESTOR implied depth, {T}-year discharge") for T, g in TT.items()]
        for a, (g, t) in zip(axs[1], row2[:3]):
            im = a.imshow(g[box], cmap="Blues", vmin=0, vmax=max(vmax, 0.5), interpolation="nearest"); a.set_title(t, fontsize=8)
            fig.colorbar(im, ax=a, shrink=0.75, label="m")
        for a in axs.ravel():
            a.set_xticks([]); a.set_yticks([])
        fig.tight_layout(); fig.savefig(os.path.join(self.fig, "F17_implied_flood_depth.png"), dpi=200); plt.close(fig)
        return stats

    def fig_duration_csi(self, m, pr, h):
        nyr = len(self.d.days_q["test"]) / 365.25
        Gr = self._grid(np.where(m > 0, m / nyr, np.nan), self.allpix); Gp = self._grid(np.where(pr > 0, pr / nyr, np.nan), self.allpix)
        denom = m + pr - h; Gc = self._grid(np.where(denom > 0, h / np.maximum(denom, 1), np.nan), self.allpix)
        for nm, g in (("flood_days_per_year_reference_test", Gr), ("flood_days_per_year_predicted_test", Gp), ("csi_per_pixel_test", Gc)):
            self.save_map(nm, g)
        box = self._flood_box([np.isfinite(Gr), np.isfinite(Gp)])
        fig, axs = plt.subplots(1, 3, figsize=(14, 4.6)); vmax = float(np.nanpercentile(Gr, 99))
        for a, g, t in ((axs[0], Gr, "reference flooded days per year (test 2019-2026)"), (axs[1], Gp, "predicted flooded days per year (p >= 0.5)")):
            im = a.imshow(g[box], cmap="viridis", vmin=0, vmax=vmax, interpolation="nearest"); a.set_title(t, fontsize=8); fig.colorbar(im, ax=a, shrink=0.8, label="days / yr")
            self._zone_contour(a, box)
        im = axs[2].imshow(Gc[box], cmap="magma", vmin=0, vmax=1, interpolation="nearest"); self._zone_contour(axs[2], box)
        axs[2].set_title("per-pixel critical success index over the test days", fontsize=8); fig.colorbar(im, ax=axs[2], shrink=0.8, label="CSI")
        for a in axs:
            a.set_xticks([]); a.set_yticks([])
        fig.tight_layout(); fig.savefig(os.path.join(self.fig, "F18_flood_duration_and_pixel_skill.png"), dpi=200); plt.close(fig)

    def fig_ensemble_spread(self, models):
        d = self.d; ths = np.stack([self.theta_tau(m, self.allpix)[0] for m in models])
        sd_fac = np.exp(ths.std(0) * d.sd_y); ever = np.isfinite(d.qstar[self.allpix])
        G = self._grid(np.where(ever, sd_fac, np.nan), self.allpix); self.save_map("ensemble_onset_spread_factor", G)
        box = self._flood_box([np.isfinite(G)])
        fig, ax = plt.subplots(figsize=(6.4, 5.2)); im = ax.imshow(G[box], cmap="magma_r", vmin=1, vmax=float(np.nanpercentile(G, 99)), interpolation="nearest")
        self._zone_contour(ax, box); fig.colorbar(im, ax=ax, shrink=0.8, label="seed spread of onset discharge, exp(sd(theta) sd_y)")
        ax.set_title("disagreement of the 3 seeds on the onset discharge (flood-prone pixels); line = zone B", fontsize=8); ax.set_xticks([]); ax.set_yticks([])
        fig.savefig(os.path.join(self.fig, "F19_ensemble_onset_spread.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

    def fig_training_curves(self, run_dirs):
        """F00: training vs validation curves of NESTOR (every seed)."""
        H = []
        for s, dr in run_dirs.items():
            f = os.path.join(dr, "history.csv")
            if os.path.exists(f):
                H.append(pd.read_csv(f).assign(experiment="NESTOR", seed=s))
        if not H:
            return
        H = pd.concat(H); H.to_csv(os.path.join(self.tab, "training_history_all_runs.csv"), index=False)
        fig, axs = plt.subplots(1, 3, figsize=(14, 3.8)); nst = H
        for s, g in nst.groupby("seed"):
            axs[0].plot(g.step, g.train_q, c="#9ecae1", lw=0.9); axs[0].plot(g.step, g.val_q, c="#08519c", lw=1.1)
            axs[1].plot(g.step, g.train_flood, c="#fdae6b", lw=0.9); axs[1].plot(g.step, g.val_flood, c="#a63603", lw=1.1)
            axs[2].plot(g.step, g.val_AP, c="#54278f", lw=1.1)
        axs[0].plot([], [], c="#9ecae1", label="training"); axs[0].plot([], [], c="#08519c", label="validation"); axs[0].legend(frameon=False, fontsize=7)
        axs[1].plot([], [], c="#fdae6b", label="training"); axs[1].plot([], [], c="#a63603", label="validation"); axs[1].legend(frameon=False, fontsize=7)
        axs[0].set_ylabel("discharge loss"); axs[1].set_ylabel("flood BCE"); axs[1].set_yscale("log"); axs[2].set_ylabel("validation AUC-PR")
        for a in axs:
            a.set_xlabel("step"); a.spines[["top", "right"]].set_visible(False)
        fig.suptitle("NESTOR, 3 seeds: training vs validation", fontsize=9); fig.tight_layout()
        fig.savefig(os.path.join(self.fig, "F00a_training_vs_validation_NESTOR.png"), dpi=200); plt.close(fig)

    # ------------------------------------------------------------------ evaluations (test-only)
    def eval_grid(self, prob_fn, days, h=0, sets=None):
        """prob_fn(pix, days) -> (B,T); labels taken at day t+h (forecast of the map h days ahead)."""
        res = {}
        for name, pix in self.eval_sets.items():
            if sets and name not in sets:
                continue
            sm = StreamMetrics(); dd = days[days + h < self.d.N]
            for k in range(0, len(pix), self.c.EVAL_PIX_CHUNK):
                p = pix[k:k + self.c.EVAL_PIX_CHUNK]
                sm.update(prob_fn(p, dd), self.d.labels(p, dd + h))
            res[name] = sm.result()
        return res

    def eval_discharge(self, Q):
        """Evaluate discharge strictly on the held-out test period (2019-2026)."""
        d = self.d; days = d.days_q["test"]; out = {}
        for k, h in enumerate(self.c.HORIZONS):
            ok = np.isfinite(Q[days, k])
            out[f"J+{h}"] = regression_metrics(d.Q[days + h][ok], Q[days, k][ok], d.q_event)
        return out

    def released_rows(self):
        base = os.path.join(self.d.root, "jeux_entrainement")
        f = os.path.join(base, "jeu_modele3_echantillons.csv")
        if not os.path.exists(f):
            f = os.path.join(base, "jeu_modele3_echantillons.csv.gz")
        t = pd.read_csv(f, parse_dates=["date"]); t = t[t.periode == "test"].reset_index(drop=True)
        pos = {dt: i for i, dt in enumerate(self.d.dates)}
        t["pix"] = t.row.values * self.d.W + t.col.values; t["day"] = t.date.map(pos).values
        return t

    def eval_released(self, t, p):
        subsets = {"test_known_zone_A": t.zone == "A", "test_unseen_zone_B": t.zone == "B",
                   "test_natural_sample": t.type_tirage == "naturel", "test_near_river_HAND5m": t.type_tirage == "proche_riviere",
                   "test_floodplain_WHEN": t.type_tirage == "plaine_inondable"}
        res = {}
        for k, m in subsets.items():
            m = m.values
            if m.sum() and t.inonde.values[m].sum():
                sm = StreamMetrics(); sm.update(p[m], t.inonde.values[m] > 0); res[k] = sm.result()
        return res

    def area_series(self, prob_day_fn, days):
        """Flooded area (km2) per test date on the 90 m grid: truth (HAND-FIM) vs expected predicted area."""
        s = self.c.GRID_STRIDE; d = self.d
        rr, cc = np.mgrid[0:d.H:s, 0:d.W:s]; flat = (rr * d.W + cc).ravel(); flat = flat[d.OKF.ravel()[flat]]
        cell = (30 * s) ** 2 / 1e6; rows = []
        for k in range(0, len(days), 64):
            dd = days[k:k + 64]
            lab = np.zeros(len(dd)); pr = np.zeros(len(dd)); hd = np.zeros(len(dd))
            for i in range(0, len(flat), 16384):
                f = flat[i:i + 16384]; lab += d.labels(f, dd).sum(0) * cell; pp = prob_day_fn(f, dd).astype("float64")
                pr += pp.sum(0) * cell; hd += (pp >= 0.5).sum(0) * cell
            rows += [dict(date=d.dates[t], km2_true=float(a), km2_pred=float(b), km2_pred_p05=float(e)) for t, a, b, e in zip(dd, lab, pr, hd)]
        return pd.DataFrame(rows)

    @staticmethod
    def area_metrics(a):
        """Expected area (sum of probabilities) and p >= 0.5 area. The expected area adds the small probabilities of
        ~0.9 M dry pixels, which is why its rank correlation on all days (mostly zero true area) is low; the rank
        correlation is therefore also given on flood days only (true or predicted area > 0)."""
        o = a.km2_true.values
        if o.std() == 0:
            return {}
        out = {}
        for tag, col in (("", "km2_pred"), ("p05_", "km2_pred_p05")):
            if col not in a:
                continue
            s = a[col].values; fl = (o > 0) | (s > 1e-3 if tag == "" else s > 0)
            out.update({f"{tag}NSE": nse(o, s), f"{tag}KGE": kge(o, s), f"{tag}pearson": float(np.corrcoef(o, s)[0, 1]),
                        f"{tag}spearman_all_days": float(pd.Series(o).corr(pd.Series(s), method="spearman")),
                        f"{tag}spearman_flood_days": float(pd.Series(o[fl]).corr(pd.Series(s[fl]), method="spearman")) if fl.sum() > 2 else np.nan,
                        f"{tag}PBIAS": float(100 * (s.sum() - o.sum()) / max(o.sum(), 1e-9))})
        return out

    # ------------------------------------------------------------------ susceptibility (Model-2 task, evaluated strictly on test)
    def susceptibility_rows(self):
        t = pd.read_csv(os.path.join(self.d.root, "jeux_entrainement", "jeu_modele2_susceptibilite.csv"))
        t["pix"] = t.row.values * self.d.W + t.col.values
        t["zoneB"] = self.d.zoneB_flat[t.pix.values]
        return t

    def nestor_susceptibility(self, model, cache, pix, period="label"):
        """Expected annual flood frequency = mean over years of P(annual-max stage >= theta).
        period="label": the years that define the archive's label (flooded >= 1 year in 10, SUSC_YEARS), so score and
        label measure the same thing; period="test": test years 2019-2026 only. The stage is always the model's own
        prediction (no label enters the score)."""
        d = self.d
        if period == "test":
            test_days = d.days_f["test"]
        else:
            yy = d.dates.year.values; test_days = np.where((yy >= self.c.SUSC_YEARS[0]) & (yy <= self.c.SUSC_YEARS[1]))[0]
        s = cache["stages"][0][test_days]; yrs = d.dates[test_days].year.values
        smax = pd.Series(s).groupby(yrs).max().values
        th, ta = self.theta_tau(model, pix)
        return sigm((smax[None, :] - th[:, None]) / ta[:, None]).mean(1)

    # ------------------------------------------------------------------ interpretability (strictly on test set)
    def permutation_importance(self, model, cache, pix, days):
        """Drop of test AUC-PR on zone B when one terrain variable is permuted (threshold encoder only)."""
        d = self.d; lab = d.labels(pix, days); base_x = d.static_n(pix)
        def ap(x):
            with torch.no_grad():
                th, ta, _ = model.thresh(torch.from_numpy(x).to(self.c.DEVICE))
            p = sigm((cache["stages"][0][days][None, :] - th.cpu().numpy()[:, None]) / ta.cpu().numpy()[:, None])
            sm = StreamMetrics(); sm.update(p, lab); return sm.result()["AUC_PR"]
        base = ap(base_x); rows = []; rng = np.random.default_rng(0)
        for j, nm in enumerate(d.noms_n):
            drops = []
            for _ in range(self.c.N_PERM_REPEATS):
                x = base_x.copy(); x[:, j] = rng.permutation(x[:, j]); drops.append(base - ap(x))
            rows.append(dict(variable=nm, drop_AUC_PR_mean=float(np.mean(drops)), drop_AUC_PR_sd=float(np.std(drops))))
        return base, pd.DataFrame(rows).sort_values("drop_AUC_PR_mean", ascending=False)

    def attribution(self, model, day):
        """Gradient x input of the stage at test `day` w.r.t. every input variable over the previous IG_DAYS days."""
        d, dev = self.d, self.c.DEVICE; model.eval()
        U = torch.from_numpy(d.U).to(dev).requires_grad_(True)
        tout = model.run_temporal(U); s = model.stage(tout, 0)[day]
        g, = torch.autograd.grad(s, U)
        L = self.c.IG_DAYS; a = (g * U).detach().cpu().numpy()[max(0, day - L + 1):day + 1][::-1]
        return a

    def impulse_response(self, model, day, mm=20.0, length=365):
        """Response of predicted discharge to an extra `mm` of rain on one test day (finite difference)."""
        d, dev = self.d, self.c.DEVICE; ip = self.c.CLIM_FEATS.index("P")
        U0 = torch.from_numpy(d.U).to(dev); U1 = U0.clone(); U1[day, ip] += mm / float(d.sd_x[ip])
        if "P_era5" in self.c.CLIM_FEATS:
            ie = self.c.CLIM_FEATS.index("P_era5"); U1[day, ie] += mm / float(d.sd_x[ie])
        with torch.no_grad():
            q0 = np.exp(model.run_temporal(U0)["logq"][:, 0].cpu().numpy() * d.sd_y + d.mu_y)
            q1 = np.exp(model.run_temporal(U1)["logq"][:, 0].cpu().numpy() * d.sd_y + d.mu_y)
        return (q1 - q0)[day:day + length]

    # ------------------------------------------------------------------ maps
    def full_maps(self, model, cache):
        d = self.d; pix = np.where(d.OKF.ravel())[0]
        th, ta = self.theta_tau(model, pix)
        TH = np.full(d.H * d.W, np.nan, "float32"); TA = TH.copy(); TH[pix] = th; TA[pix] = ta
        TH, TA = TH.reshape(d.H, d.W), TA.reshape(d.H, d.W)
        Qc = np.exp(np.clip(TH * d.sd_y + d.mu_y, None, 30)) - 1e-3
        yrs = d.dates.year.values; am = pd.Series(d.Q[:d.i_tr]).groupby(yrs[:d.i_tr]).max().values
        u, b = gumbel_fit(am); Tret = gumbel_T(Qc, u, b)
        susc = np.full(d.H * d.W, np.nan, "float32"); susc[pix] = self.nestor_susceptibility(model, cache, pix); susc = susc.reshape(d.H, d.W)
        return dict(theta=TH, tau=TA, Q_crit_m3s=Qc, return_period_yr=Tret, susceptibility=susc)

    def save_map(self, name, arr):
        np.save(os.path.join(self.maps, name + ".npy"), arr.astype("float32"))
        if self.profile is not None:
            import rasterio
            out_arr = arr.astype("float32").copy()
            if name == "Q_crit_m3s":
                # Mask non-floodable upland pixels (> 20x max discharge) as nodata for clean GIS display
                out_arr[out_arr > float(np.nanmax(self.d.Q)) * 20.0] = np.nan
            p = self.profile.copy(); p.update(dtype="float32", count=1, nodata=-9999, compress="deflate")
            with rasterio.open(os.path.join(self.maps, name + ".tif"), "w", **p) as dst:
                dst.write(np.nan_to_num(out_arr, nan=-9999, posinf=-9999), 1)

    # ------------------------------------------------------------------ figures (strictly test-period / unseen Zone B)
    def fig_hydrograph(self, preds):
        d = self.d; days = d.days_q["test"]; t = d.dates[days]
        fig, axs = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True, gridspec_kw=dict(height_ratios=[1, 2.4]))
        axs[0].bar(t, d.df.P.values[days], width=1, color="0.45"); axs[0].invert_yaxis(); axs[0].set_ylabel("rain (mm/d)")
        axs[1].plot(t, d.Q[days], c="k", lw=1.0, label="GR4J target")
        for (nm, Q), col in zip(preds.items(), ["#c0392b", "#2471a3", "#7d3c98", "#1e8449"]):
            axs[1].plot(t, Q[days, 0], lw=0.8, c=col, label=nm)
        axs[1].axhline(d.q_event, ls=":", c="0.4", lw=0.8, label="Q95 (event threshold)")
        axs[1].set_ylabel("discharge at Traverse (m$^3$/s)"); axs[1].legend(frameon=False, fontsize=8, ncol=3)
        for a in axs:
            a.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(self.fig, "F01_hydrograph_test.png"), dpi=200); plt.close(fig)

    def fig_maps(self, mp, peak_day, prob_peak, truth_peak):
        d = self.d
        fig, axs = plt.subplots(2, 3, figsize=(15, 9.6))
        def show(a, arr, title, cmap, norm=None, lab=""):
            im = a.imshow(arr, cmap=cmap, norm=norm, interpolation="nearest"); a.set_title(title, fontsize=10); a.set_xticks([]); a.set_yticks([])
            fig.colorbar(im, ax=a, shrink=0.75, label=lab)
        qc = np.where(mp["Q_crit_m3s"] < np.nanmax(d.Q) * 3, mp["Q_crit_m3s"], np.nan)
        show(axs[0, 0], qc, "critical discharge at Traverse (flood onset)", "viridis_r", matplotlib.colors.LogNorm(vmin=max(np.nanmin(qc), 0.1), vmax=np.nanmax(qc)) if np.isfinite(qc).any() else None, "m$^3$/s")
        rp = np.where(mp["return_period_yr"] <= 500, mp["return_period_yr"], np.nan)
        show(axs[0, 1], rp, "return period of flood onset (Gumbel, 1985-2012)", "magma_r", matplotlib.colors.LogNorm(vmin=1, vmax=500), "years")
        show(axs[0, 2], mp["susceptibility"], "expected annual flood frequency (1986-2025, predicted stage)", "Blues", None, "fraction of years")
        show(axs[1, 0], truth_peak.astype(float), f"HAND-FIM reference, {d.dates[peak_day].date()}", "Greys", None, "flooded")
        show(axs[1, 1], prob_peak, "NESTOR probability (same day)", "Blues", None, "probability")
        err = np.where(truth_peak & (prob_peak >= 0.5), 1, np.where(~truth_peak & (prob_peak >= 0.5), 2, np.where(truth_peak & (prob_peak < 0.5), 3, 0))).astype(float)
        err[~d.OKF] = np.nan
        cm4 = matplotlib.colors.ListedColormap(["#f2f2f2", "#1f618d", "#e67e22", "#c0392b"])
        im = axs[1, 2].imshow(err, cmap=cm4, norm=matplotlib.colors.BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], 4), interpolation="nearest")
        axs[1, 2].set_title("agreement at p >= 0.5 (same day)", fontsize=10); axs[1, 2].set_xticks([]); axs[1, 2].set_yticks([])
        cb = fig.colorbar(im, ax=axs[1, 2], shrink=0.75, ticks=[0, 1, 2, 3]); cb.ax.set_yticklabels(["correct dry", "hit", "false alarm", "miss"])
        fig.tight_layout(); fig.savefig(os.path.join(self.fig, "F02_maps_threshold_return_period_peak.png"), dpi=200); plt.close(fig)

    def fig_reliability(self, rel):
        fig, ax = plt.subplots(figsize=(4.8, 4.6))
        for nm, r in rel.items():
            if r and "reliability" in r:
                ax.plot(r["reliability"]["p_mean"], r["reliability"]["y_mean"], "o-", ms=3, lw=1, label=nm)
        ax.plot([0, 1], [0, 1], "k:", lw=0.8); ax.set_xlabel("predicted probability"); ax.set_ylabel("observed frequency")
        ax.legend(frameon=False, fontsize=7); ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(self.fig, "F03_reliability_zoneB_test.png"), dpi=200); plt.close(fig)

    def fig_timescales_irf(self, ts, irf):
        label_map = {"bank1_tau_days": "Bank 1 (antecedent)", "bank2_tau_days": "Bank 2 (routing)"}
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
        for k, (nm, v) in enumerate(ts.items()):
            axs[0].scatter(np.sort(v), np.full(len(v), k), s=22, label=label_map.get(nm, nm))
        axs[0].set_xscale("log"); axs[0].set_yticks(range(len(ts)), [label_map.get(nm, nm) for nm in ts.keys()]); axs[0].set_xlabel("learned time constant (days)")
        axs[1].plot(np.arange(len(irf)), irf, c="k", lw=1.0); axs[1].set_xlabel("days after a 20 mm rain pulse (mean of test start days)"); axs[1].set_ylabel("extra discharge (m$^3$/s)")
        for a in axs:
            a.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(self.fig, "F04_timescales_impulse_response.png"), dpi=200); plt.close(fig)

    def fig_attribution(self, a):
        # v2: a few days dominate the maximum, which left the v1 heat map almost blank -> 99th-percentile colour limit,
        # plus the cumulative share of |attribution| by look-back to show where the memory lies
        fig, axs = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw=dict(width_ratios=[2.2, 1]))
        v = float(np.percentile(np.abs(a), 99)) + 1e-12
        im = axs[0].imshow(a.T, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v, interpolation="nearest")
        axs[0].set_yticks(range(len(self.c.CLIM_FEATS)), self.c.CLIM_FEATS, fontsize=8); axs[0].set_xlabel("days before the test peak")
        fig.colorbar(im, ax=axs[0], label="gradient x input (clipped at 99th pct.)")
        cum = np.cumsum(np.abs(a).sum(1)); cum = cum / max(cum[-1], 1e-12)
        axs[1].plot(np.arange(len(cum)), cum, c="#2b6cb0"); axs[1].set_xscale("symlog", linthresh=10)
        axs[1].set_xlabel("look-back (days)"); axs[1].set_ylabel("cumulative share of |attribution|"); axs[1].spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(self.fig, "F05_attribution_peak.png"), dpi=200); plt.close(fig)

    def fig_monotone(self, model):
        """Critical discharge as a function of HAND (0-3 m) for 12 unseen Zone B floodplain pixels, other variables fixed."""
        d = self.d; rng = np.random.default_rng(3)
        pool_B = d.pix_B[d.HAND0[d.pix_B] <= 5]
        pix = rng.choice(pool_B, min(12, len(pool_B)), replace=False)
        nz = json.load(open(os.path.join(d.root, "sorties", "1_pretraitement", "normalisation_statique.json")))
        j = nz["noms"].index("hand"); mu, sd = nz["moyenne"][j], nz["ecart_type"][j]
        hm = np.linspace(0, 3, 121); z = torch.as_tensor((np.log1p(hm) - mu) / sd, dtype=torch.float32, device=self.c.DEVICE)
        x = torch.from_numpy(d.static_n(pix)).to(self.c.DEVICE)
        fig, ax = plt.subplots(figsize=(5, 3.8))
        with torch.no_grad():
            for i in range(len(pix)):
                xx = x[i:i + 1].repeat(len(z), 1); xx[:, d.hand_idx] = z
                th, _, _ = model.thresh(xx)
                ax.plot(hm, np.exp(np.clip(th.cpu().numpy() * d.sd_y + d.mu_y, None, 30)), lw=1)
        qmax_te = float(np.nanmax(d.Q[d.days_f["test"]]))
        ax.axhline(qmax_te, c="k", ls=":", lw=0.8, label="largest simulated test discharge (2019-2026)")
        ax.set_yscale("log"); ax.set_ylim(0.1, 20 * qmax_te); ax.set_xlabel("HAND (m)"); ax.set_ylabel("critical discharge at Traverse (m$^3$/s)")
        ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
        fig.savefig(os.path.join(self.fig, "F06_theta_vs_HAND_monotone.png"), dpi=200); plt.close(fig)

    def fig_area(self, areas):
        fig, ax = plt.subplots(figsize=(12, 3.8))
        first = next(iter(areas.values()))
        ax.plot(first.date, first.km2_true, "k.", ms=3, label="HAND-FIM reference")
        for nm, a in areas.items():
            ax.plot(a.date, a.km2_pred, lw=0.9, label=nm)
        ax.set_ylabel("flooded area (km$^2$, 90 m grid)"); ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(self.fig, "F07_flooded_area_test.png"), dpi=200); plt.close(fig)

    # ------------------------------------------------------------------ additional maps and explanations
    def _flood_box(self, masks, margin=30):
        m = np.any(np.stack(masks), 0)
        if not m.any():
            return slice(0, self.d.H), slice(0, self.d.W)
        r, cc = np.where(m)
        return slice(max(r.min() - margin, 0), min(r.max() + margin, self.d.H)), slice(max(cc.min() - margin, 0), min(cc.max() + margin, self.d.W))

    def _grid(self, vals, pix):
        g = np.full(self.d.H * self.d.W, np.nan, "float32"); g[pix] = vals; return g.reshape(self.d.H, self.d.W)

    def _agree(self, truth, prob):
        e = np.where(truth & (prob >= 0.5), 1, np.where(~truth & (prob >= 0.5), 2, np.where(truth & (prob < 0.5), 3, 0))).astype(float)
        e[~self.d.OKF] = np.nan; return e

    def _cm4(self):
        return (matplotlib.colors.ListedColormap(["#f2f2f2", "#1f618d", "#e67e22", "#c0392b"]),
                matplotlib.colors.BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], 4))

    def test_flood_dates(self, n_peaks=3):
        d = self.d; test = d.days_f["test"]; sel = []
        for t in test[np.argsort(-d.Q[test])]:
            if all(abs(int(t) - u) > 15 for u in sel):
                sel.append(int(t))
            if len(sel) == n_peaks:
                break
        sel.append(int(test[np.argmin(np.abs(d.Q[test] - np.quantile(d.Q[test], 0.95)))]))
        return sel

    def fig_flood_dates(self, model, cache, dates):
        """Reference vs predicted daily flood maps (and agreement) for several test dates, zoomed on the floodplain."""
        d = self.d; allpix = np.where(d.OKF.ravel())[0]
        P = [self._grid(self.nestor_grid_prob(model, cache, allpix, np.array([t]))[:, 0], allpix) for t in dates]
        T = [self._grid(d.labels(allpix, np.array([t]))[:, 0].astype("float32"), allpix) > 0.5 for t in dates]
        box = self._flood_box([t for t in T] + [p >= 0.5 for p in P])
        cm4, nm4 = self._cm4()
        fig, axs = plt.subplots(len(dates), 3, figsize=(12.5, 3.9 * len(dates)))
        for i, t in enumerate(dates):
            ttl = f"{d.dates[t].date()}  (Q = {d.Q[t]:.2f} m$^3$/s)"
            axs[i, 0].imshow(T[i][box], cmap="Greys", interpolation="nearest"); axs[i, 0].set_title("HAND-FIM reference  " + ttl, fontsize=9)
            im = axs[i, 1].imshow(P[i][box], cmap="Blues", vmin=0, vmax=1, interpolation="nearest"); axs[i, 1].set_title("NESTOR probability", fontsize=9)
            fig.colorbar(im, ax=axs[i, 1], shrink=0.8)
            im = axs[i, 2].imshow(self._agree(T[i], P[i])[box], cmap=cm4, norm=nm4, interpolation="nearest"); axs[i, 2].set_title("agreement at p >= 0.5", fontsize=9)
            cb = fig.colorbar(im, ax=axs[i, 2], shrink=0.8, ticks=[0, 1, 2, 3]); cb.ax.set_yticklabels(["correct dry", "hit", "false alarm", "miss"], fontsize=7)
            np.save(os.path.join(self.maps, f"probability_{d.dates[t].date()}.npy"), P[i].astype("float16"))
        for a in axs.ravel():
            a.set_xticks([]); a.set_yticks([])
        fig.tight_layout(); fig.savefig(os.path.join(self.fig, "F08_predicted_maps_test_dates.png"), dpi=200); plt.close(fig)

    def fig_forecast_maps(self, model, cache, peak):
        """Flood map of the test peak day forecast 0, 1, 2 and 3 days ahead (issued on peak - h)."""
        d = self.d; allpix = np.where(d.OKF.ravel())[0]
        th, ta = self.theta_tau(model, allpix)
        truth = self._grid(d.labels(allpix, np.array([peak]))[:, 0].astype("float32"), allpix) > 0.5
        P = [self._grid(sigm((cache["stages"][h][peak - h] - th) / ta), allpix) for h in range(len(self.c.HORIZONS))]
        box = self._flood_box([truth] + [p >= 0.5 for p in P])
        fig, axs = plt.subplots(1, 1 + len(P), figsize=(3.6 * (1 + len(P)), 3.9))
        axs[0].imshow(truth[box], cmap="Greys", interpolation="nearest"); axs[0].set_title(f"reference {d.dates[peak].date()}", fontsize=9)
        for h, p in enumerate(P):
            im = axs[h + 1].imshow(p[box], cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
            axs[h + 1].set_title(f"forecast issued J-{h}" if h else "same-day map", fontsize=9)
            np.save(os.path.join(self.maps, f"forecast_peak_J+{h}.npy"), p.astype("float16"))
        fig.colorbar(im, ax=axs[1:].tolist(), shrink=0.8, label="probability")
        for a in axs:
            a.set_xticks([]); a.set_yticks([])
        fig.savefig(os.path.join(self.fig, "F09_forecast_maps_peak.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

    def hazard_maps(self, mp):
        """Flood extent for the T-year discharge (T = 2 ... 100 yr, Gumbel on 1985-2012 annual maxima),
        obtained from the thresholds alone; class = smallest T at which the pixel is flooded (p >= 0.5)."""
        d = self.d; yrs = d.dates.year.values
        u, b = gumbel_fit(pd.Series(d.Q[:d.i_tr]).groupby(yrs[:d.i_tr]).max().values)
        Ts = [2, 5, 10, 25, 50, 100]; cls = np.full((d.H, d.W), np.nan, "float32"); stack = []
        for k, T in enumerate(Ts[::-1]):
            qT = u - b * math.log(-math.log(1 - 1 / T)); sT = (math.log(qT + 1e-3) - d.mu_y) / d.sd_y
            pT = sigm((sT - mp["theta"]) / mp["tau"]); stack.append(pT); cls[pT >= 0.5] = T
        cls[~d.OKF] = np.nan
        return Ts, cls, np.stack(stack[::-1]).astype("float32")

    def fig_hazard_uncertainty(self, mp, Ts, cls):
        d = self.d
        fig, axs = plt.subplots(1, 2, figsize=(13, 5.6))
        cmap = matplotlib.colors.ListedColormap(["#08306b", "#2171b5", "#6baed6", "#9ecae1", "#c6dbef", "#eff3ff"])
        norm = matplotlib.colors.BoundaryNorm([0] + [(a + b) / 2 for a, b in zip(Ts[:-1], Ts[1:])] + [1000], 6)
        bg = np.where(d.OKF, 1.0, np.nan); axs[0].imshow(bg, cmap="Greys", vmin=0, vmax=8, interpolation="nearest")
        cmap = matplotlib.colors.ListedColormap(["#08306b", "#2171b5", "#41b6c4", "#a1dab4", "#fdae61", "#d7191c"])
        im = axs[0].imshow(np.where(np.isfinite(cls), cls, np.nan), cmap=cmap, norm=norm, interpolation="nearest")
        cb = fig.colorbar(im, ax=axs[0], shrink=0.8, ticks=Ts); cb.set_label("smallest return period that floods the pixel (yr)")
        axs[0].set_title("flood extent per return period (nested by construction)", fontsize=10)
        fac = np.exp(mp["tau"] * d.sd_y)
        show = np.where(mp["return_period_yr"] <= 500, fac, np.nan)
        im = axs[1].imshow(show, cmap="magma", interpolation="nearest"); fig.colorbar(im, ax=axs[1], shrink=0.8, label="discharge factor exp(tau * sd_y)")
        axs[1].set_title("uncertainty of the flood-onset discharge (floodable pixels)", fontsize=10)
        for a in axs:
            a.set_xticks([]); a.set_yticks([])
        fig.tight_layout(); fig.savefig(os.path.join(self.fig, "F10_return_period_extents_uncertainty.png"), dpi=200); plt.close(fig)

    def fig_annual(self, ann, years):
        d = self.d; test_days = d.days_f["test"]; yrs = d.dates[test_days].year.values
        amax = pd.Series(d.Q[test_days]).groupby(yrs).max()
        full = [y for y in years if (yrs == y).sum() >= 360] or list(years)
        srt = amax.loc[full].sort_values()
        wet, dry = int(srt.index[-1]), int(srt.index[0]); med = int(srt.index[len(srt) // 2])
        if med in (wet, dry):
            med = next((int(y) for y in srt.index if int(y) not in (wet, dry)), med)
        pick = [(wet, "wettest test year"), (med, "median test year"), (dry, "driest test year")]
        cell_km2 = (30 * self.c.GRID_STRIDE) ** 2 / 1e6
        fig, axs = plt.subplots(1, 4, figsize=(16, 4.4), gridspec_kw=dict(wspace=0.08))
        for a, (y, lab) in zip(axs, pick):
            arr = ann[years.index(y)].astype("float32")
            area = float(np.nansum(arr >= 0.5) * cell_km2)
            im = a.imshow(arr, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
            a.set_title(f"{y} ({lab})\nQmax={amax.loc[y]:.2f} m$^3$/s, area={area:.2f} km$^2$", fontsize=8.5)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            ann_mean = np.nanmean(ann.astype("float32"), axis=0)
        im2 = axs[3].imshow(ann_mean, cmap="Blues", interpolation="nearest")
        axs[3].set_title(f"mean of annual maxima\ntest {years[0]}-{years[-1]}", fontsize=8.5)
        fig.colorbar(im, ax=axs[:3].tolist(), shrink=0.8); fig.colorbar(im2, ax=axs[3], shrink=0.8)
        for a in axs:
            a.set_xticks([]); a.set_yticks([])
        fig.savefig(os.path.join(self.fig, "F11_annual_max_probability.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

    def fig_importance(self, imp, base):
        t = imp.head(20).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6.5, 6))
        col = ["#a04000" if n.startswith("reach_") else "#1f618d" for n in t.variable]
        ax.barh(t.variable, t.drop_AUC_PR_mean, xerr=t.drop_AUC_PR_sd, color=col)
        ax.set_xlabel(f"drop of AUC-PR when permuted (base {base:.3f}), zone B test"); ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=7); fig.tight_layout()
        fig.savefig(os.path.join(self.fig, "F12_permutation_importance_thresholds.png"), dpi=200); plt.close(fig)

    def integrated_gradients(self, model, days, steps=32):
        """Integrated gradients (Sundararajan et al. 2017) of the stage s(t) on test flood peaks w.r.t. the
        whole climate series, baseline = training mean (0 in normalised units)."""
        d, dev = self.d, self.c.DEVICE; model.eval()
        U = torch.from_numpy(d.U).to(dev); bands = [(0, 0), (1, 7), (8, 30), (31, 90), (91, 365), (366, 730), (731, 100000)]
        out = np.zeros((len(self.c.CLIM_FEATS), len(bands))); gaps = []
        for day in days:
            tot = torch.zeros_like(U)
            for a in (np.arange(steps) + 0.5) / steps:
                x = (a * U).requires_grad_(True)
                s = model.stage(model.run_temporal(x), 0)[day]
                g, = torch.autograd.grad(s, x); tot += g
            ig = (U * tot / steps).detach().cpu().numpy()[:day + 1][::-1]
            with torch.no_grad():
                ds = float(model.stage(model.run_temporal(U), 0)[day] - model.stage(model.run_temporal(torch.zeros_like(U)), 0)[day])
            gaps.append(abs(ig.sum() - ds) / max(abs(ds), 1e-9))
            for j, (lo, hi) in enumerate(bands):
                out[:, j] += np.abs(ig[lo:hi + 1]).sum(0)
        share = out / out.sum()
        labels = ["same day", "1-7 d", "8-30 d", "31-90 d", "91-365 d", "1-2 yr", "> 2 yr"]
        return pd.DataFrame(share, index=self.c.CLIM_FEATS, columns=labels), float(np.mean(gaps))

    def fig_ig(self, share, gap):
        fig, ax = plt.subplots(figsize=(8.5, 4.4))
        im = ax.imshow(share.values * 100, cmap="Reds", aspect="auto")
        ax.set_xticks(range(share.shape[1]), share.columns, fontsize=8); ax.set_yticks(range(share.shape[0]), share.index, fontsize=8)
        for i in range(share.shape[0]):
            for j in range(share.shape[1]):
                v = share.values[i, j] * 100
                if v >= 1:
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7)
        ax.set_xlabel(f"look-back before the test flood peaks (integrated gradients; completeness gap {gap:.1%})")
        fig.colorbar(im, ax=ax, label="% of total |attribution|"); fig.tight_layout()
        fig.savefig(os.path.join(self.fig, "F13_integrated_gradients_lag_bands.png"), dpi=200); plt.close(fig)

    def fig_horizon_skill(self, tab):
        fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.0))
        for nm, g in tab.groupby("model", sort=False):
            hs = [int(h.split("+")[1]) for h in g.horizon]
            axs[0].plot(hs, g.NSE, "o-", ms=3, label=nm); axs[1].plot(hs, g.event_CSI, "o-", ms=3, label=nm)
        axs[0].set_ylabel("NSE (test)"); axs[1].set_ylabel("flood-event CSI (Q95, test)")
        for a in axs:
            a.set_xlabel("lead time (days)"); a.spines[["top", "right"]].set_visible(False)
        axs[1].legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0.0, 0.08))
        fig.tight_layout(); fig.savefig(os.path.join(self.fig, "F14_discharge_skill_vs_lead_time.png"), dpi=200); plt.close(fig)

    # ------------------------------------------------------------------ full test-only inference pipeline
    def run(self, trained, run_dirs):
        """trained: {seed: trained NESTOR (final EMA weights)}; run_dirs: {seed: run folder}.
        Everything below is evaluated strictly on the held-out test period (2019-2026) and, for the spatial
        generalisation, on the unseen zone B."""
        c, data = self.c, self.d
        t_start = time.time()
        jdump(dict(threshold_mismatches=data.threshold_mismatch, statement="HAND-FIM label(p,t) == [q(t) >= q*_p] for sampled pixels",
                   n_pix_A_train=int(len(data.pix_A_tr)), n_pix_A_val=int(len(data.pix_A_va))),
              os.path.join(self.tab, "label_structure_check.json"))
        self.fig_split_map()
        self.fig_training_curves(run_dirs)

        # ---------------------------------------------------------------- 1. test-only evaluation of every seed
        released = self.released_rows()
        susc_rows = self.susceptibility_rows(); te_s = susc_rows.zoneB.values; ysb_all = susc_rows.inondable.values[te_s]
        records, caches = [], {}
        for s, model in trained.items():
            cache = self.nestor_cache(model); caches[s] = cache
            done = json.load(open(os.path.join(run_dirs[s], "done.json")))
            vb = done.get("val_at_best", {}) or {}
            rec = dict(seed=s, n_params=n_params(model), best_step=done.get("best_step", np.nan),
                       val_q=vb.get("val_q", np.nan), val_flood=vb.get("val_flood", np.nan), val_AP=vb.get("val_AP", np.nan),
                       val_criterion=float(vb["val_q"] / done["val_q0"] + vb["val_flood"] / done["val_f0"])
                       if vb.get("val_q") is not None and vb.get("val_flood") is not None and "val_q0" in done else np.nan)
            q = self.eval_discharge(cache["Qhat"])
            for h in c.HORIZONS:
                for k, kk in (("NSE", "Q_NSE"), ("KGE", "Q_KGE"), ("NSE_log", "Q_NSElog"), ("event_CSI", "Q_eventCSI")):
                    rec[f"{kk}_J+{h}"] = q[f"J+{h}"][k]
            g = self.eval_grid(lambda p, dd: self.nestor_grid_prob(model, cache, p, dd), self.test_days)
            for zn, r in g.items():
                for k in ("AUC_ROC", "AUC_PR", "F1_best", "F1_at_0_5", "CSI_at_0_5", "Brier", "ECE"):
                    rec[f"{zn}_{k}"] = r.get(k, np.nan)
            rel = self.eval_released(released, self.nestor_pair_prob(model, cache, released.pix.values, released.day.values))
            for zn, r in rel.items():
                rec[f"released_{zn}_AUC_PR"] = r["AUC_PR"]; rec[f"released_{zn}_F1_best"] = r["F1_best"]
            for per in ("label", "test"):
                sc = self.nestor_susceptibility(model, cache, susc_rows.pix.values[te_s], period=per)
                rec[f"susc_zoneB_AUC_ROC_{per}"] = float(M.roc_auc_score(ysb_all, sc)); rec[f"susc_zoneB_AUC_PR_{per}"] = float(M.average_precision_score(ysb_all, sc))
            a = self.area_series(lambda p, dd: self.nestor_grid_prob(model, cache, p, dd), self.test_days[::2])
            for k, v in self.area_metrics(a).items():
                rec[f"area_test_{k}"] = v
            for h in c.HORIZONS[1:]:
                gh = self.eval_grid(lambda p, dd: self.nestor_grid_prob(model, cache, p, dd, h=h), self.test_days, h=h, sets=["zoneB_uniform"])
                rec[f"forecast_J+{h}_zoneB_AUC_PR"] = gh["zoneB_uniform"]["AUC_PR"]; rec[f"forecast_J+{h}_zoneB_CSI_at_0_5"] = gh["zoneB_uniform"]["CSI_at_0_5"]
            records.append(rec)
            print(f"[EVAL NESTOR s{s}] params={rec['n_params']} | val crit={rec['val_criterion']:.4f} | Q_NSE={rec['Q_NSE_J+0']:.4f} | "
                  f"ZoneA AP={rec['zoneA_uniform_AUC_PR']:.4f} CSI={rec['zoneA_uniform_CSI_at_0_5']:.4f} | "
                  f"ZoneB AP={rec['zoneB_uniform_AUC_PR']:.4f} CSI={rec['zoneB_uniform_CSI_at_0_5']:.4f} | "
                  f"AreaNSE={rec.get('area_test_NSE', float('nan')):.4f}", flush=True)
        runs = pd.DataFrame(records); runs.to_csv(os.path.join(self.tab, "all_runs_metrics.csv"), index=False)
        keys = [k for k in runs.columns if k != "seed"]
        summ = runs[keys].agg(["mean", "std"]).T; summ.columns = ["mean", "sd"]
        summ.reset_index().rename(columns={"index": "metric"}).to_csv(os.path.join(self.tab, "seed_summary_mean_sd.csv"), index=False)

        # ---------------------------------------------------------------- 2. 3-seed ensemble and reference seed, test set
        seeds = list(trained.keys())
        nestor_models = [trained[s] for s in seeds]
        nestor_caches = [caches[s] for s in seeds]
        vcrit = runs.set_index("seed").val_q                       # reference seed: lowest 2013-2018 discharge validation loss
        s_ref = int(vcrit.idxmin()); ref = trained[s_ref]; rc = caches[s_ref]
        REF = f"NESTOR (validation-selected seed {s_ref})"
        print("reference seed (lowest 2013-2018 discharge validation loss):", s_ref, flush=True)
        ens_Q = self.ensemble_Q(nestor_caches)
        ens_grid = lambda p, dd, h=0: self.ensemble_grid_prob(nestor_models, nestor_caches, p, dd, h=h)
        ENS = "NESTOR (3-seed probability average)"

        comp = {}
        allQ = {"NESTOR (3-seed ensemble)": ens_Q, REF: rc["Qhat"]}
        comp["discharge_test"] = {nm: self.eval_discharge(Q) for nm, Q in allQ.items()}
        rows = []
        for nm, r in comp["discharge_test"].items():
            for h, m in r.items():
                rows.append(dict(model=nm, horizon=h, **{k: m[k] for k in ("NSE", "KGE", "NSE_log", "PBIAS", "event_POD", "event_FAR", "event_CSI")}))
        tab_q = pd.DataFrame(rows); tab_q.to_csv(os.path.join(self.tab, "comparison_discharge_test.csv"), index=False)

        flood = {}
        flood[ENS] = self.eval_grid(lambda p, dd: self.ensemble_grid_prob(nestor_models, nestor_caches, p, dd), self.test_days)
        flood[REF] = self.eval_grid(lambda p, dd: self.nestor_grid_prob(ref, rc, p, dd), self.test_days)
        ens_f = flood[ENS]; ens_q = comp["discharge_test"]["NESTOR (3-seed ensemble)"]
        print(f"[ENSEMBLE mean_prob] Q_NSE={ens_q['J+0']['NSE']:.4f} | ZoneA AP={ens_f['zoneA_uniform']['AUC_PR']:.4f} CSI={ens_f['zoneA_uniform']['CSI_at_0_5']:.4f} | "
              f"ZoneB AP={ens_f['zoneB_uniform']['AUC_PR']:.4f} CSI={ens_f['zoneB_uniform']['CSI_at_0_5']:.4f}", flush=True)
        jdump(flood, os.path.join(self.tab, "comparison_flood_natural_test.json"))
        rows = []
        for nm, r in flood.items():
            for zn, m in r.items():
                if isinstance(m, dict):
                    rows.append(dict(model=nm, eval_set=zn, **{k: m.get(k, np.nan) for k in ("AUC_ROC", "AUC_PR", "F1_best", "F1_at_0_5", "CSI_at_0_5", "precision_at_0_5", "recall_at_0_5", "Brier", "ECE", "n", "n_pos")}))
        tab_f = pd.DataFrame(rows); tab_f.to_csv(os.path.join(self.tab, "comparison_flood_natural_test.csv"), index=False)

        rel = {ENS: self.eval_released(released, self.ensemble_pair_prob(nestor_models, nestor_caches, released.pix.values, released.day.values)),
               REF: self.eval_released(released, self.nestor_pair_prob(ref, rc, released.pix.values, released.day.values))}
        jdump(rel, os.path.join(self.tab, "comparison_released_test_rows.json"))
        tab_r = pd.DataFrame([dict(model=nm, subset=zn, **{k: m[k] for k in ("AUC_ROC", "AUC_PR", "F1_best", "MCC_at_0_5", "Brier", "n", "n_pos")}) for nm, r in rel.items() for zn, m in r.items()])
        tab_r["small_sample_warning"] = tab_r.n_pos < 50; tab_r.to_csv(os.path.join(self.tab, "comparison_released_test_rows.csv"), index=False)

        sc = {}
        for per in ("label", "test"):
            sc[f"NESTOR 3-seed ensemble, no extra training ({'1986-2025' if per == 'label' else 'test years'})"] = np.mean(
                [self.nestor_susceptibility(m, cc, susc_rows.pix.values[te_s], period=per) for m, cc in zip(nestor_models, nestor_caches)], 0)
        ysb = ysb_all
        tab_s = pd.DataFrame([dict(model=nm, AUC_ROC=float(M.roc_auc_score(ysb, v)), AUC_PR=float(M.average_precision_score(ysb, v)), n=int(len(ysb)), n_pos=int(ysb.sum()))
                              for nm, v in sc.items()])
        tab_s.to_csv(os.path.join(self.tab, "comparison_susceptibility_zoneB.csv"), index=False)

        areas = {ENS: self.area_series(lambda p, dd: ens_grid(p, dd), self.test_days[::2]),
                 REF: self.area_series(lambda p, dd: self.nestor_grid_prob(ref, rc, p, dd), self.test_days[::2])}
        pd.concat([a.assign(model=k) for k, a in areas.items()]).to_csv(os.path.join(self.tab, "flooded_area_test_series.csv"), index=False)
        tab_a = pd.DataFrame([dict(model=k, **self.area_metrics(a)) for k, a in areas.items()]); tab_a.to_csv(os.path.join(self.tab, "comparison_flooded_area_test.csv"), index=False)

        # ---------------------------------------------------------------- 3. exhaustive evaluation (all pixels, all test days) + error decomposition
        tq = data.days_q["test"]; th_all, ta_all = self.theta_tau(ref, self.allpix)
        stages = {REF: rc["stages"][0][tq], "GR4J discharge (perfect discharge, threshold error only)": (np.log(data.Q[tq] + 1e-3) - data.mu_y) / data.sd_y}
        ens_s = np.mean([cc["stages"][0][tq] for cc in nestor_caches], 0)
        ex_tab, (m_, pr_, h_) = self.exhaustive_eval(th_all, stages)
        th_ens = np.mean([self.theta_tau(m, self.allpix)[0] for m in nestor_models], 0)
        ex_ens, _ = self.exhaustive_eval(th_ens, {"NESTOR 3-seed ensemble (p >= 0.5: mean stage >= mean onset)": ens_s})
        ex_tab = pd.concat([ex_tab, ex_ens], ignore_index=True); ex_tab.to_csv(os.path.join(self.tab, "exhaustive_test_contingency.csv"), index=False)
        self.fig_duration_csi(m_, pr_, h_)
        ratio = self.onset_ratio(); Qhat_c = np.exp(np.clip(th_all * data.sd_y + data.mu_y, None, 30)) - 1e-3
        self.fig_onset_error(Qhat_c, ratio)
        self.fig_ensemble_spread(nestor_models)

        # ---------------------------------------------------------------- 4. complexity (parameters, size, GFLOPs, pure latency)
        prof = ComplexityProfiler(c, data).run(ref)
        prof.to_csv(os.path.join(self.tab, "complexity_profile.csv"), index=False)
        jdump(dict(n_params=dict(NESTOR=n_params(ref))), os.path.join(self.tab, "efficiency.json"))

        # ---------------------------------------------------------------- 5. maps, interpretability, figures (test period / zone B)
        mp = self.full_maps(ref, rc)
        for k, v in mp.items():
            self.save_map(k, v)
        test = data.days_f["test"]; peak = int(test[np.argmax(data.Q[test])])
        allpix = self.allpix
        prob = np.full(data.H * data.W, np.nan, "float32"); prob[allpix] = ens_grid(allpix, np.array([peak]))[:, 0]
        truth = np.zeros(data.H * data.W, bool); truth[allpix] = data.labels(allpix, np.array([peak]))[:, 0]
        self.save_map("probability_peak_test_day", prob.reshape(data.H, data.W))
        self.fig_maps(mp, peak, prob.reshape(data.H, data.W), truth.reshape(data.H, data.W))
        yrs = data.dates.year.values; u_g, b_g = gumbel_fit(pd.Series(data.Q[:data.i_tr]).groupby(yrs[:data.i_tr]).max().values)
        Ts_stage = {T: (math.log(u_g - b_g * math.log(-math.log(1 - 1 / T)) + 1e-3) - data.mu_y) / data.sd_y for T in (10, 100)}
        depth_stats = self.fig_depth(th_all, peak, float(rc["stages"][0][peak]), Ts_stage)
        jdump(depth_stats, os.path.join(self.tab, "implied_depth_vs_reference.json"))

        yrs_te = data.dates[test].year.values; ann = []; ann_years = []
        for y in np.unique(yrs_te):
            dd = test[yrs_te == y]
            if len(dd):
                smax = rc["stages"][0][dd].max(); a = np.full(data.H * data.W, np.nan, "float32")
                a[allpix] = sigm((smax - mp["theta"].ravel()[allpix]) / mp["tau"].ravel()[allpix])
                ann.append(a.reshape(data.H, data.W)[::c.GRID_STRIDE, ::c.GRID_STRIDE]); ann_years.append(int(y))
        ann = np.stack(ann).astype("float16"); np.save(os.path.join(self.maps, "annual_max_probability_90m_test_2019_2026.npy"), ann)
        self.fig_annual(ann, ann_years)
        self.fig_flood_dates(ref, rc, self.test_flood_dates())
        self.fig_forecast_maps(ref, rc, peak)
        Ts, hz_cls, hz_stack = self.hazard_maps(mp)
        self.save_map("hazard_smallest_return_period_flooding", hz_cls)
        np.save(os.path.join(self.maps, "probability_at_T_2_5_10_25_50_100yr.npy"), hz_stack.astype("float16"))
        self.fig_hazard_uncertainty(mp, Ts, hz_cls)
        self.fig_horizon_skill(tab_q)
        share, gap = self.integrated_gradients(ref, self.test_flood_dates()[:3])
        share.to_csv(os.path.join(self.tab, "integrated_gradients_lag_bands.csv")); self.fig_ig(share, gap)
        self.fig_hydrograph({"NESTOR (3-seed ens.)": ens_Q})
        self.fig_reliability({k: v.get("zoneB_uniform") for k, v in flood.items() if isinstance(v.get("zoneB_uniform"), dict)})
        ts = ref.temporal.timescales(); jdump(ts, os.path.join(self.tab, "learned_timescales.json"))
        irf_days = [int(dd) for dd in data.days_f["test"][::146] if int(dd) + 365 <= data.N][:15]
        irf = np.mean([self.impulse_response(ref, dd) for dd in irf_days], 0); np.save(os.path.join(self.tab, "impulse_response_mean.npy"), irf)
        self.fig_timescales_irf(ts, irf)
        att = self.attribution(ref, peak); np.save(os.path.join(self.tab, "attribution_peak.npy"), att); self.fig_attribution(att)
        self.fig_monotone(ref)
        base, imp = self.permutation_importance(ref, rc, self.eval_sets["zoneB_HAND5m"][:8000], self.test_days)
        imp.to_csv(os.path.join(self.tab, "permutation_importance_threshold_encoder_zoneB.csv"), index=False); self.fig_importance(imp, base)
        self.fig_area(areas)

        pd.DataFrame(dict(date=data.dates[tq], Q_GR4J=data.Q[tq],
                          **{f"Q_NESTOR_ENS_J+{h}": ens_Q[tq, k] for k, h in enumerate(c.HORIZONS)},
                          **{f"Q_NESTOR_REF_J+{h}": rc["Qhat"][tq, k] for k, h in enumerate(c.HORIZONS)})).to_csv(
            os.path.join(self.tab, "discharge_predictions_test_2019_2026.csv"), index=False)

        # ---------------------------------------------------------------- 6. LaTeX (booktabs) versions of the main tables
        L = os.path.join(self.tab, "latex")
        to_latex_booktabs(tab_q[tab_q.horizon == "J+0"].drop(columns="horizon"), os.path.join(L, "discharge_test.tex"),
                          "Discharge at Traverse, test period 2019--2026, same-day (J+0).", "tab:discharge", bold_max=("NSE", "KGE", "NSE_log", "event_CSI"))
        to_latex_booktabs(tab_f, os.path.join(L, "flood_natural_test.tex"), "Daily flood maps, natural prevalence, test period.", "tab:flood")
        to_latex_booktabs(tab_r, os.path.join(L, "released_rows_test.tex"), "Released test rows of the dataset.", "tab:released")
        to_latex_booktabs(tab_s, os.path.join(L, "susceptibility_zoneB.tex"), "Susceptibility, zone B.", "tab:susc", bold_max=("AUC_ROC", "AUC_PR"))
        to_latex_booktabs(tab_a, os.path.join(L, "flooded_area_test.tex"), "Flooded-area series, test period.", "tab:area")
        to_latex_booktabs(ex_tab, os.path.join(L, "exhaustive_test.tex"), "Exhaustive pixel-day evaluation and error decomposition.", "tab:exhaustive")
        to_latex_booktabs(prof, os.path.join(L, "complexity.tex"), "Parameters, size, GFLOPs and pure inference latency.", "tab:complexity")
        jdump(dict(total_minutes=round((time.time() - t_start) / 60, 1), reference_seed=s_ref, n_params_NESTOR=n_params(ref),
                   n_reach_feats=len(data.reach_names), evaluation_scope="test_only_2019_2026_and_zoneB",
                   config={k: getattr(c, k) for k in dir(c) if k.isupper()}),
              os.path.join(self.tab, "run_info.json"))
        print("inference finished in", round((time.time() - t_start) / 60, 1), "min ->", c.OUT_DIR, flush=True)



# =============================================================================================
# COMPLEXITY PROFILING: parameters, size, GFLOPs, pure inference latency (NESTOR)
# =============================================================================================
class ComplexityProfiler:
    """GFLOPs: matrix products counted by torch.utils.flop_counter.FlopCounterMode (2 FLOPs per multiply-add);
    FFT convolutions are added analytically (FlopCounterMode does not count them);
    element-wise operations are not counted, except the daily-map step of NESTOR, which is element-wise only
    (4 FLOPs per pixel: subtract, divide, exp, reciprocal). Latency: median wall time of PROFILE_REPEATS runs
    after PROFILE_WARMUP runs, torch.inference_mode, PROFILE_THREADS threads, inputs already in memory
    (pure inference: no file I/O, no pre-processing)."""

    def __init__(self, c, data):
        self.c, self.d = c, data; self.dev = c.DEVICE; self.rows = []

    def flops(self, fn):
        from torch.utils.flop_counter import FlopCounterMode
        with torch.inference_mode():
            fc = FlopCounterMode(display=False)
            with fc:
                fn()
        return float(fc.get_total_flops())

    def latency_ms(self, fn, repeats=None):
        repeats = repeats or self.c.PROFILE_REPEATS; sync = (lambda: torch.cuda.synchronize()) if self.dev == "cuda" else (lambda: None)
        with torch.inference_mode():
            for _ in range(self.c.PROFILE_WARMUP):
                fn()
            sync(); ts = []
            for _ in range(repeats):
                t = time.perf_counter(); fn(); sync(); ts.append(time.perf_counter() - t)
        return 1000.0 * float(np.median(ts))

    def add(self, model_name, task, unit, module, flops, ms, note=""):
        self.rows.append(dict(model=model_name, task=task, unit=unit, n_params=n_params(module) if module is not None else 0,
                              size_MB=model_megabytes(module) if module is not None else 0.0, GFLOPs=flops / 1e9, latency_ms=ms, note=note))

    def run(self, nestor):
        c, d, dev = self.c, self.d, self.dev
        old_threads = torch.get_num_threads(); torch.set_num_threads(c.PROFILE_THREADS)
        nestor = nestor.eval(); U = torch.from_numpy(d.U).to(dev); N = d.N
        allpix = np.where(d.OKF.ravel())[0]; npx = len(allpix)
        X = torch.from_numpy(d.static_n(allpix)).to(dev)
        test = d.days_f["test"]; nte = len(test)
        # --- NESTOR: full-series temporal pass (all days, 4 lead times)
        enc = nestor.temporal
        fl_T = self.flops(lambda: nestor.run_temporal(U)) + enc.analytic_fft_flops(N)
        ms_T = self.latency_ms(lambda: nestor.run_temporal(U))
        self.add("NESTOR", "discharge J+0..J+3, whole 1985-2026 series", f"{N} days in one pass", enc, fl_T, ms_T, "exact FFT convolution")
        st = enc.init_state(dev); u0 = U[0]
        fl_s = self.flops(lambda: enc.step(u0, enc.init_state(dev))) + 3.0 * (enc.bank1_C * enc.bank1.phi.numel() + enc.bank2_C * enc.bank2.phi.numel())
        def one_step():
            enc.step(u0, st)
        self.add("NESTOR", "discharge J+0..J+3, one new day (streaming update)", "per forecast day", enc, fl_s, self.latency_ms(one_step, repeats=200),
                 "same reservoirs advanced by one day")
        # --- NESTOR: onset thresholds for every floodplain pixel (computed once per trained model)
        fast = nestor.thresh.reach_only(d.reach_cols)
        def thr():
            for k in range(0, npx, 131072):
                (nestor.thresh.forward_reach_cached if fast else nestor.thresh)(X[k:k + 131072])
        self.add("NESTOR", "onset discharge theta, tau for all pixels", f"{npx:,} pixels (once)", nestor.thresh, self.flops(thr) + (2.0 * 8 * 3 * npx if fast else 0.0),
                 self.latency_ms(thr, repeats=3), "hypernetwork once per reach, HAND ramp per pixel" if fast else "per pixel")
        with torch.inference_mode():
            TH = torch.cat([nestor.thresh(X[k:k + 131072])[0] for k in range(0, npx, 131072)]); TA = torch.cat([nestor.thresh(X[k:k + 131072])[1] for k in range(0, npx, 131072)])
            S0 = nestor.stage(nestor.run_temporal(U), 0)
        s_last = S0[test[-1]]
        self.add("NESTOR", "one daily 30 m flood-probability map", f"{npx:,} pixels", None, 4.0 * npx,
                 self.latency_ms(lambda: torch.sigmoid((s_last - TH) / TA)), "element-wise, thresholds cached")
        blk = test[:64]
        ms_blk = self.latency_ms(lambda: torch.sigmoid((S0[blk][None, :] - TH[:, None]) / TA[:, None]), repeats=3)
        self.add("NESTOR", "all daily maps of the test period", f"{nte} maps x {npx:,} pixels", None, 4.0 * npx * nte, ms_blk * nte / len(blk),
                 "64-day block timed, scaled to the test period")
        smax = S0[:N].reshape(-1)[:40]
        self.add("NESTOR", "susceptibility map (expected annual flood frequency)", f"{npx:,} pixels x 40 years", None, 4.0 * npx * 40,
                 self.latency_ms(lambda: torch.sigmoid((smax[None, :] - TH[:, None]) / TA[:, None]).mean(1), repeats=3), "element-wise, thresholds cached")
        torch.set_num_threads(old_threads)
        return pd.DataFrame(self.rows)
