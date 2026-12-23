"""
Utilities shared by every module: seeding, metrics (discharge and streaming flood metrics), Gumbel fit,
parameter / size counters and LaTeX (booktabs) export.  Code copied unchanged from the NESTOR v3.1 script.
"""
import json
import math
import os

import numpy as np
import pandas as pd
import torch


def seed_all(s):
    np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)



def fft_flops(n):
    """Real FFT of length n: 2.5 n log2 n FLOPs (usual split-radix estimate)."""
    return 2.5 * n * math.log2(n)


def sigm(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def jdump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=lambda o: float(o) if np.isscalar(o) else str(o))


def nse(o, s):
    o, s = np.asarray(o, float), np.asarray(s, float)
    return float(1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2))


def kge(o, s):
    o, s = np.asarray(o, float), np.asarray(s, float)
    r = np.corrcoef(o, s)[0, 1]; a = s.std() / o.std(); b = s.mean() / o.mean()
    return float(1 - math.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2))


def regression_metrics(o, s, q_event=None):
    o, s = np.asarray(o, float), np.asarray(s, float)
    m = dict(NSE=nse(o, s), KGE=kge(o, s), NSE_log=nse(np.log(o + 1e-3), np.log(np.clip(s, 0, None) + 1e-3)),
             R2=float(np.corrcoef(o, s)[0, 1] ** 2), RMSE=float(np.sqrt(np.mean((s - o) ** 2))),
             MAE=float(np.mean(np.abs(s - o))), PBIAS=float(100 * np.sum(s - o) / np.sum(o)))
    if q_event is not None:
        eo, es = o >= q_event, s >= q_event
        a, b, c = int((eo & es).sum()), int((~eo & es).sum()), int((eo & ~es).sum())
        m.update(event_POD=a / max(a + c, 1), event_FAR=b / max(a + b, 1), event_CSI=a / max(a + b + c, 1), n_events=int(eo.sum()))
    return m


class StreamMetrics:
    """Streaming binary-classification metrics for hundreds of millions of pixel-date pairs:
    ROC-AUC, average precision, best-F1 (as in the original pipeline), F1/CSI/MCC at 0.5,
    Brier, log-loss and expected calibration error (15 bins)."""

    def __init__(self, nb=8000, lim=20.0):
        self.edges = np.linspace(-lim, lim, nb + 1); self.lim = lim
        self.pos = np.zeros(nb + 2); self.neg = np.zeros(nb + 2)
        self.cal_p = np.zeros(15); self.cal_y = np.zeros(15); self.cal_n = np.zeros(15)
        self.brier = 0.0; self.ll = 0.0; self.n = 0; self.tp = self.fp = self.fn = self.tn = 0

    def update(self, p, y):
        p = np.asarray(p, np.float64).ravel(); y = np.asarray(y, bool).ravel()
        pc = np.clip(p, 1e-9, 1 - 1e-9); lg = np.log(pc / (1 - pc))
        b = np.searchsorted(self.edges, np.clip(lg, -self.lim, self.lim), side="right")
        self.pos += np.bincount(b[y], minlength=len(self.pos))[:len(self.pos)]
        self.neg += np.bincount(b[~y], minlength=len(self.neg))[:len(self.neg)]
        cb = np.minimum((p * 15).astype(int), 14)
        self.cal_p += np.bincount(cb, p, 15); self.cal_y += np.bincount(cb, y.astype(float), 15); self.cal_n += np.bincount(cb, minlength=15)
        self.brier += float(np.sum((p - y) ** 2)); self.ll += float(-np.sum(np.where(y, np.log(pc), np.log(1 - pc))))
        self.n += len(p); yh = p >= 0.5
        self.tp += int((yh & y).sum()); self.fp += int((yh & ~y).sum()); self.fn += int((~yh & y).sum()); self.tn += int((~yh & ~y).sum())

    def result(self):
        P, N = self.pos.sum(), self.neg.sum()
        if P == 0 or N == 0:
            return dict(n=int(self.n), n_pos=int(P))
        tp = np.cumsum(self.pos[::-1]); fp = np.cumsum(self.neg[::-1])       # thresholds from high to low
        tpr = np.r_[0, tp / P]; fpr = np.r_[0, fp / N]
        auc = float((np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(tpr, fpr))
        prec = tp / np.maximum(tp + fp, 1); rec = tp / P
        ap = float(np.sum(np.diff(np.r_[0, rec]) * prec))
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
        tp_, fp_, fn_, tn_ = self.tp, self.fp, self.fn, self.tn
        mcc_d = math.sqrt(max((tp_ + fp_) * (tp_ + fn_) * (tn_ + fp_) * (tn_ + fn_), 1))
        ok = self.cal_n > 0
        ece = float(np.sum(np.abs(self.cal_p[ok] - self.cal_y[ok])) / self.n)
        return dict(AUC_ROC=auc, AUC_PR=ap, F1_best=float(f1.max()), F1_at_0_5=2 * tp_ / max(2 * tp_ + fp_ + fn_, 1),
                    CSI_at_0_5=tp_ / max(tp_ + fp_ + fn_, 1), precision_at_0_5=tp_ / max(tp_ + fp_, 1),
                    recall_at_0_5=tp_ / max(tp_ + fn_, 1), MCC_at_0_5=(tp_ * tn_ - fp_ * fn_) / mcc_d,
                    Brier=self.brier / self.n, log_loss=self.ll / self.n, ECE=ece, n=int(self.n), n_pos=int(P),
                    reliability=dict(p_mean=(self.cal_p[ok] / self.cal_n[ok]).tolist(), y_mean=(self.cal_y[ok] / self.cal_n[ok]).tolist(),
                                     count=self.cal_n[ok].astype(int).tolist()))


def gumbel_fit(x):
    x = np.asarray(x, float); b = x.std(ddof=1) * math.sqrt(6) / math.pi; u = x.mean() - 0.5772 * b
    return u, b


def gumbel_T(q, u, b):
    F_ = np.exp(-np.exp(-(q - u) / b))
    return 1.0 / np.clip(1 - F_, 1e-9, None)


def n_params(m):
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))



def model_megabytes(m):
    return float(sum(t.numel() * t.element_size() for t in list(m.parameters()) + list(m.buffers())) / 2 ** 20)



def _tex_escape(x):
    s = str(x)
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"), ("$", "\\$"), ("~", "\\textasciitilde{}"),
                 ("^", "\\textasciicircum{}"), ("<=", "$\\leq$"), (">=", "$\\geq$")):
        s = s.replace(a, b)
    return s


def to_latex_booktabs(df, path, caption, label, digits=3, bold_max=(), bold_min=()):
    """Writes a stand-alone booktabs table (thick top and bottom rules, thin rule under the header, no vertical rules).
    Columns in bold_max / bold_min get their best value in bold."""
    df = df.copy(); cols = list(df.columns)
    best = {}
    for col in bold_max:
        if col in df and pd.api.types.is_numeric_dtype(df[col]):
            best[col] = df[col].max()
    for col in bold_min:
        if col in df and pd.api.types.is_numeric_dtype(df[col]):
            best[col] = df[col].min()
    def fmt(col, v):
        if isinstance(v, (float, np.floating)):
            if not np.isfinite(v):
                return "n/a"
            t = f"{v:.{digits}f}" if abs(v) < 1e4 else f"{v:.3g}"
            return f"\\textbf{{{t}}}" if col in best and np.isclose(v, best[col]) else t
        if isinstance(v, (int, np.integer)):
            return f"{v:,}".replace(",", "\\,")
        return _tex_escape(v)
    align = "".join("r" if pd.api.types.is_numeric_dtype(df[c]) else "l" for c in cols)
    lines = ["\\begin{table}[htbp]", "\\centering", "\\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\resizebox{\\linewidth}{!}{%", f"\\begin{{tabular}}{{{align}}}", "\\toprule",
             " & ".join(_tex_escape(c) for c in cols) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(fmt(c, r[c]) for c in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w", encoding="utf-8").write("\n".join(lines))
