"""
Trainer of NESTOR: covariate-stratified two-tower training (B pixels x T dates per step, labels generated on the
fly from the HAND-FIM arrays; strata chosen from inputs only), discharge + flood losses, AdamW with a separate
learning rate for the reach hypernetwork, cosine schedule with warm-up, weight EMA, checkpoints every
Config.CKPT_EVERY steps with automatic resume (an epoch can exceed one Kaggle session), and training vs validation
curves. The fixed budget is Config.STEPS; the final EMA weights are saved as best.pt.
Logic copied unchanged from NestorTrainer of the NESTOR v3.1 script (final configuration only).
"""
import copy
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from Loss import NestorLoss
from Model import NESTOR
from Utils import StreamMetrics, jdump, n_params, seed_all


class Trainer:
    def __init__(self, c, data, seed, name="NESTOR"):
        self.c, self.d, self.name, self.seed = c, data, name, seed
        self.dir = os.path.join(c.OUT_DIR, "runs", f"{name}_s{seed}"); os.makedirs(self.dir, exist_ok=True)
        self.step, self.best, self.bad, self.history = 0, float("inf"), 0, []
        self.best_step = 0
        seed_all(seed)
        self.model = NESTOR(data, c).to(c.DEVICE)
        self.ema_model = copy.deepcopy(self.model).to(c.DEVICE)
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        self.ema_model.eval()
        # differential LR and stronger L2 weight decay on the reach hypernetwork
        th_params = list(self.model.thresh.parameters())
        th_ids = {id(p) for p in th_params}
        other_params = [p for p in self.model.parameters() if id(p) not in th_ids]
        self.opt = torch.optim.AdamW([
            {"params": other_params, "lr": c.LR, "weight_decay": c.WEIGHT_DECAY},
            {"params": th_params, "lr": c.THETA_LR, "weight_decay": c.THETA_WEIGHT_DECAY},
        ])
        warm, tot = c.WARMUP, c.STEPS
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda s: min(1.0, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(s, tot) / tot))))
        dev = c.DEVICE
        self.U = torch.from_numpy(data.U).to(dev)
        self.loss_fn = NestorLoss(c, data)
        # Validation (zone B and the test period 2019-2026 are never touched):
        #  * discharge: 2013-2018 (temporal);  * floods: zone-A pixels on 2013-2018 days (temporal only).
        rng = np.random.default_rng(1234)
        self.val_pix = self._sample_pix(rng, c.VAL_PIX, pools=data.val_pools)
        self.val_days = data.days_f["val"][::c.VAL_DATE_STRIDE]
        self.val_lab = torch.from_numpy(data.labels(self.val_pix, self.val_days).astype("float32")).to(dev)
        self.val_x = torch.from_numpy(data.static_n(self.val_pix)).to(dev)
        # scale-free reference of each validation loss: loss of a trivial predictor (training-mean discharge; constant prevalence)
        with torch.no_grad():
            self.q0 = float(self.loss_fn.discharge(torch.zeros(data.N, len(c.HORIZONS), device=dev), data.days_q["val"]))
        pv = float(self.val_lab.mean().clamp(1e-7, 1 - 1e-7)); self.f0 = -(pv * math.log(pv) + (1 - pv) * math.log(1 - pv))

    # ------------------------------------------------------------------ checkpoints
    def _state(self):
        return dict(model=self.model.state_dict(), ema_model=self.ema_model.state_dict(), opt=self.opt.state_dict(),
                    sched=self.sched.state_dict(), step=self.step, best=self.best, bad=self.bad, history=self.history,
                    torch_rng=torch.get_rng_state(), np_rng=np.random.get_state(), best_step=self.best_step)

    def save(self, fn):
        tmp = os.path.join(self.dir, fn + ".tmp"); torch.save(self._state(), tmp); os.replace(tmp, os.path.join(self.dir, fn))

    def load(self, fn):
        st = torch.load(os.path.join(self.dir, fn), map_location=self.c.DEVICE, weights_only=False)
        self.model.load_state_dict(st["model"])
        self.ema_model.load_state_dict(st.get("ema_model", st["model"]))
        self.opt.load_state_dict(st["opt"]); self.sched.load_state_dict(st["sched"])
        self.step, self.best, self.bad, self.history = st["step"], st["best"], st["bad"], st["history"]
        self.best_step = st.get("best_step", 0)
        torch.set_rng_state(st["torch_rng"].cpu()); np.random.set_state(st["np_rng"])

    def done(self):
        return os.path.exists(os.path.join(self.dir, "done.json"))

    def load_best(self):
        st = torch.load(os.path.join(self.dir, "best.pt"), map_location=self.c.DEVICE, weights_only=False)
        self.model.load_state_dict(st.get("ema_model", st["model"]))
        self.model.eval(); return self.model

    def curves(self, keys):
        if not self.history:
            return
        h = pd.DataFrame(self.history); h.to_csv(os.path.join(self.dir, "history.csv"), index=False)
        fig, axs = plt.subplots(1, len(keys), figsize=(5.2 * len(keys), 3.6))
        axs = np.atleast_1d(axs)
        for a, (tr, va, lab) in zip(axs, keys):
            if tr in h:
                a.plot(h.step, h[tr], lw=1.2, label="training")
            if va in h:
                a.plot(h.step, h[va], lw=1.2, label="validation")
            a.set_xlabel("step"); a.set_ylabel(lab); a.legend(frameon=False); a.grid(alpha=.25)
        fig.tight_layout(); fig.savefig(os.path.join(self.dir, "curves.png"), dpi=150); plt.close(fig)

    # ------------------------------------------------------------------ sampling and EMA
    @torch.no_grad()
    def _update_ema(self):
        if self.c.EMA_DECAY <= 0.0 or self.step <= self.c.WARMUP:
            self.ema_model.load_state_dict(self.model.state_dict())
            return
        d = self.c.EMA_DECAY
        for ep, p in zip(self.ema_model.parameters(), self.model.parameters()):
            ep.mul_(d).add_(p, alpha=1.0 - d)
        for eb, b in zip(self.ema_model.buffers(), self.model.buffers()):
            eb.copy_(b)

    def _sample_pix(self, rng, n, pools=None):
        pools = self.d.pools if pools is None else pools
        out = []
        for k, f in self.c.PIX_STRATA.items():
            pool = pools[k]
            if len(pool) == 0:
                pool = pools["uniform"]
            out.append(rng.choice(pool, int(round(n * f)), replace=len(pool) < n))
        return np.concatenate(out)

    def _sample_days(self, rng, n):
        nw = int(n * self.c.DATE_WET_FRAC)
        return np.r_[rng.choice(self.d.wet_train, nw), rng.choice(self.d.days_f["train"], n - nw)]

    # ------------------------------------------------------------------ training
    def train(self):
        c, d, m = self.c, self.d, self.model
        if self.done():
            print(f"[{self.name} s{self.seed}] already trained -> final EMA checkpoint", flush=True); return self.load_best()
        if os.path.exists(os.path.join(self.dir, "last.pt")):
            self.load("last.pt"); print(f"[{self.name} s{self.seed}] resumed at step {self.step}", flush=True)
        t0 = time.time()
        while self.step < c.STEPS:
            m.train(); rng = np.random.default_rng([self.seed, self.step])
            tout = m.run_temporal(self.U)
            qd = rng.choice(d.days_q["train"], int(len(d.days_q["train"]) * c.Q_DAY_FRAC), replace=False)
            days = self._sample_days(rng, c.T_DATES)
            pix = self._sample_pix(rng, c.B_PIX)
            y = torch.from_numpy(d.labels(pix, days).astype("float32")).to(c.DEVICE)
            x = torch.from_numpy(d.static_n(pix)).to(c.DEVICE)
            lg = m.grid_logits(tout, torch.as_tensor(days, device=c.DEVICE), x)
            loss, lq, lf = self.loss_fn(tout["logq"], qd, lg, y)
            self.opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), c.GRAD_CLIP); self.opt.step(); self.sched.step(); self.step += 1
            self._update_ema()
            if self.step % c.EVAL_EVERY == 0 or self.step == c.STEPS:
                ev = self.evaluate()
                rec = dict(step=self.step, train_loss=float(loss), train_q=float(lq), train_flood=float(lf), **ev, lr=self.opt.param_groups[0]["lr"],
                           seconds=round(time.time() - t0, 1))
                self.history.append(rec)
                print(f"[{self.name} s{self.seed}] step {self.step:5d} loss {float(loss):.4f} | val Q {ev['val_q']:.4f} flood {ev['val_flood']:.5f} "
                      f"AP {ev['val_AP']:.3f} ({time.time() - t0:.0f}s)", flush=True)
            if self.step % c.CKPT_EVERY == 0:
                self.save("last.pt")
        self.best_step = self.step; self.save("best.pt")              # "best.pt" = final EMA weights of the fixed budget
        self.save("last.pt")
        self.curves([("train_q", "val_q", "discharge loss"), ("train_flood", "val_flood", "flood BCE"), (None, "val_AP", "validation AUC-PR")])
        at_best = next((r for r in self.history if r["step"] == self.best_step), self.history[-1] if self.history else {})
        jdump(dict(step=self.step, best=self.best, best_step=self.best_step, val_at_best={k: at_best.get(k) for k in ("val_q", "val_flood", "val_AP")},
                   val_q0=self.q0, val_f0=self.f0, n_val_pix=int(len(self.val_pix)), n_val_days=int(len(self.val_days)), n_val_pos=int(self.val_lab.sum()),
                   n_params=n_params(m)), os.path.join(self.dir, "done.json"))
        return self.load_best()

    @torch.no_grad()
    def evaluate(self):
        m = self.ema_model; m.eval(); d = self.d
        tout = m.run_temporal(self.U)
        vq = float(self.loss_fn.discharge(tout["logq"], d.days_q["val"]))
        lg = []; ch = 2048
        for k in range(0, len(self.val_pix), ch):
            lg.append(m.grid_logits(tout, torch.as_tensor(self.val_days, device=self.c.DEVICE), self.val_x[k:k + ch]))
        lg = torch.cat(lg); vf = float(self.loss_fn.flood(lg, self.val_lab))
        sm = StreamMetrics(); sm.update(torch.sigmoid(lg).cpu().numpy(), self.val_lab.cpu().numpy() > 0.5)
        r = sm.result()
        return dict(val_q=vq, val_flood=vf, val_AP=r.get("AUC_PR", float("nan")))
