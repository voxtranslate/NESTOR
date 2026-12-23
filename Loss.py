"""
Loss classes of NESTOR (identical to the losses of the original NESTOR v3.1 script).

  DischargeLoss : MSE on the normalised log-discharge at the four horizons + BETA_PEAK x the linear-scale error
                  (m3/s) divided by the training variance of the discharge (peak-sensitive term).
  FloodLoss     : binary cross-entropy with logits on the pixels x dates grid of HAND-FIM labels.
  NestorLoss    : LAMBDA_Q * discharge loss + LAMBDA_F * flood loss.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DischargeLoss(nn.Module):
    def __init__(self, c, data):
        super().__init__()
        dev = c.DEVICE
        self.beta = c.BETA_PEAK
        self.sd_y, self.mu_y, self.var_Q = data.sd_y, data.mu_y, data.var_Q
        self.Yn = torch.from_numpy(data.Yn).to(dev)
        self.Qt = torch.from_numpy(data.Q.astype("float32")).to(dev)
        self.H = torch.as_tensor(c.HORIZONS, device=dev)

    def forward(self, logq, days):
        days_t = torch.as_tensor(days, device=logq.device)
        tgt_idx = days_t[:, None] + self.H[None, :]
        pred = logq[days_t]; tgt = self.Yn[tgt_idx]
        mse_log = F.mse_loss(pred, tgt)
        qhat = torch.exp(pred * self.sd_y + self.mu_y); qobs = self.Qt[tgt_idx]
        return mse_log + self.beta * ((qhat - qobs) ** 2).mean() / self.var_Q


class FloodLoss(nn.Module):
    def forward(self, logits, labels):
        return F.binary_cross_entropy_with_logits(logits, labels)


class NestorLoss(nn.Module):
    """Total training loss. Returns (total, discharge term, flood term)."""

    def __init__(self, c, data):
        super().__init__()
        self.lambda_q, self.lambda_f = c.LAMBDA_Q, c.LAMBDA_F
        self.discharge = DischargeLoss(c, data)
        self.flood = FloodLoss()

    def forward(self, logq, q_days, logits, labels):
        lq = self.discharge(logq, q_days)
        lf = self.flood(logits, labels)
        return self.lambda_q * lq + self.lambda_f * lf, lq, lf
