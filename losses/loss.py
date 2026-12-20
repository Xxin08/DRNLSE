"""Joint loss: L = NSAW + lambda * TP.

NSAW is a log-mean-exp over positive and negative entries, followed by a
softplus. TP is a truncated soft-argmax distance.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.fft_utils import fft_match_batch


class JointLoss(nn.Module):
    """Normalized SAW loss plus the truncated positional loss."""

    def __init__(self, gamma=32.0, margin=0.25, search_rad=32,
                 avg_l2_weight=5.0, soft_argmax_beta=32.0,
                 avg_l2_clamp=5.0):
        super().__init__()
        self.gamma = float(gamma)
        self.margin = float(margin)
        self.search_rad = int(search_rad)
        self.avg_l2_weight = float(avg_l2_weight)
        self.soft_argmax_beta = float(soft_argmax_beta)
        self.avg_l2_clamp = float(avg_l2_clamp) if avg_l2_clamp else None

        # Ramped by the trainer; full weight for standalone evaluation.
        self.effective_avg_l2_weight = self.avg_l2_weight

    def forward(self, feat_opt, feat_sar, gt_map, gt_center):
        """Return the total loss and monitoring terms."""
        sim = 1.0 - fft_match_batch(feat_opt, feat_sar, self.search_rad)
        saw = self._norm_saw(sim, gt_map).mean()
        avg_l2 = self._positional_loss(sim, gt_center)
        total = saw + self.effective_avg_l2_weight * avg_l2

        num_pos = int(gt_map[0].sum().item())
        num_neg = int(sim.size(1) * sim.size(2) - num_pos)
        with torch.no_grad():
            pos = gt_map.bool()
            sp_mean = sim[pos].mean().item()
            sn_mean = sim[~pos].mean().item()

        device = sim.device
        return {
            'total': total,
            'saw': saw,
            'avg_l2': avg_l2,
            'sp_mean': torch.tensor(sp_mean, device=device),
            'sn_mean': torch.tensor(sn_mean, device=device),
            'num_pos': torch.tensor(num_pos, device=device),
            'num_neg': torch.tensor(num_neg, device=device),
        }

    def compute_loss(self, feat_opt, feat_sar, gt_map, gt_center):
        """Return only the scalar total loss."""
        return self.forward(feat_opt, feat_sar, gt_map, gt_center)['total']

    def _norm_saw(self, sim, gt_map):
        """Per-sample normalized SAW loss, shape [B]."""
        B = sim.size(0)
        delta_p = 1.0 - self.margin
        delta_n = self.margin

        sim_flat = sim.reshape(B, -1)
        pos_mask = gt_map.bool().reshape(B, -1)
        neg_mask = ~pos_mask

        lse_p_list = []
        lse_n_list = []
        for k in range(B):
            # Positive logits.
            pk = sim_flat[k][pos_mask[k]]
            ap = torch.clamp_min(-pk.detach() + 1.0 + self.margin, min=0.0)
            lp = torch.logsumexp(-ap * (pk - delta_p) * self.gamma, dim=0)
            lp = lp - math.log(pk.numel())
            lse_p_list.append(lp)

            # Negative logits.
            nk = sim_flat[k][neg_mask[k]]
            an = torch.clamp_min(nk.detach() + self.margin, min=0.0)
            ln = torch.logsumexp(an * (nk - delta_n) * self.gamma, dim=0)
            ln = ln - math.log(nk.numel())
            lse_n_list.append(ln)

        lse_p = torch.stack(lse_p_list, dim=0)
        lse_n = torch.stack(lse_n_list, dim=0)
        return F.softplus(lse_n + lse_p)

    def _positional_loss(self, sim, gt_center):
        """Truncated distance between the soft-argmax peak and the GT centre."""
        B, H, W = sim.shape
        flat = sim.reshape(B, H * W)
        w = F.softmax(flat * self.soft_argmax_beta, dim=1)

        ys = torch.arange(H, device=sim.device, dtype=sim.dtype).view(1, H, 1)
        xs = torch.arange(W, device=sim.device, dtype=sim.dtype).view(1, 1, W)
        pred_y = (w.view(B, H, W) * ys).sum(dim=(1, 2))
        pred_x = (w.view(B, H, W) * xs).sum(dim=(1, 2))

        gt = torch.as_tensor(gt_center, device=sim.device, dtype=sim.dtype)
        gt = gt.reshape(-1, 2)
        gt_y, gt_x = gt[:, 0], gt[:, 1]

        dist = torch.sqrt((pred_y - gt_y) ** 2 + (pred_x - gt_x) ** 2 + 1e-6)
        if self.avg_l2_clamp is not None:
            dist = torch.clamp(dist, max=self.avg_l2_clamp)
        return dist.mean()
