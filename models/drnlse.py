"""DRNLSE: dual-branch DRFEM with a shared 1x1 cross-modal projection."""

import torch.nn as nn

from .d_resnet import DualBranchDResNet


class DRNLSE(nn.Module):
    """Dilated Residual Network with Learnable Structure Enhancement."""

    def __init__(self, in_channels=1, feature_channels=8):
        super().__init__()
        self.feature_channels = feature_channels

        self.dual_dresnet = DualBranchDResNet(in_channels, feature_channels)

        # DRFEM output width (32) -> C = feature_channels (8).
        branch_width = self.dual_dresnet.opt_branch.out_channels_actual
        self.proj = nn.Conv2d(branch_width, feature_channels, kernel_size=1,
                              bias=False)

    def forward(self, opt_img, sar_img):
        """Return the projected optical and SAR feature maps."""
        feat_opt, feat_sar = self.dual_dresnet(opt_img, sar_img)
        return self.proj(feat_opt), self.proj(feat_sar)

    def get_parameter_count(self):
        """Return parameter counts in millions."""
        def count(module):
            return sum(p.numel() for p in module.parameters()) / 1e6

        return {
            'DRFEM (optical)': count(self.dual_dresnet.opt_branch),
            'DRFEM (SAR)': count(self.dual_dresnet.sar_branch),
            'Shared projection': count(self.proj),
            'Total': count(self),
        }
