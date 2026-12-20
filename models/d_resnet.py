"""DRFEM: full-resolution dilated residual feature extractor for DRNLSE.

LSEM -> nine-block dilated hourglass -> symmetric skip fusion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LSEM(nn.Module):
    """Learnable Structure Enhancement Module: I - (w_c * I)."""

    def __init__(self, in_channels=1, out_channels=8, kernel_size=7,
                 sigma_range=(0.6, 2.0)):
        super().__init__()
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        self.sigma_range = sigma_range

        # The attribute name matches the released checkpoint keys.
        self.local_mean = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            groups=in_channels, bias=False)
        self.reset_to_varied()

    def reset_to_varied(self):
        """Initialize the kernels as distinct-width normalized Gaussians."""
        ks = self.kernel_size
        lo, hi = self.sigma_range
        y, x = torch.meshgrid(
            torch.arange(ks, dtype=torch.float32),
            torch.arange(ks, dtype=torch.float32),
            indexing='ij')
        center = (ks - 1) / 2.0
        with torch.no_grad():
            for i in range(self.out_channels):
                sigma = lo + (hi - lo) * i / max(self.out_channels - 1, 1)
                g = torch.exp(-((x - center) ** 2 + (y - center) ** 2)
                              / (2.0 * sigma ** 2))
                self.local_mean.weight.data[i, 0] = g / g.sum()

    def forward(self, x):
        xp = F.pad(x, (self.padding,) * 4, mode='reflect')
        x_exp = x.expand(-1, self.out_channels, -1, -1)
        return x_exp - self.local_mean(xp)


class DResNetBlock(nn.Module):
    """Dilated residual block: two 3x3 dilated convolutions plus a 1x1 skip."""

    def __init__(self, in_channels, out_channels, dilation):
        super().__init__()
        self.dilation = dilation

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3,
                      dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3,
                      dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1,
                              bias=False)

    def forward(self, x):
        out = F.pad(x, (self.dilation,) * 4, mode='reflect')
        out = self.conv1(out)
        out = F.pad(out, (self.dilation,) * 4, mode='reflect')
        out = self.conv2(out)
        return out + self.skip(x)


class DResNet(nn.Module):
    """One DRFEM branch (paper configuration: 9 blocks, channels 32-96-32)."""

    DILATIONS = (1, 2, 5, 11, 23, 11, 5, 2, 1)
    CHANNELS = (32, 48, 64, 80, 96, 80, 64, 48, 32)
    NUM_LEVELS = 5

    def __init__(self, in_channels=1, out_channels=8):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.lsem = LSEM(in_channels=in_channels, out_channels=out_channels)

        # setattr keeps the state-dict names block1..block9.
        self._blocks = []
        for i, dilation in enumerate(self.DILATIONS):
            in_ch = out_channels if i == 0 else self.CHANNELS[i - 1]
            block = DResNetBlock(in_ch, self.CHANNELS[i], dilation)
            setattr(self, f'block{i + 1}', block)
            self._blocks.append(block)

        # Symmetric skip fusion (merge6..merge9).
        self._merges = []
        for i in range(self.NUM_LEVELS, len(self.DILATIONS)):
            c = self.CHANNELS[i]
            merge = nn.Sequential(
                nn.Conv2d(2 * c, c, kernel_size=1, bias=False),
                nn.BatchNorm2d(c),
                nn.ReLU(inplace=True),
            )
            setattr(self, f'merge{i + 1}', merge)
            self._merges.append(merge)

        self.out_channels_actual = self.CHANNELS[-1]

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Restore the LSEM Gaussian initialization after kaiming.
        self.lsem.reset_to_varied()

    def forward(self, x):
        x = self.lsem(x)

        outs = {}
        out = self._blocks[0](x)
        outs[0] = out
        for i in range(1, self.NUM_LEVELS):
            out = self._blocks[i](out)
            outs[i] = out

        total_blocks = len(self.DILATIONS)
        for k, i in enumerate(range(self.NUM_LEVELS, total_blocks)):
            out = self._blocks[i](out)
            enc = outs[total_blocks - 1 - i]
            out = self._merges[k](torch.cat([out, enc], dim=1))
        return out


class DualBranchDResNet(nn.Module):
    """Pseudo-siamese optical/SAR branches with independent weights."""

    def __init__(self, in_channels=1, out_channels=8):
        super().__init__()
        self.opt_branch = DResNet(in_channels, out_channels)
        self.sar_branch = DResNet(in_channels, out_channels)

    def forward(self, opt_img, sar_img):
        return self.opt_branch(opt_img), self.sar_branch(sar_img)
