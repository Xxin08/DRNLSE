"""FFT-accelerated dense SSD matching.

Optical search map [B,C,S,S] and SAR template [B,C,T,T], with T = S - 2R.
The response map is [B,2R+1,2R+1]; smaller values are better.
"""

import torch


def fft_match_batch(feature_opt, feature_sar, search_rad):
    """Return the [B, 2R+1, 2R+1] SSD response map."""
    B, C, S, _ = feature_opt.shape
    _, _, T, _ = feature_sar.shape
    R = int(search_rad)

    if S - T != 2 * R:
        raise ValueError(
            f'template size T={T} must equal S - 2R = {S - 2 * R} '
            f'(S={S}, R={R})')

    # Template support inside the search map.
    support = torch.zeros_like(feature_opt)
    support[:, :, :T, :T] = 1.0

    # Search-window energy.
    energy = torch.fft.ifft2(torch.sum(
        torch.fft.fft2(feature_opt ** 2) * torch.conj(torch.fft.fft2(support)),
        dim=1)).real
    energy = energy[:, :2 * R + 1, :2 * R + 1]

    # Cross-correlation with the zero-padded template.
    template = torch.zeros_like(feature_opt)
    template[:, :, :T, :T] = feature_sar
    corr = torch.fft.ifft2(torch.sum(
        torch.fft.fft2(feature_opt) * torch.conj(torch.fft.fft2(template)),
        dim=1)).real
    corr = corr[:, :2 * R + 1, :2 * R + 1]

    # Drop the constant template energy and normalise by S^2.
    return (energy - 2.0 * corr) / (S * S)
