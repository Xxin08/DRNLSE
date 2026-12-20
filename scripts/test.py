#!/usr/bin/env python3
"""Evaluate a trained DRNLSE checkpoint and visualise samples."""

import argparse
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, 'scripts'))

import train as T
from utils.fft_utils import fft_match_batch
from utils.visualizer import Visualizer


def format_param_count(model):
    total = sum(p.numel() for p in model.parameters())
    return total, total / 1e6


def _timed_stats(fn, warmup, repeat, use_cuda):
    """Time ``fn`` after ``warmup`` calls; return mean/std/percentiles/FPS."""
    for _ in range(warmup):
        fn()
    times = []
    if use_cuda:
        torch.cuda.synchronize()
        for _ in range(repeat):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
    else:
        for _ in range(repeat):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    return {
        'mean_ms': float(arr.mean()),
        'std_ms': float(arr.std()),
        'min_ms': float(arr.min()),
        'max_ms': float(arr.max()),
        'p50_ms': float(np.percentile(arr, 50)),
        'p95_ms': float(np.percentile(arr, 95)),
        'p99_ms': float(np.percentile(arr, 99)),
        'fps': float(1000.0 / arr.mean()),
    }


def measure_inference_latency(trainer, model, loader, device,
                              warmup_steps=10, repeat_steps=50):
    """Return single-sample latency for the forward pass and full pipeline."""
    model.eval()
    opt = sar = None
    for batch in loader:
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            opt = batch[0][:1].to(device)
            sar = batch[1][:1].to(device)
            break
    if opt is None:
        return {}

    R = trainer.search_rad
    use_cuda = torch.cuda.is_available()

    # One 256x192 pair for feature-only timing.
    opt_c, sar_c, _, _, _ = trainer._apply_random_offset(opt, sar)

    def feat_only():
        with torch.no_grad():
            model(opt_c, sar_c)

    def full_pipeline():
        with torch.no_grad():
            opt_c2, sar_c2, _, _, _ = trainer._apply_random_offset(opt, sar)
            feat_opt, feat_sar = model(opt_c2, sar_c2)
            sim = fft_match_batch(feat_opt, feat_sar, R)
            sim.reshape(-1).argmin()

    return {
        'n_repeat': repeat_steps,
        'feat': _timed_stats(feat_only, warmup_steps, repeat_steps, use_cuda),
        'full': _timed_stats(full_pipeline, warmup_steps, repeat_steps,
                             use_cuda),
    }


def print_latency_stats(stage, stats):
    """Print one latency stage."""
    print(f"    {stage:5s}: mean={stats['mean_ms']:7.3f}ms "
          f"std={stats['std_ms']:.3f} min={stats['min_ms']:.3f} "
          f"max={stats['max_ms']:.3f} P50={stats['p50_ms']:.3f} "
          f"P95={stats['p95_ms']:.3f} P99={stats['p99_ms']:.3f} "
          f"FPS={stats['fps']:.1f}")


def measure_forward_latency_whole_set(model, loader, device):
    """Return forward-only latency per sample (loader tensors as-is)."""
    model.eval()
    latencies = []
    with torch.no_grad():
        for opt, sar in loader:
            opt = opt.to(device)
            sar = sar.to(device)
            t0 = time.perf_counter()
            _ = model(opt, sar)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latencies.append(
                (time.perf_counter() - t0) * 1000.0 / opt.size(0))
    return float(np.mean(latencies)) if latencies else 0.0


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate a DRNLSE checkpoint and visualise samples')
    parser.add_argument('--config', default='configs/soma1m.yaml')
    parser.add_argument('--checkpoint', default=None,
                        help='checkpoint path (default: '
                             'checkpoints/best_model_{dataset}.pth)')
    parser.add_argument('--device', default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--mode', default='test',
                        choices=['train', 'val', 'test'])
    parser.add_argument('--vis_samples', type=int, default=10,
                        help='number of samples to visualise')
    parser.add_argument('--vis-start', type=int, default=0,
                        help='first sample index for visualisation')
    parser.add_argument('--vis-indices', default=None,
                        help='JSON file with an "indices" list; overrides '
                             '--vis-start')
    parser.add_argument('--save_dir', default=None,
                        help='output directory (default results/test_viz)')
    parser.add_argument('--viz-only', action='store_true',
                        help='skip full-split evaluation and generate only '
                             'the visualisations')
    parser.add_argument('--latency-warmup', type=int, default=10,
                        help='warmup steps for repeated latency measurement')
    parser.add_argument('--latency-repeats', type=int, default=50,
                        help='repeat steps for repeated latency measurement')
    args = parser.parse_args()

    config = T.load_config(args.config)
    T.set_seed(args.seed)

    if args.device:
        device = torch.device(args.device)
    else:
        gpu_id = config.get('device', {}).get('gpu', 0)
        device = torch.device(
            f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model_config = config.get('model', {})
    model = T.DRNLSE(
        in_channels=model_config.get('in_channels', 1),
        feature_channels=model_config.get('feature_channels', 8),
    )
    ds_name = config.get('dataset', {}).get('name', 'SOMA-1M')
    ckpt_path = args.checkpoint or os.path.join(
        BASE_DIR, 'checkpoints', f'best_model_{ds_name}.pth')
    print(f'Loading checkpoint: {ckpt_path}')
    checkpoint = torch.load(ckpt_path, map_location=device,
                            weights_only=False)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    model.eval()

    total_params, total_m_params = format_param_count(model)
    print(f"[Model] parameters: {total_params:,} ({total_m_params:.2f} M)")

    test_dataset = T.create_dataset(config, mode=args.mode)
    batch_size = config.get('training', {}).get('batch_size', 8)
    test_loader = DataLoader(test_dataset, batch_size=batch_size,
                             shuffle=False, num_workers=4, pin_memory=True)
    print(f'[{args.mode}] samples: {len(test_dataset)}')

    criterion = T.create_loss(config)
    optimizer = T.create_optimizer(model, config)
    scheduler = T.create_scheduler(optimizer, config)
    config['checkpoint_dir'] = os.path.join(BASE_DIR, 'checkpoints')
    trainer = T.Trainer(
        model=model, criterion=criterion, optimizer=optimizer,
        scheduler=scheduler, device=device, config=config)

    if not args.viz_only:
        metrics = trainer.validate(test_loader)
        latency = measure_inference_latency(
            trainer, model, test_loader, device,
            warmup_steps=args.latency_warmup,
            repeat_steps=args.latency_repeats)
        fwd_latency_ms = measure_forward_latency_whole_set(
            model, test_loader, device)

        print('=' * 60)
        print(f"[{args.mode}] CMR@1/2/3/4/5: "
              f"{metrics['CMR@1px']:.3f}/{metrics['CMR@2px']:.3f}/"
              f"{metrics['CMR@3px']:.3f}/{metrics['CMR@4px']:.3f}/"
              f"{metrics['CMR@5px']:.3f}")
        print(f"[{args.mode}] RMSE: {metrics['RMSE']:.2f} "
              f"AvgL2: {metrics['AvgL2']:.2f}")
        print(f"[{args.mode}] forward latency: "
              f"{fwd_latency_ms:.3f} ms/sample")
        if latency:
            print(f"[{args.mode}] repeated timing (warmup "
                  f"{args.latency_warmup}, repeat {latency['n_repeat']}):")
            print_latency_stats('feat', latency['feat'])
            print_latency_stats('full', latency['full'])
        print(f"[{args.mode}] loss: {metrics['val_loss']:.4f}")
        print('=' * 60)
    else:
        metrics = latency = None
        fwd_latency_ms = 0.0
        print('[viz-only] skipping evaluation and latency measurement')

    def load_color_optical(ds, index):
        """Re-read the original colour optical image for visualisation."""
        pairs = getattr(ds, 'pairs', None)
        if not pairs:
            return None
        bgr = cv2.imread(pairs[index][0], cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    R = trainer.search_rad
    save_dir = args.save_dir or os.path.join(BASE_DIR, 'results', 'test_viz')
    vis = Visualizer(save_dir=save_dir)

    if args.vis_indices:
        with open(args.vis_indices, encoding='utf-8') as f:
            selected = list(json.load(f)['indices'])[:args.vis_samples]
    else:
        n_start = min(args.vis_samples, len(test_dataset) - args.vis_start)
        selected = list(range(args.vis_start, args.vis_start + n_start))
    print(f"\nVisualising {len(selected)} samples -> {save_dir}")

    # Deterministic offsets.
    vis_rng = random.Random(args.seed)
    max_offset = min(trainer.random_offset, R - trainer.extent_pos)
    offsets = [(vis_rng.randint(-max_offset, max_offset),
                vis_rng.randint(-max_offset, max_offset))
               for _ in range(len(test_dataset))]
    vis_offsets = [offsets[k] for k in selected]

    vis_dists = []
    with torch.no_grad():
        for index, k in enumerate(selected):
            opt_img, sar_img = test_dataset[k]
            opt_t = opt_img.unsqueeze(0).to(device)
            sar_t = sar_img.unsqueeze(0).to(device)

            i0, j0 = vis_offsets[index]
            opt_c, sar_c, _, i_list, j_list = trainer._apply_random_offset(
                opt_t, sar_t, i_list=[i0], j_list=[j0])

            feat_opt, feat_sar = model(opt_c, sar_c)
            sim = fft_match_batch(feat_opt, feat_sar, R)
            pred_idx = sim.reshape(-1).argmin()
            pred_y = float(pred_idx // sim.shape[-1])
            pred_x = float(pred_idx % sim.shape[-1])
            gt_y, gt_x = R + i_list[0], R + j_list[0]

            error = float(np.hypot(pred_y - gt_y, pred_x - gt_x))
            vis_dists.append(error)

            opt_patch = opt_c[0, 0].cpu().numpy()
            sar_patch = sar_c[0, 0].cpu().numpy()

            color = load_color_optical(test_dataset, k)
            if color is not None:
                m = trainer.crop_margin
                opt_patch = color[m:m + opt_patch.shape[0],
                                  m:m + opt_patch.shape[1]]

            vis.visualize_match_result(
                opt_patch=opt_patch, sar_patch=sar_patch,
                match_coord=(pred_y, pred_x),
                gt_offset=(gt_y, gt_x),
                response_map=1.0 - sim[0].cpu().numpy(),
                save_name=f'match_{index:03d}.png')
            print(f"  sample {k}: pred=({pred_y:.1f},{pred_x:.1f}) "
                  f"gt=({gt_y},{gt_x}) err={error:.2f}px")

    vis_dists = np.asarray(vis_dists, dtype=np.float64)
    if len(vis_dists):
        vis_cmr = {
            'vis_cmr1': float(np.mean(vis_dists <= 1.0)),
            'vis_cmr2': float(np.mean(vis_dists <= 2.0)),
            'vis_cmr3': float(np.mean(vis_dists <= 3.0)),
            'vis_cmr4': float(np.mean(vis_dists <= 4.0)),
            'vis_cmr5': float(np.mean(vis_dists <= 5.0)),
            'vis_rmse': float(np.sqrt(np.mean(vis_dists ** 2))),
            'vis_avg_l2': float(np.mean(vis_dists)),
        }
        print(f"\n[visual subset n={len(vis_dists)}] "
              f"CMR@1/2/3/4/5: {vis_cmr['vis_cmr1']:.3f}/"
              f"{vis_cmr['vis_cmr2']:.3f}/{vis_cmr['vis_cmr3']:.3f}/"
              f"{vis_cmr['vis_cmr4']:.3f}/{vis_cmr['vis_cmr5']:.3f} "
              f"RMSE: {vis_cmr['vis_rmse']:.2f} "
              f"AvgL2: {vis_cmr['vis_avg_l2']:.2f}")
    else:
        vis_cmr = {}

    if not args.viz_only:
        os.makedirs(save_dir, exist_ok=True)
        summary = {
            'mode': args.mode,
            'checkpoint': ckpt_path,
            'num_samples': len(test_dataset),
            'single_inference_ms': fwd_latency_ms,
            'full_pipeline_ms': (float(latency['full']['mean_ms'])
                                 if latency else None),
            'latency_ms': latency,
            'full': {k: float(metrics[k]) for k in (
                'CMR@1px', 'CMR@2px', 'CMR@3px', 'CMR@4px', 'CMR@5px',
                'RMSE', 'AvgL2', 'val_loss')},
            **vis_cmr,
        }
        summary_path = os.path.join(save_dir, 'metrics.json')
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, default=str)
        print(f"\nMetrics saved to {summary_path}")


if __name__ == '__main__':
    main()
