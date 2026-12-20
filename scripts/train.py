#!/usr/bin/env python3
"""Train DRNLSE with the paper configuration.

Optical 256x256 search patch, SAR 192x192 template, R=32, random offset in
[-31,31]. JointLoss, AdamW, cosine annealing, batch size 8, 60 epochs.
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from models import DRNLSE
from losses import JointLoss
from utils.fft_utils import fft_match_batch


def set_seed(seed=42):
    """Fix the seed and enable cuDNN's fast convolution algorithms."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Faster than strict determinism; data order is fixed separately.
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def load_config(config_path):
    """Load a YAML configuration."""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def create_loss(config):
    """Create the paper's joint loss."""
    loss_config = config.get('loss', {})
    match_config = config.get('matching', {})
    return JointLoss(
        gamma=loss_config.get('gamma', 32.0),
        margin=loss_config.get('margin', 0.25),
        search_rad=match_config.get('search_rad', 32),
        avg_l2_weight=loss_config.get('avg_l2_weight', 5.0),
        soft_argmax_beta=loss_config.get('soft_argmax_beta', 32.0),
        avg_l2_clamp=loss_config.get('avg_l2_clamp', 5.0),
    )


def create_optimizer(model, config):
    """Create the paper's AdamW optimizer."""
    opt_config = config.get('optimizer', {})
    return torch.optim.AdamW(
        model.parameters(),
        lr=opt_config.get('lr', 0.001),
        weight_decay=opt_config.get('weight_decay', 0.001),
    )


def create_scheduler(optimizer, config):
    """Create the paper's cosine annealing scheduler."""
    sched_config = config.get('scheduler', {})
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['training']['max_epochs'],
        eta_min=sched_config.get('eta_min', 0.0001),
    )


def create_dataset(config, mode='train'):
    """Create the pre-cropped dataset from the external datasets package."""
    ds_config = config.get('dataset', {})
    candidates = [
        ds_config.get('code_dir'),
        os.environ.get('DRNLSE_DATASETS_DIR'),
        os.path.join(BASE_DIR, 'datasets'),
    ]
    # Insert in reverse to keep the priority order.
    for candidate in reversed([c for c in candidates if c]):
        if candidate not in sys.path:
            sys.path.insert(0, candidate)

    try:
        from datasets import OSDataset, SOMADataset
    except ImportError as exc:
        raise ImportError(
            "The dataset package 'datasets' (OSDataset / SOMADataset) was not "
            "found. Put it under <repo>/datasets, set dataset.code_dir in the "
            "YAML, or set the DRNLSE_DATASETS_DIR environment variable."
        ) from exc

    ds_name = ds_config.get('name', 'SOMA-1M')
    root_dir = ds_config.get('root_dir', './data')
    aug_config = config.get('augmentation', None)

    if ds_name == 'OS_Dataset_2.0':
        return OSDataset(root_dir=root_dir, mode=mode, aug_config=aug_config)
    if ds_name == 'SOMA-1M':
        return SOMADataset(root_dir=root_dir, mode=mode, aug_config=aug_config)
    raise ValueError(f"Unknown dataset: {ds_name}")


def _make_pbar(iterable, desc, total=None):
    """Use tqdm on a terminal and plain text when output is redirected."""
    if not sys.stdout.isatty():
        n = total if total else len(iterable)
        print(f"[{desc}] {n} items", flush=True)
        return iterable
    return tqdm(iterable, desc=desc, total=total)


class Trainer:
    """Training, validation and checkpoint management for DRNLSE."""

    def __init__(self, model, criterion, optimizer, scheduler, device, config):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config

        self.current_epoch = 1
        self.best_val_loss = float('inf')
        self.best_cmr3 = float('-inf')

        match_config = config.get('matching', {})
        training_config = config.get('training', {})
        loss_config = config.get('loss', {})

        self.search_rad = int(match_config.get('search_rad', 32))
        self.extent_pos = int(match_config.get('extent_pos', 1))
        self.crop_margin = int(match_config.get('crop_margin', 0))
        self.pos_extent = int(loss_config.get('pos_extent', 3))
        self.random_offset = int(training_config.get('random_offset', 32))

        self.checkpoint_dir = config.get('checkpoint_dir', './checkpoints')
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.dataset_name = config.get('dataset', {}).get('name', 'SOMA-1M')

        print(
            f"[Trainer] random offset + FFT-SSD matching: "
            f"search_rad={self.search_rad}, "
            f"random_offset={self.random_offset}, "
            f"extent_pos={self.extent_pos}, "
            f"pos_extent={self.pos_extent}, "
            f"crop_margin={self.crop_margin}",
            flush=True,
        )

    @staticmethod
    def _loss_components_str(loss_dict):
        """Format the monitoring terms of a loss dictionary."""
        parts = []
        for key, value in loss_dict.items():
            if key != 'total' and key not in ('num_pos', 'num_neg'):
                v = value.item() if hasattr(value, 'item') else value
                parts.append(f"{key}={v:.4f}")
        return ' '.join(parts)

    def _apply_positional_weight_ramp(self):
        """Raise the positional weight linearly to lambda over ten epochs."""
        crit = self.criterion
        if not hasattr(crit, 'effective_avg_l2_weight'):
            return
        ramp = max(int(self.config.get('training', {}).get(
            'avg_l2_ramp_epochs', 10)), 1)
        target = crit.avg_l2_weight
        weight = target * min(1.0, max(0.0, self.current_epoch / ramp))
        if abs(weight - crit.effective_avg_l2_weight) > 1e-6:
            crit.effective_avg_l2_weight = weight
            print(f"[ramp] Epoch {self.current_epoch}: "
                  f"positional weight = {weight:.4f} (target {target})",
                  flush=True)

    def _apply_random_offset(self, opt, sar, i_list=None, j_list=None):
        """Return cropped patches and the GT map for a random offset."""
        B = opt.size(0)
        H, W = opt.size(-2), opt.size(-1)
        R = self.search_rad
        e = self.extent_pos
        m = self.crop_margin

        win_h, win_w = H - 2 * m, W - 2 * m
        sar_h, sar_w = win_h - 2 * R, win_w - 2 * R
        if sar_h < 1 or sar_w < 1:
            raise ValueError(
                f"SAR template window {sar_h}x{sar_w} is empty: the optical "
                f"window {win_h}x{win_w} must be at least 2R+1 = {2 * R + 1} "
                f"(crop_margin={m})")

        max_i = min(self.random_offset, R - e)
        max_j = min(self.random_offset, R - e)
        if i_list is None or j_list is None:
            i_list = [random.randint(-max_i, max_i) for _ in range(B)]
            j_list = [random.randint(-max_j, max_j) for _ in range(B)]
        else:
            assert len(i_list) == B and len(j_list) == B, \
                f"offset list lengths ({len(i_list)}, {len(j_list)}) must match B={B}"

        opt_c = opt[:, :, m:H - m, m:W - m]
        sar_aligned = sar[:, :, m:H - m, m:W - m]

        sar_list = []
        for k in range(B):
            y0 = R + i_list[k]
            x0 = R + j_list[k]
            patch = sar_aligned[k, :, y0:y0 + sar_h, x0:x0 + sar_w]
            if patch.shape[-2] != sar_h or patch.shape[-1] != sar_w:
                raise RuntimeError(
                    f"SAR template crop {tuple(patch.shape[-2:])} does not "
                    f"match the expected {(sar_h, sar_w)}; check the offset "
                    f"bounds")
            sar_list.append(patch)
        sar_c = torch.stack(sar_list, dim=0)

        gt_map = torch.zeros(B, 2 * R + 1, 2 * R + 1, device=opt.device)
        pe = self.pos_extent
        for k in range(B):
            y0 = R - pe + i_list[k]
            y1 = R + pe + 1 + i_list[k]
            x0 = R - pe + j_list[k]
            x1 = R + pe + 1 + j_list[k]
            # Clip at the response-map edge.
            y0 = max(0, y0)
            y1 = min(gt_map.shape[1], y1)
            x0 = max(0, x0)
            x1 = min(gt_map.shape[2], x1)
            if y1 > y0 and x1 > x0:
                gt_map[k, y0:y1, x0:x1] = 1.0

        return opt_c, sar_c, gt_map, i_list, j_list

    def train_one_epoch(self, train_loader):
        """Train for one epoch."""
        self.model.train()
        self._apply_positional_weight_ramp()
        t_start = time.time()

        loss_acc = torch.zeros((), device=self.device)
        total_sub = {}

        pbar = _make_pbar(train_loader,
                          desc=f"Epoch {self.current_epoch} [Train]",
                          total=len(train_loader))
        for batch_idx, (opt, sar) in enumerate(pbar):
            opt = opt.to(self.device)
            sar = sar.to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            opt, sar, gt_map, i_list, j_list = self._apply_random_offset(opt, sar)
            gt_center = torch.tensor(
                [[self.search_rad + ik, self.search_rad + jk]
                 for ik, jk in zip(i_list, j_list)],
                dtype=torch.float32, device=opt.device)

            feat_opt, feat_sar = self.model(opt, sar)
            loss_dict = self.criterion(
                feat_opt, feat_sar, gt_map=gt_map, gt_center=gt_center)
            loss = loss_dict['total']
            loss.backward()
            self.optimizer.step()

            loss_acc += loss.detach()
            for key, value in loss_dict.items():
                if key != 'total':
                    total_sub[key] = total_sub.get(key, 0.0) + (
                        value.item() if hasattr(value, 'item') else value)

            if not isinstance(pbar, tqdm) and (batch_idx + 1) % 100 == 0:
                print(f"  [{batch_idx + 1}/{len(train_loader)}] "
                      f"loss={loss.item():.4f} "
                      f"{self._loss_components_str(loss_dict)}", flush=True)
            if isinstance(pbar, tqdm):
                pbar.set_postfix(loss=f'{loss.item():.4f}')

        n_batches = max(len(train_loader), 1)
        avg_loss = (loss_acc / n_batches).item()
        elapsed = time.time() - t_start
        ts = time.strftime('%H:%M:%S')
        avg_metrics = {'total': avg_loss}
        for key, value in total_sub.items():
            avg_metrics[key] = value / n_batches
        print(f"[{ts}] Epoch {self.current_epoch:3d} Train | "
              f"loss={avg_loss:.4f} "
              f"{self._loss_components_str(avg_metrics)} | "
              f"{elapsed:.0f}s", flush=True)
        return avg_metrics

    @torch.no_grad()
    def validate(self, val_loader, max_batches=None, max_samples=None):
        """Evaluate CMR@1..5, RMSE and AvgL2 on a split."""
        self.model.eval()
        R = self.search_rad
        val_loss = 0.0
        distances = []
        seen = 0
        processed_batches = 0
        max_batches = max_batches or len(val_loader)
        max_samples = max_samples or float('inf')

        for opt, sar in val_loader:
            if processed_batches >= max_batches:
                break
            processed_batches += 1
            B = opt.size(0)
            opt = opt.to(self.device)
            sar = sar.to(self.device)

            opt_c, sar_c, gt_map, i_list, j_list = self._apply_random_offset(opt, sar)
            gt_center = torch.tensor(
                [[R + ik, R + jk] for ik, jk in zip(i_list, j_list)],
                dtype=torch.float32, device=opt.device)

            feat_opt, feat_sar = self.model(opt_c, sar_c)
            loss = self.criterion.compute_loss(
                feat_opt, feat_sar, gt_map=gt_map, gt_center=gt_center)
            val_loss += loss.item() * B
            seen += B

            sim = fft_match_batch(feat_opt, feat_sar, R)
            map_size = sim.shape[-1]
            pred_idx = sim.reshape(B, -1).argmin(dim=1)
            pred_y = (pred_idx // map_size).float()
            pred_x = (pred_idx % map_size).float()

            for k in range(B):
                if len(distances) >= max_samples:
                    break
                dy = float(pred_y[k]) - (R + i_list[k])
                dx = float(pred_x[k]) - (R + j_list[k])
                distances.append(float(np.hypot(dy, dx)))
            if len(distances) >= max_samples:
                break

        val_loss /= max(seen, 1)
        dist = np.asarray(distances, dtype=np.float64)
        metrics = {
            'val_loss': val_loss,
            'CMR@1px': float(np.mean(dist <= 1.0)) if len(dist) else 0.0,
            'CMR@2px': float(np.mean(dist <= 2.0)) if len(dist) else 0.0,
            'CMR@3px': float(np.mean(dist <= 3.0)) if len(dist) else 0.0,
            'CMR@4px': float(np.mean(dist <= 4.0)) if len(dist) else 0.0,
            'CMR@5px': float(np.mean(dist <= 5.0)) if len(dist) else 0.0,
            'RMSE': float(np.sqrt(np.mean(dist ** 2))) if len(dist) else 0.0,
            'AvgL2': float(np.mean(dist)) if len(dist) else 0.0,
        }
        print(f"Epoch {self.current_epoch:3d} Val   | "
              f"loss={metrics['val_loss']:.4f} "
              f"CMR@1={metrics['CMR@1px']:.3f} "
              f"CMR@2={metrics['CMR@2px']:.3f} "
              f"CMR@3={metrics['CMR@3px']:.3f} "
              f"CMR@4={metrics['CMR@4px']:.3f} "
              f"CMR@5={metrics['CMR@5px']:.3f} "
              f"RMSE={metrics['RMSE']:.2f} "
              f"AvgL2={metrics['AvgL2']:.2f}",
              flush=True)
        return metrics

    def run(self, train_loader, val_loader, max_epochs=None):
        """Train for the paper's fixed budget and keep the best CMR@3 model."""
        if max_epochs is None:
            max_epochs = self.config.get('training', {}).get('max_epochs', 60)

        for epoch in range(self.current_epoch, max_epochs + 1):
            self.current_epoch = epoch
            self.train_one_epoch(train_loader)
            val_metrics = self.validate(val_loader)

            if val_metrics['val_loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['val_loss']

            self.scheduler.step()

            if val_metrics['CMR@3px'] > self.best_cmr3:
                self.best_cmr3 = val_metrics['CMR@3px']
                best_path = self.save_checkpoint(is_best=True)
                print(
                    f"  -> best model: {os.path.basename(best_path)} "
                    f"(epoch {epoch}, "
                    f"CMR@1={val_metrics['CMR@1px']:.3f} "
                    f"CMR@2={val_metrics['CMR@2px']:.3f} "
                    f"CMR@3={val_metrics['CMR@3px']:.3f} "
                    f"CMR@4={val_metrics['CMR@4px']:.3f} "
                    f"CMR@5={val_metrics['CMR@5px']:.3f} "
                    f"RMSE={val_metrics['RMSE']:.2f} "
                    f"AvgL2={val_metrics['AvgL2']:.2f})",
                    flush=True)

        self.save_checkpoint(epoch=max_epochs, is_final=True)
        return self.best_val_loss

    def save_checkpoint(self, epoch=None, is_best=False, is_final=False):
        """Save the best model or the final model (only these two files)."""
        if is_best:
            path = os.path.join(
                self.checkpoint_dir, f'best_model_{self.dataset_name}.pth')
        else:
            path = os.path.join(self.checkpoint_dir, 'final_model.pth')

        torch.save({
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_cmr3': self.best_cmr3,
            'config': self.config,
        }, path)
        return path

    def load_checkpoint(self, path):
        """Resume a full checkpoint."""
        checkpoint = torch.load(path, map_location=self.device,
                                weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint.get('epoch', 0) + 1
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        self.best_cmr3 = checkpoint.get('best_cmr3', float('-inf'))
        return checkpoint


def evaluate_best_model_on_test(config, checkpoint_dir, device):
    """Evaluate the best checkpoint on the test split."""
    ds_name = config.get('dataset', {}).get('name', 'SOMA-1M')
    candidate_paths = [
        os.path.join(checkpoint_dir, f'best_model_{ds_name}.pth'),
        os.path.join(checkpoint_dir, 'best_model.pth'),
        os.path.join(checkpoint_dir, 'final_model.pth'),
    ]
    best_path = next((p for p in candidate_paths if os.path.exists(p)), None)
    if best_path is None:
        print(f"[Test] No checkpoint found. Candidates: {candidate_paths}")
        return None

    print(f"[Test] Loading {best_path}")
    model_config = config.get('model', {})
    model = DRNLSE(
        in_channels=model_config.get('in_channels', 1),
        feature_channels=model_config.get('feature_channels', 8),
    ).to(device)

    checkpoint = torch.load(best_path, map_location=device,
                            weights_only=False)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    test_dataset = create_dataset(config, mode='test')
    batch_size = config.get('training', {}).get('batch_size', 8)
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True)

    criterion = create_loss(config)
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config)
    trainer = Trainer(
        model=model, criterion=criterion, optimizer=optimizer,
        scheduler=scheduler, device=device, config=config)

    metrics = trainer.validate(test_loader)

    # Forward-only latency, matching the paper's measurement (loader tensors
    # as-is).
    model.eval()
    fwd_lat_ms = []
    with torch.no_grad():
        for opt, sar in test_loader:
            opt = opt.to(device)
            sar = sar.to(device)
            t0 = time.perf_counter()
            _ = model(opt, sar)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            fwd_lat_ms.append(
                (time.perf_counter() - t0) * 1000.0 / max(opt.size(0), 1))
    single_inference_ms = float(np.mean(fwd_lat_ms)) if fwd_lat_ms else 0.0

    print('=' * 78)
    print(f"[Test] {ds_name} | "
          f"CMR@1={metrics['CMR@1px']:.3f} CMR@2={metrics['CMR@2px']:.3f} "
          f"CMR@3={metrics['CMR@3px']:.3f} CMR@4={metrics['CMR@4px']:.3f} "
          f"CMR@5={metrics['CMR@5px']:.3f} RMSE={metrics['RMSE']:.2f} "
          f"AvgL2={metrics['AvgL2']:.2f} loss={metrics['val_loss']:.4f} "
          f"single_inference={single_inference_ms:.3f} ms/sample")
    print('=' * 78)

    metrics['single_inference_ms'] = single_inference_ms
    return metrics


def main():
    parser = argparse.ArgumentParser(description='DRNLSE training')
    parser.add_argument('--config', type=str, default='configs/soma1m.yaml',
                        help='Path to the configuration file')
    parser.add_argument('--resume', type=str, default=None,
                        help='Checkpoint to resume from')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (e.g. cuda:0 or cpu)')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                        help='Directory for checkpoints')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()

    config = load_config(args.config)
    config['checkpoint_dir'] = args.checkpoint_dir

    print('=' * 78)
    print(f"[Config] {args.config}")
    print('=' * 78)
    print(yaml.safe_dump(config, sort_keys=False, allow_unicode=True,
                         default_flow_style=False), end='')
    print('=' * 78, flush=True)

    set_seed(args.seed)

    if args.device:
        device = torch.device(args.device)
    else:
        gpu_id = config.get('device', {}).get('gpu', 0)
        device = torch.device(
            f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("Creating datasets...")
    train_dataset = create_dataset(config, mode='train')
    val_dataset = create_dataset(config, mode='val')

    batch_size = config.get('training', {}).get('batch_size', 8)
    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)

    def worker_init_fn(worker_id):
        worker_seed = args.seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=False,
        generator=loader_generator, worker_init_fn=worker_init_fn)
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)
    print(f"Train samples: {len(train_dataset)}, "
          f"Val samples: {len(val_dataset)}")

    model_config = config.get('model', {})
    print("Creating model...")
    model = DRNLSE(
        in_channels=model_config.get('in_channels', 1),
        feature_channels=model_config.get('feature_channels', 8),
    ).to(device)

    param_counts = model.get_parameter_count()
    print("Model parameters:")
    for name, count in param_counts.items():
        print(f"  {name}: {count:.2f}M")

    criterion = create_loss(config)
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config)
    trainer = Trainer(
        model=model, criterion=criterion, optimizer=optimizer,
        scheduler=scheduler, device=device, config=config)

    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)

    try:
        best_loss = trainer.run(train_loader, val_loader)
        print(f"Training finished. Best val loss: {best_loss:.4f}")
    except KeyboardInterrupt:
        print("Training interrupted by user.")

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    with open(os.path.join(args.checkpoint_dir, 'train_config.json'), 'w',
              encoding='utf-8') as f:
        json.dump(config, f, indent=2, default=str)

    print("\n[Post-train] Evaluating the best model on the test split...")
    evaluate_best_model_on_test(config, args.checkpoint_dir, device)
    print(f"Training completed. Checkpoints saved to {args.checkpoint_dir}")


if __name__ == '__main__':
    main()
