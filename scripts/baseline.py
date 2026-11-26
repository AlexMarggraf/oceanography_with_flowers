import argparse
import logging
from datetime import date, timedelta
import torch
from torch import nn
from omegaconf import OmegaConf

from oceanography_with_flowers.data.dataset import Pactcs30Dataset


class NRMSE(nn.Module):
    def __init__(self, reduce_dims=-1, eps=1.0e-6):
        super().__init__()
        self.reduce_dims = reduce_dims
        self.eps = eps
        self.name = "nrmse"

    def get_name(self):
        return self.name

    def forward(self, pred, label):
        y_max = torch.amax(label, self.reduce_dims)
        y_min = torch.amin(label, self.reduce_dims)

        mse = torch.mean((pred - label) ** 2, dim=self.reduce_dims)
        rmse = torch.sqrt(mse)
        nrmse = rmse / (y_max - y_min + self.eps)

        return torch.mean(nrmse)


class VRMSE(nn.Module):
    def __init__(self, reduce_dims=-1, eps=1.0e-6):
        super().__init__()
        self.reduce_dims = reduce_dims
        self.eps = eps
        self.name = "vrmse"

    def get_name(self):
        return self.name

    def forward(self, pred, label):
        var = torch.var(label, dim=self.reduce_dims, unbiased=False)

        mse = torch.mean((pred - label) ** 2, dim=self.reduce_dims)
        vrmse = torch.sqrt(mse / (var + self.eps))

        return torch.mean(vrmse)


def one_step_baseline(baseline_path):
    """
    Find persistence baseline for any train/val/test split.

    Args:
        baseline_path (str): Path to baseline config file
    """
    bl_cfg = OmegaConf.load(baseline_path)

    path = bl_cfg.path
    pred_vars = bl_cfg.pred_vars
    meta_vars = bl_cfg.meta_vars
    split = bl_cfg.split
    delta = bl_cfg.delta

    loss_fns = [NRMSE(), VRMSE()]
    losses = {fn.get_name(): 0.0 for fn in loss_fns}

    with torch.no_grad():
        timespan = list(range(split[0], split[1]))
        ds = Pactcs30Dataset(
            path,
            "fno",
            pred_vars,
            meta_vars,
            pad=None,
            delta=delta,
            timespan=timespan,
            latent_dim=None,
        )
        logging.info("Loaded dataset!")

        mask = ds.get_mask()
        samples = len(ds)
        log_interval = max(1, samples // 5)

        for j in range(samples):
            curr_state, label, _ = ds[j]
            pred_valid = curr_state[:, mask]
            target_valid = label[0][:, mask]

            for loss_fn in loss_fns:
                losses[loss_fn.get_name()] += loss_fn(pred_valid, target_valid).item()

            if j % log_interval == 0:
                logging.info(f"{100 * (j / samples):.1f}%")

        for name in losses:
            losses[name] /= samples

    for name, value in losses.items():
        logging.info(f"Persistence {name} for dataset: {value:.6f}")


def rollout_baseline(baseline_path):
    """
    Find climatology baseline for the test split using the training split as reference.
    All years are loaded and normalized together.

    Args:
        baseline_path (str): Path to baseline config file
    """
    bl_cfg = OmegaConf.load(baseline_path)

    path = bl_cfg.path
    pred_vars = bl_cfg.pred_vars
    meta_vars = bl_cfg.meta_vars
    split = bl_cfg.split
    delta = bl_cfg.delta
    rollout = bl_cfg.rollout

    if len(split) < 3:
        raise ValueError(f"rollout_baseline requires at least 3 years in split, got {list(split)}")

    loss_fns = [NRMSE(), VRMSE()]
    losses = {fn.get_name(): 0.0 for fn in loss_fns}
    all_timespan = list(range(split[0], split[-1]))

    with torch.no_grad():
        ds = Pactcs30Dataset(
            path,
            "fno",
            pred_vars,
            meta_vars,
            pad=None,
            delta=delta,
            rollout=rollout,
            timespan=all_timespan,
            latent_dim=None,
        )
        logging.info("Dataset loaded!")

        start_date = date(split[0], 1, 1)
        hist_end_idx = (date(split[1], 1, 1) - start_date).days
        test_start_idx = (date(split[-2], 1, 1) - start_date).days

        # Build (month, day) climatology from historical years
        clim_sum = {}
        clim_count = {}
        for j in range(hist_end_idx):
            curr_date = start_date + timedelta(days=j)
            key = (curr_date.month, curr_date.day)
            if key not in clim_sum:
                clim_sum[key] = ds.data[j].clone()
                clim_count[key] = 1
            else:
                clim_sum[key] += ds.data[j]
                clim_count[key] += 1

        climatology = {k: clim_sum[k] / clim_count[k] for k in clim_sum}

        # Evaluate climatology on rollout targets in test years
        mask = ds.get_mask()
        target_start = test_start_idx + rollout * delta
        samples = ds.len - target_start

        for j in range(target_start, ds.len):
            target_date = start_date + timedelta(days=j)
            key = (target_date.month, target_date.day)
            if key not in climatology and key == (2, 29):
                key = (2, 28)

            pred_valid = climatology[key][:, mask]
            target_valid = ds.data[j][:, mask]

            for loss_fn in loss_fns:
                losses[loss_fn.get_name()] += loss_fn(pred_valid, target_valid).item()

        for name in losses:
            losses[name] /= samples

    for name, value in losses.items():
        logging.info(f"Climatology baseline {name} ({split[1] - split[0]} years): {value:.6f}")

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Create baseline for train/val/test split")
    parser.add_argument(
        "--baseline-path",
        type=str,
        required=True,
        help="Path to baseline config file",
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        help="one_step: persistence baseline\nrollout: climatology baseline",
    )
    args = parser.parse_args()

    match args.mode:
        case "one_step":
            one_step_baseline(args.baseline_path)
        case "rollout":
            rollout_baseline(args.baseline_path)
        case _:
            logging.error(f"mode {args.mode} did not match anything.")