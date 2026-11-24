import argparse
import gc
import logging
from datetime import date, timedelta
import torch
from omegaconf import OmegaConf
from hydra.utils import instantiate

from oceanography_with_flowers.data.dataset import Pactcs30Dataset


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

    loss_fn = instantiate(bl_cfg.loss_fn)
    losses = []

    with torch.no_grad():
        for i in range(len(split) - 1):
            timespan = list(range(split[i], split[i + 1]))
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
            print(f"Dataset {i + 1} loaded!\n", flush=True)

            bl_loss = 0.0
            mask = ds.get_mask()
            samples = len(ds)
            log_interval = max(1, samples // 5)

            for j in range(samples):
                curr_state, label, _ = ds[j]
                pred = curr_state
                target = label[0]

                # loss is masked to stay consistent with training
                v_mask = mask.expand_as(target)
                loss = loss_fn(pred[v_mask], target[v_mask])
                bl_loss += loss.item()

                if j % log_interval == 0:
                    print(f"{100 * (j / samples):.1f}%", flush=True)

            losses.append(bl_loss / samples)

            del ds, mask
            gc.collect()
            print("", flush=True)

    print("Average Loss for Persistence Baseline:")
    print(f"Training Data:   {losses[0]:.6f}")
    print(f"Validation Data: {losses[1]:.6f}")
    print(f"Test Data:       {losses[2]:.6f}")


def rollout_baseline(baseline_path):
    """
    Find climatology baseline for the test split using the training split as reference.

    Args:
        baseline_path (str): Path to baseline config file
    """
    bl_cfg = OmegaConf.load(baseline_path)

    path = bl_cfg.path
    pred_vars = bl_cfg.pred_vars
    meta_vars = bl_cfg.meta_vars
    split = bl_cfg.split
    delta = bl_cfg.delta

    loss_fn = instantiate(bl_cfg.loss_fn)
    climatology_steps = split[1] - split[0]

    hist_timespan = list(range(split[0], split[1]))
    test_timespan = list(range(split[-2], split[-1]))

    with torch.no_grad():
        hist_ds = Pactcs30Dataset(
            path,
            "fno",
            pred_vars,
            meta_vars,
            pad=None,
            delta=delta,
            rollout=rollout,
            timespan=hist_timespan,
            latent_dim=None,
        )
        print("Historical dataset loaded!\n", flush=True)

        # Build (month, day) climatology in a single pass
        hist_start = date(hist_timespan[0], 1, 1)
        clim_sum = {}
        clim_count = {}
        hist_samples = len(hist_ds)

        for j in range(hist_samples):
            curr_state, label, _ = hist_ds[j]
            curr_date = hist_start + timedelta(days=j)
            key = (curr_date.month, curr_date.day)

            if key not in clim_sum:
                clim_sum[key] = curr_state.clone()
                clim_count[key] = 1
            else:
                clim_sum[key] += curr_state
                clim_count[key] += 1

            # Include the final rollout * delta days from label[1] so the end of
            # the last historical year is not truncated out
            if j >= hist_samples - rollout * delta:
                tail_date = hist_start + timedelta(days=j + rollout * delta)
                tail_key = (tail_date.month, tail_date.day)
                if tail_key not in clim_sum:
                    clim_sum[tail_key] = label[1].clone()
                    clim_count[tail_key] = 1
                else:
                    clim_sum[tail_key] += label[1]
                    clim_count[tail_key] += 1

        climatology = {k: clim_sum[k] / clim_count[k] for k in clim_sum}

        del hist_ds, clim_sum, clim_count
        gc.collect()

        test_ds = Pactcs30Dataset(
            path,
            "fno",
            pred_vars,
            meta_vars,
            pad=None,
            delta=delta,
            rollout=rollout,
            timespan=test_timespan,
            latent_dim=None,
        )
        print("Test dataset loaded!\n", flush=True)

        mask = test_ds.get_mask()
        samples = len(test_ds)
        log_interval = max(1, samples // 5)
        test_start = date(test_timespan[0], 1, 1)
        total_loss = 0.0

        for j in range(samples):
            _, label, _ = test_ds[j]
            target = label[1]

            target_date = test_start + timedelta(days=j + rollout * delta)
            key = (target_date.month, target_date.day)
            if key not in climatology and key == (2, 29):
                key = (2, 28)

            pred = climatology[key]

            # loss is masked to stay consistent with training
            v_mask = mask.expand_as(target)
            loss = loss_fn(pred[v_mask], target[v_mask])
            total_loss += loss.item()

            if j % log_interval == 0:
                print(f"{100 * (j / samples):.1f}%", flush=True)

        total_loss /= samples

    print(f"Average Loss for Climatology Baseline ({climatology_steps} years):")
    print(f"Test Data:       {total_loss:.6f}")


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