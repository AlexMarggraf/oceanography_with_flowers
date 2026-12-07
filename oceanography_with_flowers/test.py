import math
import csv
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
import logging
import neuralop
import torch
from torch import nn
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from hydra.utils import instantiate
from pathlib import Path
from einops import rearrange

from oceanography_with_flowers.model import (
    Pactcs30FNO,
    Flower,
    CNUnet,
    ScOT,
    GAOT
)

from oceanography_with_flowers.data.dataset import Pactcs30Dataset
from oceanography_with_flowers.trainer import Pactcs30Trainer
from oceanography_with_flowers.gaot_config import ModelConfig
from oceanography_with_flowers.utils import (
    RealTimeStreamHandler,
    NRMSE,
    VRMSE
)

class Tester:
    def __init__(
        self,
        model,
        model_name,
        dl,
        loss_fns,
        device,
        rollout,
        sample_days,
        img_path,
        gaot=False,
        min_lat=-30.0
    ):
        self.model = model
        self.model_name = model_name
        self.dl = dl
        self.mask = dl.dataset.get_mask().squeeze()

        if min_lat is not None:
            lat_min = float(dl.dataset.lat_min)
            lat_max = float(dl.dataset.lat_max)
            lat = ((torch.from_numpy(dl.dataset.lat_rho.values) + 1.0) / 2.0) * (lat_max - lat_min) + lat_min
            if gaot:
                lat = lat.flatten()
            self.mask = self.mask & (lat >= min_lat)
            
        self.loss_fns = loss_fns
        self.device = device
        self.rollout = rollout
        self.sample_days = sample_days
        self.img_path = img_path
        self.gaot = gaot
        self.first_pass = True

        if gaot:
            self.latent_grid = dl.dataset.get_latent_grid().to(device, non_blocking=True)
            self.real_grid = dl.dataset.get_real_grid().to(device, non_blocking=True)

        if model_name == "flower":
            quiver_layer = model.encoder_blocks[0].shift_layer.self_warp
            self.captured_warps = {}

            def quiver_hook(module, inputs, output):
                flow = rearrange(
                    output.detach().cpu(),
                    "B (heads dir) H W -> B heads H W dir",
                    heads=quiver_layer.num_heads,
                    dir=quiver_layer.n_spatial_dims,
                )

                self.captured_warps["quiver_flow"] = flow
                self.captured_warps["base_grid"] = quiver_layer.base_grid.detach().cpu()

            self.quiver_handle = quiver_layer.flow_head.register_forward_hook(quiver_hook)

    def test_model(self):
        samples = len(self.dl)
        total_loss = dict()
        step_loss = dict()
        rollout_loss = dict()

        for loss in self.loss_fns:
            name = loss.get_name()

            total_loss[name] = []
            step_loss[name] = []
            rollout_loss[name] = []

        sample_dict = dict()

        for day in self.sample_days:
            # batch where the idx is in and the actual idx relative to the batch
            sample_dict[math.floor(day / self.dl.batch_size)] = day % self.dl.batch_size

        one_step_pred = []
        one_step_label = []
        rollout_pred = []
        rollout_label = []

        self.model.eval()

        with torch.no_grad():
            for i, (curr_state, label, metadata) in enumerate(self.dl):
                curr_state = curr_state.to(self.device, non_blocking=True)
                label = label.to(self.device, non_blocking=True)
                metadata = metadata.to(self.device, non_blocking=True)

                # one-step prediction
                if self.gaot:
                    curr_state = torch.cat([curr_state, metadata[:, 0]], dim=-1)
                    curr_state = self.model(self.latent_grid, self.real_grid, curr_state)

                    # mask actual values since loss can't be masked
                    # also transpose such that shape is [B, C, N]
                    pred_valid = curr_state[:, self.mask, :10].transpose(1, 2)
                    label_valid = label[:, 0][:, self.mask, :10].transpose(1, 2)
                else:
                    curr_state = torch.cat([curr_state, metadata[:, 0]], dim=1)
                    curr_state = self.model(curr_state)
                    
                    # mask actual values since loss can't be masked
                    # shape is [B, C, N] afterwards
                    pred_valid = curr_state[:, :10, self.mask]
                    label_valid = label[:, 0][:, :10, self.mask]
                    
                if self.first_pass and self.model_name == "flower":
                    self.quiver_handle.remove()
                    self.first_pass = False

                for loss_fn in self.loss_fns:
                    loss = loss_fn(pred_valid, label_valid)

                    name = loss_fn.get_name()
                    total_loss[name].append(loss.item())
                    step_loss[name].append(loss.item())

                if i in sample_dict.keys():
                    if self.gaot:
                        # B N C / B L N C
                        one_step_pred.append(curr_state[sample_dict[i], :, :10].clone().detach().cpu())
                        one_step_label.append(label[sample_dict[i], 0, :, :10].clone().detach().cpu())
                    else:
                        # B C H W / B L C H W
                        one_step_pred.append(curr_state[sample_dict[i], :10].clone().detach().cpu())
                        one_step_label.append(label[sample_dict[i], 0, :10].clone().detach().cpu())

                for j in range(1, self.rollout):
                    if self.gaot:
                        curr_state = torch.cat([curr_state, metadata[:, j]], dim=-1)
                        curr_state = self.model(self.latent_grid, self.real_grid, curr_state)
                    else:
                        curr_state = torch.cat([curr_state, metadata[:, j]], dim=1)
                        curr_state = self.model(curr_state)

                if self.gaot:
                    # mask actual values since loss can't be masked
                    # also transpose such that shape is [B, C, N]
                    pred_valid = curr_state[:, self.mask, :10].transpose(1, 2)
                    label_valid = label[:, 1][:, self.mask, :10].transpose(1, 2)
                else:
                    # mask actual values since loss can't be masked
                    # shape is [B, C, N] afterwards
                    pred_valid = curr_state[:, :10, self.mask]
                    label_valid = label[:, 1][:, :10, self.mask]

                for loss_fn in self.loss_fns:
                    loss = loss_fn(pred_valid, label_valid)
                    
                    name = loss_fn.get_name()
                    total_loss[name][-1] += loss.item()
                    rollout_loss[name].append(loss.item())

                if i in sample_dict.keys():
                    if self.gaot:
                        # B N C / B L N C
                        rollout_pred.append(curr_state[sample_dict[i], :, :10].clone().detach().cpu())
                        rollout_label.append(label[sample_dict[i], 1, :, :10].clone().detach().cpu())
                    else:
                        # B C H W / B L C H W
                        rollout_pred.append(curr_state[sample_dict[i], :10].clone().detach().cpu())
                        rollout_label.append(label[sample_dict[i], 1, :10].clone().detach().cpu())

            step = [self.dl.dataset.tensor_to_dataset(t) for t in one_step_pred]
            step_label = [self.dl.dataset.tensor_to_dataset(t) for t in one_step_label]

            rollout = [self.dl.dataset.tensor_to_dataset(t) for t in rollout_pred]
            rollout_label = [self.dl.dataset.tensor_to_dataset(t) for t in rollout_label]

            for (date, label, pred) in zip(self.sample_days, step_label, step):
                scales = self.dl.dataset.plot_dataset(
                    label,
                    f"{self.img_path}/day_{date}/step_label",
                    return_scales=True
                )

                self.dl.dataset.plot_dataset(
                    pred,
                    f"{self.img_path}/day_{date}/step_pred",
                    scales=scales
                )

                self.dl.dataset.plot_dataset(
                    pred,
                    f"{self.img_path}/day_{date}/step_pred_unmasked",
                    scales=scales,
                    mask_coast=False,
                    curvilinear=True
                )

                self.dl.dataset.plot_error(
                    pred,
                    label,
                    f"{self.img_path}/day_{date}/step_pred_error"
                )

            
            for (date, label, pred) in zip(self.sample_days, rollout_label, rollout):
                scales = self.dl.dataset.plot_dataset(
                    label,
                    f"{self.img_path}/day_{date}/rollout_label",
                    return_scales=True
                )

                self.dl.dataset.plot_dataset(
                    pred,
                    f"{self.img_path}/day_{date}/rollout_pred",
                    scales=scales
                )

                self.dl.dataset.plot_dataset(
                    pred,
                    f"{self.img_path}/day_{date}/rollout_pred_unmasked",
                    scales=scales,
                    mask_coast=False,
                    curvilinear=True
                )

                self.dl.dataset.plot_error(
                    pred,
                    label,
                    f"{self.img_path}/day_{date}/rollout_pred_error"
                )

        if self.model_name == "flower":
            self.dl.dataset.plot_warp_fields(
                self.captured_warps["quiver_flow"],
                self.captured_warps["base_grid"],
                self.img_path,
                dataset=step_label[0]
            )
            self.dl.dataset.curlin_fit(
                self.captured_warps["quiver_flow"],
                stat_path=f"{self.img_path}/stat.txt"
            )

        return step_loss, rollout_loss, total_loss

def plot_loss(loss_data, loss_titles, img_path):
    img_path = Path(img_path)
    img_path.mkdir(parents=True, exist_ok=True)

    for title, data in zip(loss_titles, loss_data):
        items = list(data.items())
        fig, axes = plt.subplots(len(items), 1, figsize=(10, 4 * len(items)), sharex=True)
        if len(items) == 1:
            axes = [axes]

        for ax, (name, values) in zip(axes, items):
            values = np.asarray(values)
            steps = np.arange(1, len(values) + 1)

            ax.plot(steps, values)
            ax.set_ylabel("Loss Value")
            ax.set_title(f"{name}")
            ax.legend()
            ax.grid(True)

        axes[-1].set_xlabel("Batch")
        fig.suptitle("Loss Values over Time")
        fig.tight_layout()
        fig.savefig(img_path / f"{title}", dpi=300, bbox_inches="tight")
        plt.close(fig)

def main(model_path, data_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg = OmegaConf.load(model_path)
    data_cfg = OmegaConf.load(data_path)
    logging.info(f"device: {device}")
    logging.info(f"model config:\n{OmegaConf.to_yaml(model_cfg)}")
    logging.info(f"data config:\n{OmegaConf.to_yaml(data_cfg)}")
    
    mode = model_cfg.mode
    
    match mode:
        case "ocean":
            forcing_vars = None
        case "get":
            forcing_vars = data_cfg.forcing_vars
        case _:
            raise ValueError(f"Unknown mode: {mode}")

    path = data_cfg.path
    weight_path = data_cfg.weight_path
    test_path = data_cfg.test_path
    filetype = data_cfg.filetype
    meta_vars = data_cfg.meta_vars
    pred_vars = data_cfg.pred_vars
    split = data_cfg.split
    sample_days = data_cfg.sample_days
    delta = data_cfg.delta
    rollout = data_cfg.rollout
    width = data_cfg.width
    height = data_cfg.height

    project_name = model_cfg.project_name
    model_name = model_cfg.model_name
    run_id = model_cfg.run_id
    batch_size = model_cfg.batch_size

    img_path = f"{test_path}/{model_name}/{run_id}"
    weight_path = Path(f"{weight_path}/{model_name}/run_{run_id}")
    loss_fns = [instantiate(data_cfg.nrmse), instantiate(data_cfg.vrmse)]

    pad = None
    gaot = False
    latent_dim = None

    match model_name:
        case "flower" | "scot":
            pad_x = model_cfg.pad_x
            pad_y = model_cfg.pad_y
            model = instantiate(model_cfg.model, spatial_resolution=(width + 2*pad_x, height + 2*pad_y)).to(device)
            pad = (pad_x, pad_y)
        case "cnunet" :
            pad_x = model_cfg.pad_x
            pad_y = model_cfg.pad_y
            model = instantiate(model_cfg.model).to(device)
            pad = (pad_x, pad_y)
        case "gaot":
            # adhering to build pipeline of original GAOT code
            default = OmegaConf.structured(ModelConfig)
            merged = OmegaConf.merge(default, model_cfg.model)
            config = OmegaConf.to_object(merged)

            model = GAOT(config=config).to(device)
            gaot = True
            latent_dim = (model_cfg.model.latent_tokens_size[0], model_cfg.model.latent_tokens_size[1])
        case _:
            model = instantiate(model_cfg.model).to(device)

    with torch.serialization.safe_globals([torch._C._nn.gelu, neuralop.layers.spectral_convolution.SpectralConv]):
        state_dict = torch.load(weight_path / "best_ft_loss.pt", map_location=device, weights_only=True)
        state_dict.pop("_metadata", None)
        model.load_state_dict(state_dict)
    
    total_params = sum(p.numel() for p in model.parameters())
    # Uncomment if you want to see the model architecture, output can be very long
    # logging.info(f"model architecture:\n{model}")
    logging.info(f"total parameters: {total_params:,}")

    timespan = [year for year in range(split[0], split[1])]
    logging.info(f"timespan for dataloader: {timespan}")

    with open(weight_path / "mean.csv", "r", newline="", encoding="utf-8") as f:
        mean = {k: float(v) for k, v in next(csv.DictReader(f)).items()}

    with open(weight_path / "std.csv", "r", newline="", encoding="utf-8") as f:
        std = {k: float(v) for k, v in next(csv.DictReader(f)).items()}
    
    stat_vars = (mean, std)

    dl = DataLoader(
        Pactcs30Dataset(
            path,
            model_name,
            pred_vars,
            meta_vars,
            pad,
            forcing_vars=forcing_vars,
            stat_vars=stat_vars,
            delta=delta,
            rollout=rollout,
            timespan=timespan,
            filetype=filetype,
            latent_dim=latent_dim
        ),
        batch_size=batch_size,
        shuffle=False
    )

    tester = Tester(
        model,
        model_name,
        dl,
        loss_fns,
        device,
        rollout,
        sample_days,
        img_path,
        gaot=gaot
    )

    step_loss, rollout_loss, total_loss = tester.test_model()

    loss_data = [step_loss, rollout_loss, total_loss]
    titles = ["step_loss", "rollout_loss", "total_loss"]

    loss_str = ""

    for (title, data) in zip(titles, loss_data):
        loss_str += f"{title}:\n"

        for (name, values) in data.items():
            loss_str += f"{name}: {sum(values) / len(values)}\n"
        
        loss_str += "\n"
        
    with open(f"{img_path}/loss.txt", "w", encoding="utf-8") as f:
        f.write(loss_str)
    
    plot_loss(loss_data, titles, img_path)

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            RealTimeStreamHandler()
        ]
    )

    parser = argparse.ArgumentParser(description="Test models on pactcs30 data")
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to model config file",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        required=True,
        help="Path to data config file",
    )

    args = parser.parse_args()
    main(args.model_path, args.data_path)