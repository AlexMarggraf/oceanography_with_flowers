import math
import csv
import argparse
import logging
import neuralop
import torch
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from hydra.utils import instantiate
from pathlib import Path

from oceanography_with_flowers.model import (
    Pactcs30FNO,
    Flower,
    CNUnet,
    ScOT,
    GAOT
)

from oceanography_with_flowers.data.dataset import Pactcs30Dataset
from oceanography_with_flowers.gaot_config import ModelConfig
from oceanography_with_flowers.utils import RealTimeStreamHandler

class AutoregFinetuner:
    def __init__(
        self,
        model,
        train_dls,
        val_dl,
        loss_fn,
        optimizer,
        epochs,
        device,
        rollout,
        step_limit=12,
        gaot=False
    ):

        self.model = model
        self.train_dls = train_dls
        self.train_dl = None
        self.val_dl = val_dl
        self.mask = val_dl.dataset.get_mask()
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.epochs = epochs
        self.device = device
        self.rollout = rollout
        self.step_limit = step_limit
        self.gaot=gaot
        self.first_pass = True
    
        if gaot:
            self.latent_grid = val_dl.dataset.get_latent_grid().to(device, non_blocking=True)
            self.real_grid = val_dl.dataset.get_real_grid().to(device, non_blocking=True)

    def train_ft(self):
        rollout_loss = 0
        no_batches = len(self.train_dl)

        self.model.train()

        for (curr_state, label, metadata) in self.train_dl:
            curr_state = curr_state.to(self.device, non_blocking=True)
            label = label.to(self.device, non_blocking=True)
            metadata = metadata.to(self.device, non_blocking=True)

            for i in range(self.train_dl.dataset.rollout):
                if self.gaot:
                    curr_state = torch.cat([curr_state, metadata[:, i]], dim=-1)
                    curr_state = self.model(self.latent_grid, self.real_grid, curr_state)
                    mask = self.mask.view(1, -1, 1).expand_as(label[:, 1])
                else:
                    curr_state = torch.cat([curr_state, metadata[:, i]], dim=1)
                    curr_state = self.model(curr_state)
                    mask = self.mask.expand_as(label[:, 1])

            loss = self.loss_fn(curr_state[mask], label[:, 1][mask])
            rollout_loss += loss.item()
            loss.backward()

            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        
        return rollout_loss / no_batches
    
    def validate_ft(self):
        total_loss = 0
        no_batches = len(self.val_dl)

        self.model.eval()

        with torch.no_grad():
            for (curr_state, label, metadata) in self.val_dl:
                curr_state = curr_state.to(self.device, non_blocking=True)
                label = label.to(self.device, non_blocking=True)
                metadata = metadata.to(self.device, non_blocking=True)

                # one-step prediction
                if self.gaot:
                    curr_state = torch.cat([curr_state, metadata[:, 0]], dim=-1)
                    curr_state = self.model(self.latent_grid, self.real_grid, curr_state)
                    mask = self.mask.view(1, -1, 1).expand_as(label[:, 0])
                else:
                    curr_state = torch.cat([curr_state, metadata[:, 0]], dim=1)
                    curr_state = self.model(curr_state)
                    mask = self.mask.expand_as(label[:, 0])

                loss = self.loss_fn(curr_state[mask], label[:, 0][mask])
                total_loss += loss.item()

                for i in range(1, self.val_dl.dataset.rollout):
                    if self.gaot:
                        curr_state = torch.cat([curr_state, metadata[:, i]], dim=-1)
                        curr_state = self.model(self.latent_grid, self.real_grid, curr_state)
                    else:
                        curr_state = torch.cat([curr_state, metadata[:, i]], dim=1)
                        curr_state = self.model(curr_state)

                loss = self.loss_fn(curr_state[mask], label[:, 1][mask])
                total_loss += loss.item()
        
        return total_loss / no_batches

    def finetune(self, weight_path):
        best_loss = float("inf")

        for i, dl in enumerate(self.train_dls):
            self.train_dl = dl

            if i == len(self.train_dls) - 1:
                best_loss = float("inf")

            for epoch in range(self.epochs):
                rollout_loss = self.train_ft()
                total_loss = self.validate_ft()

                logging.info(f"rollout loss: {rollout_loss}")
                logging.info(f"total loss: {total_loss}")

                if i == len(self.train_dls) - 1 and total_loss < best_loss:
                    best_loss = total_loss
                    torch.save(self.model.state_dict(), weight_path / "best_ft_loss.pt")

            self.rollout += 1
            self.train_dl.dataset.update_rollout(self.rollout)

        logging.info(f"best autoreg loss: {best_loss}")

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
    filetype = data_cfg.filetype
    meta_vars = data_cfg.meta_vars
    pred_vars = data_cfg.pred_vars
    split = data_cfg.split
    delta = data_cfg.delta
    rollout = data_cfg.rollout
    step_limit = data_cfg.step_limit
    width = data_cfg.width
    height = data_cfg.height

    project_name = model_cfg.project_name
    model_name = model_cfg.model_name
    run_id = model_cfg.run_id
    epochs = model_cfg.epochs
    batch_size = model_cfg.batch_size

    weight_path = Path(f"{weight_path}/{model_name}/run_{run_id}")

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
        state_dict = torch.load(weight_path / "best_train_loss.pt", map_location=device, weights_only=True)
        state_dict.pop("_metadata", None)
        model.load_state_dict(state_dict)
    
    total_params = sum(p.numel() for p in model.parameters())
    logging.info(f"total parameters: {total_params:,}")

    loss_fn = instantiate(model_cfg.loss_fn)
    optimizer = instantiate(model_cfg.optimizer, params=model.parameters())

    timespans = []
    for i in range(len(split) - 1):
        timespans.append(list(range(split[i], split[i+1])))

    with open(weight_path / "mean.csv", "r", newline="", encoding="utf-8") as f:
        mean = {k: float(v) for k, v in next(csv.DictReader(f)).items()}

    with open(weight_path / "std.csv", "r", newline="", encoding="utf-8") as f:
        std = {k: float(v) for k, v in next(csv.DictReader(f)).items()}
    
    stat_vars = (mean, std)
    train_dls = []

    train_ds = Pactcs30Dataset(
            path,
            model_name,
            pred_vars,
            meta_vars,
            pad,
            forcing_vars=forcing_vars,
            stat_vars=stat_vars,
            delta=delta,
            rollout=2,
            timespan=timespans[0],
            filetype=filetype,
            latent_dim=latent_dim,
        )

    val_ds = Pactcs30Dataset(
            path,
            model_name,
            pred_vars,
            meta_vars,
            pad,
            forcing_vars=forcing_vars,
            stat_vars=stat_vars,
            delta=delta,
            rollout=rollout,
            timespan=timespans[1],
            filetype=filetype,
            latent_dim=latent_dim,
        )

    val_dl = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False
    )

    curr_rollout = 2

    while curr_rollout <= step_limit:
        curr_bs = math.floor(batch_size / curr_rollout)

        if curr_bs == 0:
            break

        train_dls.append(
            DataLoader(
                train_ds,
                batch_size=curr_bs,
                shuffle=True
            )
        )

        curr_rollout += 1

    ft = AutoregFinetuner(
        model,
        train_dls,
        val_dl,
        loss_fn,
        optimizer,
        epochs,
        device,
        2,
        step_limit,
        gaot
    )

    ft.finetune(weight_path)

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            RealTimeStreamHandler()
        ]
    )

    parser = argparse.ArgumentParser(description="Autoregressive rollout finetuning")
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