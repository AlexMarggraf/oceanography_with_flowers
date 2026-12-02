import math
import argparse
import logging
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import (
    LinearLR,
    CosineAnnealingLR,
    SequentialLR
)
from omegaconf import OmegaConf
from hydra.utils import instantiate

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
from oceanography_with_flowers.utils import RealTimeStreamHandler

def main(model_path, data_path):
    """
    Build model from config file, load metadata from config file, and extrapolate batch size memory usage.
    Fully modular, config file dictates hyperparameters and what model will be used in training.

    Args:
        model_path (str): Path to model config file
        data_path (str): Path to data config file
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg = OmegaConf.load(model_path)
    data_cfg = OmegaConf.load(data_path)
    logging.info(f"device: {device}")
    logging.info(f"model config:\n{OmegaConf.to_yaml(model_cfg)}")
    logging.info(f"data config:\n{OmegaConf.to_yaml(data_cfg)}")

    path = data_cfg.path
    meta_vars = data_cfg.meta_vars
    pred_vars = data_cfg.pred_vars
    split = data_cfg.split
    delta = data_cfg.delta
    rollout = data_cfg.rollout
    width = data_cfg.width
    height = data_cfg.height

    project_name = model_cfg.project_name
    model_name = model_cfg.model_name
    batch_size = model_cfg.batch_size
    epochs = model_cfg.epochs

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

    total_params = sum(p.numel() for p in model.parameters())
    # Uncomment if you want to see the model architecture, output can be very long
    # logging.info(f"model architecture:\n{model}")
    logging.info(f"total parameters: {total_params:,}")

    loss_fn = instantiate(model_cfg.loss_fn)
    optimizer = instantiate(model_cfg.optimizer, params=model.parameters())

    batch_sizes = [int(batch_size / 2), batch_size]

    timespan = list(range(split[0], split[1]))
    logging.info(f"timespan for dataloader: {timespan}")

    ds = Pactcs30Dataset(
        path,
        model_name,
        pred_vars,
        meta_vars,
        pad,
        delta=delta,
        rollout=2,
        timespan=timespan,
        latent_dim=latent_dim
    )
    dls = []
    
    for bs in batch_sizes:
        dls.append(
            DataLoader(
                ds, 
                batch_size=bs, 
                shuffle=False
            )
        )

    max_mem = [0, 0]

    for i, dl in enumerate(dls):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model.train()

        mask = dl.dataset.get_mask()

        if model_name == "gaot":
            real_grid = dl.dataset.get_real_grid().to(device, non_blocking=True)
            latent_grid = dl.dataset.get_latent_grid().to(device, non_blocking=True)
        
        for _ in range(epochs):
            for (curr_state, label, metadata) in dl:
                curr_state = curr_state.to(device, non_blocking=True)
                label = label.to(device, non_blocking=True)
                metadata = metadata.to(device, non_blocking=True)

                # One step prediction
                if gaot:
                    curr_state = torch.cat([curr_state, metadata[:, 0]], dim=-1)
                    curr_state = model(latent_grid, real_grid, curr_state)
                    v_mask = mask.view(1, -1, 1).expand_as(label[:, 0])
                else:
                    curr_state = torch.cat([curr_state, metadata[:, 0]], dim=1)
                    curr_state = model(curr_state)
                    v_mask = mask.expand_as(label[:, 0])

                loss = loss_fn(curr_state[v_mask], label[:, 0][v_mask])
                loss.backward()

                # rollout prediction
                curr_state = curr_state.detach()
                if gaot:
                    curr_state = torch.cat([curr_state, metadata[:, -1]], dim=-1)
                    curr_state = model(latent_grid, real_grid, curr_state)
                else:
                    curr_state = torch.cat([curr_state, metadata[:, -1]], dim=1)
                    curr_state = model(curr_state)

                loss = loss_fn(curr_state[v_mask], label[:, 1][v_mask])
                loss.backward()

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)
            
            if peak_mem > max_mem[i]:
                max_mem[i] = peak_mem
    
    sample_mem = (max_mem[1] - max_mem[0]) / (batch_sizes[1] - batch_sizes[0])
    static_mem = max_mem[0] - batch_sizes[0] * sample_mem
    max_batch_size = math.floor((141 * 0.9 - static_mem) / sample_mem)
    logging.info(f"Maximal estimated batch size for model {model_name} on h200: {max_batch_size}")
    logging.info(f"Maximal allocated memory for batch sizes {batch_sizes}: {max_mem}")
    logging.info(f"Calculated sample memory: {sample_mem}")
    logging.info(f"Calculated static memory: {static_mem}")

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            RealTimeStreamHandler()
        ]
    )

    parser = argparse.ArgumentParser(description="Extrapolate batch size memory for h200")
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
