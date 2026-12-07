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
    ConstantLR,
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

from oceanography_with_flower.data.dataset import Pactcs30Dataset
from oceanography_with_flowers.trainer import Pactcs30Trainer
from oceanography_with_flowers.gaot_config import ModelConfig
from oceanography_with_flowers.utils import RealTimeStreamHandler

def main(model_path, data_path):
    """
    Build model from config file, load metadata from config file, and start training loop.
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

    mode = model_cfg.mode

    match mode:
        case "ocean":
            forcing_vars = None
        case "get":
            forcing_vars = data_cfg.forcing_vars

    path = data_cfg.path
    meta_vars = data_cfg.meta_vars
    pred_vars = data_cfg.pred_vars
    split = data_cfg.split
    weight_path = data_cfg.weight_path
    wandb_path = data_cfg.wandb_path
    filetype = data_cfg.filetype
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
            # adhereing to build pipeline of original GAOT code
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

    timespans = []
    for i in range(len(split) - 1):
        timespans.append(list(range(split[i], split[i+1])))

    dls = []
    stat_vars = None

    for i, ts in enumerate(timespans):
        logging.info(f"timespan for {i+1}. dataloader: {ts}")

        ds_rollout = 2 if i == 0 else rollout

        ds = Pactcs30Dataset(
            path,
            model_name,
            pred_vars,
            meta_vars,
            pad,
            forcing_vars=forcing_vars,
            stat_vars=stat_vars,
            delta=delta,
            rollout=ds_rollout,
            timespan=ts,
            filetype=filetype,
            latent_dim=latent_dim,
        )

        if i == 0:
            stat_vars = ds.get_stat()

        dls.append(
            DataLoader(
                ds,
                batch_size=batch_size, 
                shuffle=(i==0) # shuffle only training dataloader but not validation dataloader
            )
        )

    total_steps = len(dls[0]) * epochs
    warmup_steps = math.ceil(total_steps * 0.05) # 5% of total epochs are warmup
    finetune_steps = math.ceil(total_steps * 0.1)
    decay_steps = total_steps - warmup_steps - finetune_steps
    logging.info(f"scheduler steps: {warmup_steps} / {decay_steps}")

    warmup_scheduler = instantiate(
        model_cfg.warmup_scheduler,
        optimizer=optimizer,
        total_iters=warmup_steps
    )
    
    decay_scheduler = instantiate(
        model_cfg.decay_scheduler,
        optimizer=optimizer,
        T_max=decay_steps
    )

    ft_factor = model_cfg.decay_scheduler.eta_min / model_cfg.optimizer.lr
    id_scheduler = ConstantLR(optimizer, factor=ft_factor, total_iters=finetune_steps)

    scheduler = instantiate(
        model_cfg.scheduler,
        optimizer=optimizer,
        schedulers=[warmup_scheduler, decay_scheduler, id_scheduler],
        milestones=[warmup_steps, warmup_steps + decay_steps]
    )

    config = OmegaConf.to_container(model_cfg, resolve=True)
        
    trainer = Pactcs30Trainer(
        model,
        model_name,
        dls,
        loss_fn,
        optimizer,
        scheduler,
        epochs,
        device,
        rollout,
        gaot=gaot
    )

    trainer.train(
        project_name,
        config,
        weight_path,
        wandb_path
    )

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            RealTimeStreamHandler()
        ]
    )

    parser = argparse.ArgumentParser(description="Train and validate models on pactcs30 data")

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
