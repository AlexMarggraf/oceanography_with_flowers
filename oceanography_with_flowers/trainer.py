import math
import csv
import shutil
import logging
import torch
import wandb
import neuralop
from pathlib import Path

class Pactcs30Trainer:
    """
    A trainer for the pactcs30 dataset which trains and validates the data.
    The trainer optimizes for both one-step and rollout prediction.
    Images are stored in ./img

    Args:
        model (nn.Module): Model used for training
        model_name (str): Name of the model
        dls ([Dataloader]): Training and Validation dataloaders
        loss_fn (Callable): Loss function to be used in training and validation
        optimizer (torch.optim.Optimizer): Optimizer used during training
        scheduler (torch.optim.lr_scheduler.LRScheduler): Scheduler used during training
        epochs (int): Epochs
        device (torch.device): The device used for training
        rollout (int): How many rollout steps to do
        gaot (bool): Whether the GAOT model is used
    """

    def __init__(
        self, 
        model, 
        model_name,
        dls,
        loss_fn, 
        optimizer, 
        scheduler, 
        epochs,
        device, 
        rollout,
        gaot=False
    ):
        self.model = model
        self.model_name = model_name
        self.dls = dls
        self.mask = dls[0].dataset.get_mask()
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.epochs = epochs
        self.device = device
        self.rollout = rollout
        self.gaot=gaot
        self.first_pass = True

        if gaot:
            self.latent_grid = dls[0].dataset.get_latent_grid().to(device, non_blocking=True)
            self.real_grid = dls[0].dataset.get_real_grid().to(device, non_blocking=True)

    def train_model(self, do_rollout, joint_loss=False):
        # total_loss = 0
        step_loss = 0
        rollout_loss = 0
        no_batches = len(self.dls[0])

        self.model.train()

        for i, (curr_state, label, metadata) in enumerate(self.dls[0]):
            curr_state = curr_state.to(self.device, non_blocking=True)
            label = label.to(self.device, non_blocking=True)
            metadata = metadata.to(self.device, non_blocking=True)

            step_grad = (not do_rollout) or joint_loss
            with torch.set_grad_enabled(step_grad):
                # One step prediction
                if self.gaot:
                    curr_state = torch.cat([curr_state, metadata[:, 0]], dim=-1)
                    curr_state = self.model(self.latent_grid, self.real_grid, curr_state)
                    mask = self.mask.view(1, -1, 1).expand_as(label[:, 0])
                else:
                    curr_state = torch.cat([curr_state, metadata[:, 0]], dim=1)
                    curr_state = self.model(curr_state)
                    mask = self.mask.expand_as(label[:, 0])

                loss = self.loss_fn(curr_state[mask], label[:, 0][mask])

                step_loss += loss.item()

                """ if do_rollout:
                    total_loss += loss.item() """

                if step_grad:
                    loss.backward()

            if self.first_pass:
                if self.gaot:
                    logging.info(f"latent grid shape: {self.latent_grid.shape}")
                    logging.info(f"real grid shape: {self.real_grid.shape}")

                logging.info(f"state shape: {curr_state.shape}")
                logging.info(f"label shape: {label.shape}")
                logging.info(f"metadata shape: {metadata.shape}")
                
                self.first_pass = False

            if do_rollout:
                # rollout prediction
                curr_state = curr_state.detach()
                if self.gaot:
                    curr_state = torch.cat([curr_state, metadata[:, -1]], dim=-1)
                    curr_state = self.model(self.latent_grid, self.real_grid, curr_state)
                else:
                    curr_state = torch.cat([curr_state, metadata[:, -1]], dim=1)
                    curr_state = self.model(curr_state)

                loss = self.loss_fn(curr_state[mask], label[:, 1][mask])

                #total_loss += loss.item()
                rollout_loss += loss.item()
                
                loss.backward()

            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.scheduler.step()

        step_loss /= no_batches
        rollout_loss /= no_batches
        #total_loss /= no_batches

        return step_loss, rollout_loss #, total_loss
    
    def validate_model(self, best_loss, img_path=None):
        total_loss = 0
        step_loss = 0
        rollout_loss = 0
        no_batches = len(self.dls[1])

        self.model.eval()

        with torch.no_grad():
            for (curr_state, label, metadata) in self.dls[1]:
                curr_state = curr_state.to(self.device, non_blocking=True)
                label = label.to(self.device, non_blocking=True)
                metadata = metadata.to(self.device, non_blocking=True)

                # one-step prediction
                if self.gaot:
                    curr_state = torch.cat([curr_state, metadata[:, 0]], dim=-1)
                    curr_state = self.model(self.latent_grid, self.real_grid, curr_state)
                    mask = self.mask.view(1, -1, 1).expand_as(label[:, 0, :, :10])
                    loss = self.loss_fn(curr_state[:, :, :10][mask], label[:, 0, :, :10][mask])
                else:
                    curr_state = torch.cat([curr_state, metadata[:, 0]], dim=1)
                    curr_state = self.model(curr_state)
                    mask = self.mask.expand_as(label[:, 0, :10])
                    loss = self.loss_fn(curr_state[:, :10][mask], label[:, 0, :10][mask])

                total_loss += loss.item()
                step_loss += loss.item()

                # rollout prediction
                for i in range(1, self.dls[1].dataset.rollout):
                    if self.gaot:
                        curr_state = torch.cat([curr_state, metadata[:, i]], dim=-1)
                        curr_state = self.model(self.latent_grid, self.real_grid, curr_state)
                    else:
                        curr_state = torch.cat([curr_state, metadata[:, i]], dim=1)
                        curr_state = self.model(curr_state)

                if self.gaot:
                    loss = self.loss_fn(curr_state[:, :, :10][mask], label[:, 1, :, :10][mask])
                else:
                    loss = self.loss_fn(curr_state[:, :10][mask], label[:, 1, :10][mask])

                total_loss += loss.item()
                rollout_loss += loss.item()

            step_loss /= no_batches
            rollout_loss /= no_batches
            total_loss /= no_batches

            """ # this is only for plotting the predictions for the best validation loss
            if total_loss < best_loss:
                curr_state, label, metadata = next(iter(self.dls[1]))
                curr_state = curr_state.to(self.device, non_blocking=True)
                label = label.to(self.device, non_blocking=True)
                metadata = metadata.to(self.device, non_blocking=True)

                # one-step prediction
                if self.gaot:
                    curr_state = torch.cat([curr_state, metadata[:, 0]], dim=-1)
                    step = self.model(self.latent_grid, self.real_grid, curr_state)
                    mask = self.mask.view(1, -1, 1).expand_as(label[:, 0])
                else:
                    curr_state = torch.cat([curr_state, metadata[:, 0]], dim=1)
                    step = self.model(curr_state)
                    mask = self.mask.expand_as(label[:, 0])

                rollout = step.clone()

                # rollout prediction
                for i in range(1, self.dls[1].dataset.rollout):
                    if self.gaot:
                        rollout = torch.cat([rollout, metadata[:, i]], dim=-1)
                        rollout = self.model(self.latent_grid, self.real_grid, rollout)
                    else:
                        rollout = torch.cat([rollout, metadata[:, i]], dim=1)
                        rollout = self.model(rollout)

                step = self.dls[1].dataset.tensor_to_dataset(step[0].detach().cpu())
                step_label = self.dls[1].dataset.tensor_to_dataset(label[0, 0].detach().cpu())

                rollout = self.dls[1].dataset.tensor_to_dataset(rollout[0].detach().cpu())
                rollout_label = self.dls[1].dataset.tensor_to_dataset(label[0, 1].detach().cpu())

                step_scales = self.dls[1].dataset.plot_dataset(
                    step_label,
                    f"{img_path}/step_label",
                    return_scales=True
                )

                self.dls[1].dataset.plot_dataset(
                    step,
                    f"{img_path}/step_pred",
                    scales=step_scales
                )

                rollout_scales = self.dls[1].dataset.plot_dataset(
                    rollout_label, 
                    f"{img_path}/rollout_label", 
                    return_scales=True
                )

                self.dls[1].dataset.plot_dataset(
                    rollout, 
                    f"{img_path}/rollout_pred", 
                    scales=rollout_scales
                ) """

        return step_loss, rollout_loss, total_loss

    def train(self, project_name, config, weight_path, wandb_path):
        """
        Train and validate the model, as well as log loss using weights and biases.

        Args:
            project_name (str): Name of the weights and biases project
            config (dict()): Config used for weights and biases
            weight_path (str): Path to folder where weights are stored
            wandb_path (str): Path to folder where weights and biases data is stored
        """

        run = wandb.init(
            project=project_name,
            config=config,
            dir=wandb_path,
            reinit=True
        )
        weight_path = Path(f"{weight_path}/{self.model_name}/run_{run.id}")
        weight_path.mkdir(parents=True, exist_ok=True)

        stat_vars = self.dls[0].dataset.get_stat()

        with open(weight_path / "mean.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, stat_vars[0].keys())
                writer.writeheader()
                writer.writerow(stat_vars[0])
            
        with open(weight_path / "std.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, stat_vars[1].keys())
            writer.writeheader()
            writer.writerow(stat_vars[1])

        best_loss = float("inf")
        best_tot_loss = 0.0
        rollout_start = math.floor(self.epochs * 0.9)
        
        for epoch in range(self.epochs):
            do_rollout = True if (epoch + 1) > rollout_start else False

            step_loss, rollout_loss = self.train_model(do_rollout) 
            step_val, rollout_val, total_val = self.validate_model(best_loss, img_path=f"{wandb_path}/img/{self.model_name}/{run.id}")

            if epoch == 0:
                if torch.cuda.is_available():
                    max_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    logging.info(f"max GPU memory allocated: {max_mem_gb:.2f} GB")
                
            wandb.log({
                "step_loss": step_loss,
                "rollout_loss": rollout_loss,
                #"total_loss": total_loss,
                "step_val": step_val,
                "rollout_val": rollout_val,
                "total_val": total_val
            })

            if (epoch + 1) <= rollout_start:
                cmp_val = step_val
            else:
                cmp_val = total_val

            if cmp_val < best_loss:
                best_loss = cmp_val
                best_tot_loss = total_val
                torch.save(self.model.state_dict(), weight_path / "best_loss.pt")
            
            if (epoch + 1) == rollout_start:
                shutil.copy2(weight_path / "best_loss.pt", weight_path / "best_step_loss.pt")
                with torch.serialization.safe_globals([torch._C._nn.gelu, neuralop.layers.spectral_convolution.SpectralConv]):
                    state_dict = torch.load(weight_path / "best_loss.pt", map_location=self.device, weights_only=True)
                    state_dict.pop("_metadata", None)
                    self.model.load_state_dict(state_dict)

                best_loss = best_tot_loss

                with open(weight_path / "best_loss.txt", "w", encoding="utf-8") as f:
                    f.write(f"{best_loss}\n")
            

        wandb.finish()
