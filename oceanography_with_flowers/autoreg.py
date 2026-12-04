class AutoregFinetuner:
    def __init__(
        self,
        model,
        model_name,
        dls,
        loss_fn,
        optimizer,
        epochs,
        device,
        rollout,
        step_limit=12,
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
        self.step_limit = step_limit
        self.gaot=gaot
        self.first_pass = True
    
    if gaot:
        self.latent_grid = dls[0].dataset.get_latent_grid().to(device, non_blocking=True)
        self.real_grid = dls[0].dataset.get_real_grid().to(device, non_blocking=True)

    def train_ft(self):
        rollout_loss = 0
        no_batches = len(self.dls[0])

        self.model.train()

        for (curr_state, label, metadata) in self.dls[0]:
            curr_state = curr_state.to(self.device, non_blocking=True)
            label = label.to(self.device, non_blocking=True)
            metadata = metadata.to(self.device, non_blocking=True)

            for i in range(self.dls[0].dataset.rollout):
                if self.gaot:
                    curr_state = torch.cat([curr_state, metadata[:, i]], dim=-1)
                    curr_state = self.model(self.latent_grid, self.real_grid, curr_state)
                else:
                    curr_state = torch.cat([curr_state, metadata[:, i]], dim=1)
                    curr_state = self.model(curr_state)

            loss = self.loss_fn(curr_state[mask], label[mask])
            rollout_loss += loss.item()
            loss.backward()

            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        
        return rollout_loss / no_batches
    
    def validate_ft(self):
        rollout_loss = 0
        no_batches = len(self.dls[0])

        self.model.eval()

        with torch.no_grad():
            for (curr_state, label, metadata) in self.dls[0]:
                curr_state = curr_state.to(self.device, non_blocking=True)
                label = label.to(self.device, non_blocking=True)
                metadata = metadata.to(self.device, non_blocking=True)

                for i in range(self.dls[0].dataset.rollout):
                    if self.gaot:
                        curr_state = torch.cat([curr_state, metadata[:, i]], dim=-1)
                        curr_state = self.model(self.latent_grid, self.real_grid, curr_state)
                    else:
                        curr_state = torch.cat([curr_state, metadata[:, i]], dim=1)
                        curr_state = self.model(curr_state)

                loss = self.loss_fn(curr_state[mask], label[mask])
                rollout_loss += loss.item()
        
        return rollout_loss / no_batches

    def fintetune(self, weight_path, best_loss):
        batch_size = self.dls[0].batchsize

        while batch_size > 0 and self.rollout <= 12:
            logging.info(f"Batch size and autoregressive steps: {batch_size} / {self.rollout}")

            for epoch in range(self.epchs):
                rollout_loss = self.train_ft()
                rollout_val = self.validate_ft()

            batch_size = math.floor(batch_size / 2)
            self.rollout += 1

            self.dls[0].dataset.rollout = self.rollout
            self.dls[1].dataset.rollout = self.rollout

            self.dls[0].batchsize = batch_size
            self.dls[1].batchsize =  batch_size

            if rollout_val < best_loss:
                best_loss = rollout_val
                torch.save(self.model.state_dict(), weight_path / "best_autoreg_loss.pt")

        logging.info(f"best autoreg loss: {best_loss}")

def main(model_path, data_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg = OmegaConf.load(model_path)
    data_cfg = OmegaConf.load(data_path)
    logging.info(f"device: {device}")
    logging.info(f"model config:\n{OmegaConf.to_yaml(model_cfg)}")
    logging.info(f"data config:\n{OmegaConf.to_yaml(data_cfg)}")

    path = data_cfg.path
    weight_path = data_cfg.weight_path
    filetype = data_cfg.filetype
    forcings = data_cfg.forcings
    meta_vars = data_cfg.meta_vars
    pred_vars = data_cfg.pred_vars
    split = data_cfg.split
    delta = data_cfg.delta
    rollout = data_cfg.rollout
    width = data_cfg.width
    height = data_cfg.height

    if forcings:
        forcing_vars = data_cfg.forcing_vars
    else:
        forcing_vars = None

    project_name = model_cfg.project_name
    model_name = model_cfg.model_name
    run_id = model_cfg.run_id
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
        state_dict = torch.load(weight_path / "best_loss.pt", map_location=device, weights_only=True)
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
    dls = []

    for i, ts in enumerate(timespans):
        logging.info(f"timespan for {i+1}. dataloader: {ts}")

        ds = Pactcs30Dataset(
            path,
            model_name,
            pred_vars,
            meta_vars,
            pad,
            forcing_vars=forcing_vars,
            stat_vars=stat_vars,
            delta=delta,
            rollout=2,
            autoreg=True,
            timespan=ts,
            filetype=filetype,
            latent_dim=latent_dim,
        )

        dls.append(
            DataLoader(
                ds,
                batch_size=math.floor(batch_size / 2), 
                shuffle=(i==0) # shuffle only training dataloader but not validation dataloader
            )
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