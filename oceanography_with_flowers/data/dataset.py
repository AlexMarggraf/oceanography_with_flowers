import xarray as xr
import xroms
import xcmocean
import matplotlib.pyplot as plt
import os
import numpy as np
import torch
from torch.utils.data import Dataset
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from einops import repeat, rearrange
import logging

from oceanography_with_flowers.utils import load_pactcs30

class Pactcs30Dataset(Dataset):
    """
    Dataset for the ROMS Pactcs30 20 year hindcast.

    Args:
        path (str): Path to the stored data
        model_name (str): Name of model ("fno", "flower", "cnunet", "scot", "gaot")
        pred_vars (list[str]): Ocean variables to predict
        meta_vars (list[str]): Static grid metadata variables to load
        pad (tuple[int, int] | None): Spatial padding (eta, xi) applied to the grid
        forcing_vars (list[str] | None): Optional atmospheric forcing variables
        stat_vars (tuple[dict, dict] | None): Precomputed (mean, std) dicts for normalization
        delta (int): Time step size in days for one prediction step
        rollout (int): Number of rollout steps per sample
        keep_raw (list[str]): Variables excluded from z-score normalization
        timespan (list[int]): Years to load
        depth (int): Number of depth levels
        filetype (str): Input file format ("nc" or "zarr")
        latent_dim (tuple[int, int]): Latent grid dimensions when GAOT is used
    """

    def __init__(
        self,
        path,
        model_name,
        pred_vars,
        meta_vars,
        pad,
        forcing_vars = None,
        stat_vars = None,
        delta=5,
        rollout=1,
        keep_raw=["mask_rho", "angle"],
        timespan=[2010],
        depth=1,
        filetype="nc",
        latent_dim=(64, 64)
    ):
        self.model_name = model_name
        self.pred_vars = pred_vars
        self.delta = delta
        self.rollout = rollout
        self.pad = pad
        self.grid = False if model_name == "gaot" else True
        self.latent_dim = latent_dim
        logging.info(f"delta: {delta}")
        logging.info(f"rollout: {rollout}")

        if stat_vars is None:
            self.mean = dict()
            self.std = dict()
        else:
            self.mean = stat_vars[0]
            self.std = stat_vars[1]

        if forcing_vars is None:
            data_vars = pred_vars + meta_vars
            self.use_forcings = False
        else:
            data_vars = pred_vars + meta_vars + forcing_vars
            self.use_forcings = True

        dataset = load_pactcs30(path, timespan, filetype=filetype)

        if filetype == "zarr":
            dataset = self.clean_pactcs30(dataset)

        dataset = self.normalize_pactcs30(dataset, data_vars, pad, keep_raw=keep_raw)
        logging.info(f"data variables: {list(dataset.data_vars)}")
        logging.info(f"data dimensions: {list(dataset.dims)}")
        logging.info(f"dataset shape: {dataset.dims}")
        logging.info(f"types of data arrays: {dataset.dtypes}")

        # stored for translation from tensor to dataset
        self.mask_rho = dataset["mask_rho"]
        self.eta_rho = dataset["eta_rho"]
        self.xi_rho = dataset["xi_rho"]
        self.lat_rho = dataset["lat_rho"]
        self.lon_rho = dataset["lon_rho"]

        # stored for curvilinear fit
        self.area = dataset["dA"]
        self.angle = dataset["angle"]
        self.u = dataset["u"]
        self.v = dataset["v"]

        self.len = dataset.sizes["time"]

        # store metadata and real / latent grid for gaot
        # flower, cnunet, and scot seem to prefer positional encodings,
        # fno seems to perform worse. Gaot should not get positional 
        # encodings since it creates its own ones.
        if model_name == "gaot":
            coast_mask = torch.from_numpy(dataset["mask_rho"].values).flatten()
            self.bool_coast_mask = coast_mask.bool()

            # time and data are stored separately to prevent slicing
            self.data = torch.empty((self.len, *coast_mask.shape, len(pred_vars),))
            self.time = torch.empty((self.len, *coast_mask.shape, 2))

            if self.use_forcings:
                self.forcings = torch.empty((self.len, *coast_mask.shape, len(forcing_vars),))

            h_xi = torch.from_numpy(dataset["dx"].values).flatten()
            h_eta = torch.from_numpy(dataset["dy"].values).flatten()

            angle = torch.from_numpy(dataset["angle"].values).flatten()
            area = torch.from_numpy(dataset["dA"].values).flatten()

            # no positional encodings since gaot calculates its own ones
            metadata = torch.stack(
                [
                    coast_mask,
                    angle,
                    h_xi,
                    h_eta,
                    area,
                ], dim=-1
            )
            
            self.metadata = metadata.expand(rollout, *metadata.shape)

            # latent gridpoints
            x_latent_steps = torch.linspace(-1, 1, latent_dim[0])
            y_latent_steps = torch.linspace(-1, 1, latent_dim[1])

            x_latent_grid, y_latent_grid = torch.meshgrid(x_latent_steps, y_latent_steps, indexing="ij")
            x_latent_grid = x_latent_grid.flatten()
            y_latent_grid = y_latent_grid.flatten()

            self.latent_grid = torch.stack([x_latent_grid, y_latent_grid], dim=-1)

            # real x and y grids
            x_real_grid = torch.from_numpy(dataset["lon_rho"].values).flatten()
            y_real_grid = torch.from_numpy(dataset["lat_rho"].values).flatten()

            self.real_grid = torch.stack([x_real_grid, y_real_grid], dim=-1)

            logging.info(f"latent grid shape: {self.latent_grid.shape}")
            logging.info(f"real grid shape: {self.real_grid.shape}")
        else:
            coast_mask = torch.from_numpy(dataset["mask_rho"].values)
            self.bool_coast_mask = coast_mask.bool()

            # time and data are stored separately to prevent slicing
            self.data = torch.empty((self.len, len(pred_vars), *coast_mask.shape))
            self.time = torch.empty((self.len, 2, *coast_mask.shape))

            if self.use_forcings:
                self.forcings = torch.empty((self.len, len(forcing_vars), *coast_mask.shape))

            h_xi = torch.from_numpy(dataset["dx"].values)
            h_eta = torch.from_numpy(dataset["dy"].values)

            lat = torch.from_numpy(self.lat_rho.values)
            lon = torch.from_numpy(self.lon_rho.values)
            angle = torch.from_numpy(dataset["angle"].values)
            area = torch.from_numpy(dataset["dA"].values)

            # grid Jacobian (scaling & rotation), coast_mask, area, and normalized lat/lon
            metadata = torch.stack(
                [
                    h_xi * torch.cos(angle),
                    h_xi * torch.sin(angle),
                    -h_eta * torch.sin(angle),
                    h_eta * torch.cos(angle),
                    coast_mask,
                    area,
                    lat,
                    lon,
                ]
            )

            self.metadata = metadata.expand(rollout, *metadata.shape)

        logging.info(f"bool coast mask shape: {self.bool_coast_mask.shape}")
        logging.info(f"metadata shape: {self.metadata.shape}")

        row = dataset.sizes["eta_rho"]
        col = dataset.sizes["xi_rho"]

        if not self.grid:
            self.original_dim = (row, col)

        def store_tensor(idx):
            datapoint = dataset.isel(time=idx)
            base_time = torch.full((row, col), 2*torch.pi*datapoint["time"].item())

            # sinusoidal encodings such that jan 1. is the same as dec 31.
            if self.grid:
                self.time[idx] = torch.stack(
                    [
                        torch.sin(base_time),
                        torch.cos(base_time)
                    ]
                )
            if not self.grid:
                base_time = base_time.flatten()
                self.time[idx] = torch.stack(
                    [
                        torch.sin(base_time),
                        torch.cos(base_time)
                    ], dim=-1
                )

            if idx == 0:
                logging.info(f"time encoding shape: {self.time[0].shape}")

            pred_features = []
            forcing_features = []
            
            dim = 0 if self.grid else -1

            for v in pred_vars:
                t = torch.from_numpy(datapoint[v].values)
                pred_features.append(t if self.grid else t.flatten())

            self.data[idx] = torch.stack(pred_features, dim=dim)

            if self.use_forcings:
                for v in forcing_vars:
                    t = torch.from_numpy(datapoint[v].values)
                    forcing_features.append(t if self.grid else t.flatten())

                self.forcings[idx] = torch.stack(forcing_features, dim=dim)

            if idx == 0:
                logging.info(f"First entry of dataset shape: {self.data[idx].shape}")
                
                if self.use_forcings:
                    logging.info(f"First entry of forcings shape: {self.forcings[idx].shape}")

        with ThreadPoolExecutor((os.cpu_count() or 1)) as executor:
            list(executor.map(store_tensor, [i for i in range(self.len)]))
            
    def __len__(self):
        return self.len - (self.rollout * self.delta)
        
    def __getitem__(self, idx):
        goal_idx = idx + self.delta * self.rollout

        # start point of prediction
        features = self.data[idx]

        # time encodings, targets, and optional [t, t + delta] forcings for rollout
        time_steps = torch.arange(idx, goal_idx, self.delta)
        time = torch.stack([self.time[i] for i in time_steps])
        label = torch.stack([self.data[idx + self.delta], self.data[goal_idx]])

        dim = 1 if self.grid else -1
        f_dim = 0 if self.grid else -1

        if self.use_forcings:
            f_steps = [
                torch.cat([self.forcings[i], self.forcings[i + self.delta]], dim=f_dim)
                for i in time_steps
            ]
            
            forcings = torch.stack(f_steps)
            """ forcings = torch.stack([self.forcings[i] for i in time_steps]) """
            metadata = torch.cat([forcings, self.metadata, time], dim=dim)
        else:
            metadata = torch.cat([self.metadata, time], dim=dim)
                
        return features, label, metadata

    def get_mask(self):
        return self.bool_coast_mask
    
    def get_latent_grid(self):
        return self.latent_grid
    
    def get_real_grid(self):
        return self.real_grid

    def get_stat(self):
        return self.mean, self.std

    def update_rollout(self, rollout):
        self.metadata = self.metadata[:1].expand(rollout, *self.metadata.shape[1:])
        self.rollout = rollout
            
    def clean_pactcs30(self, dataset):
        """
        Clean raw zarr pactcs30 data (time normalization, clipping, and u/v -> rho interpolation).
        Not needed for preprocessed .nc files created by scripts/lerp.py.

        Args:
            dataset (xarray.Dataset): Raw zarr dataset to clean

        Returns:
            xarray.Dataset: Cleaned dataset ready for normalize_pactcs30
        """
        # normalize time
        dataset["time"] = xr.where(
            dataset["time"].dt.is_leap_year,
            (dataset["time"].dt.dayofyear.values - 1) / 365,
            (dataset["time"].dt.dayofyear.values - 1) / 364
        )
        logging.info(f"first and last time value {dataset['time'][0].values} / {dataset['time'][-1].values}")

        # clip values below 0 to avoid plotting errors
        dataset["NO3"] = dataset["NO3"].clip(min=0)
        dataset["TOT_CHL"] = dataset["TOT_CHL"].clip(min=0)
        logging.info(f"min NO3 and TOT_CHL values: {np.nanmin(dataset['NO3'])} / {np.nanmin(dataset['TOT_CHL'])}")

        # linear interpolation to go from u to rho grid
        u_first = dataset["u"].isel(xi_u=slice(0, -1))
        u_last = dataset["u"].isel(xi_u=slice(1, None))
        u_first["xi_u"] = u_first["xi_u"] + 1

        u_rho = 0.5 * (u_first + u_last)
        u_rho = u_rho.pad(xi_u=(1, 1), mode="edge")
        u_rho = u_rho.rename({"xi_u": "xi_rho"})
        u_rho = u_rho.assign_coords(xi_rho=dataset["xi_rho"])
        dataset["u"] = u_rho
        logging.info(f"interpolated u shape: {u_rho.shape}")

        # linear interpolation to go from v to rho grid
        v_first = dataset["v"].isel(eta_v=slice(0, -1))
        v_last = dataset["v"].isel(eta_v=slice(1, None))
        v_first["eta_v"] = v_first["eta_v"] + 1

        v_rho = 0.5 * (v_first + v_last)
        v_rho = v_rho.pad(eta_v=(1, 1), mode="edge")
        v_rho = v_rho.rename({"eta_v": "eta_rho"})
        v_rho = v_rho.assign_coords(eta_rho=dataset["eta_rho"])
        dataset["v"] = v_rho
        logging.info(f"interpolated v shape: {v_rho.shape}")

        return dataset

    def normalize_pactcs30(
        self,
        dataset,
        data_vars,
        pad,
        keep_raw=["mask_rho", "angle"]
    ):
        """
        Z-score normalizes the data for training.
    
        Args:
            dataset (xarray.Dataset): Cleaned dataset to normalize
            data_vars ([str]): All variables to include from dataset
            pad ((int, int)) | None: The amount of rows / columns to pad the data to
            keep_raw ([str]): All variables that should not be normalized

        Returns:
            xarray.Dataset: Normalized data in dataset
        """
    
        var_norm = [v for v in data_vars if v not in keep_raw]
    
        # get mean and standard deviation for normalization
        if len(self.mean) == 0:
            for v in var_norm:
                self.mean[v] = np.nanmean(dataset[v])
                self.std[v] = np.nanstd(dataset[v])

        new = xr.Dataset()
    
        # select data that is needed for prediction
        for v in data_vars:
            if "s_rho" in dataset[v].dims:
                new[v] = dataset[v].squeeze("s_rho")
            else:
                new[v] = dataset[v]
        
        # normalization of all data
        for v in var_norm:
            new[v] = (new[v] - self.mean[v]) / self.std[v]

        # needed for plotting later
        lat_attrs = new["lat_rho"].attrs
        lon_attrs = new["lon_rho"].attrs

        # normalize longitude and latitude
        self.lon_min = np.min(new["lon_rho"])
        self.lon_max = np.max(new["lon_rho"])
        self.lat_min = np.min(new["lat_rho"])
        self.lat_max = np.max(new["lat_rho"])

        # mapping lat / lon onto [-1, 1]^2
        lon_normal = 2 * (new["lon_rho"] - self.lon_min) / (self.lon_max - self.lon_min) - 1
        lat_normal = 2 * (new["lat_rho"] - self.lat_min) / (self.lat_max - self.lat_min) - 1

        # Pad data if model reduces spatial dimensions during forward pass
        if pad is not None:
            x_pad, y_pad = pad

            lat_normal = lat_normal.pad(
                eta_rho=(x_pad, x_pad),
                xi_rho=(y_pad, y_pad),
                mode="constant",
                constant_values=0
            )

            lon_normal = lon_normal.pad(
                eta_rho=(x_pad, x_pad),
                xi_rho=(y_pad, y_pad),
                mode="constant",
                constant_values=0
            )

            new = new.pad(
                eta_rho=(x_pad, x_pad),
                xi_rho=(y_pad, y_pad),
                mode="constant",
                constant_values=0
            )

        new = new.assign_coords(
            lat_rho=(lat_normal.dims, lat_normal.values, lat_attrs),
            lon_rho=(lon_normal.dims, lon_normal.values, lon_attrs),
        )

        new = new.fillna(0)
        return new

    def tensor_to_dataset(self, tensor, pred_vars=None):
        """
        Turn tensor into dataset.
    
        Args:
            tensor (torch.Tensor): The tensor that will be turned into a dataset
            pred_vars ([str]): The variables that were predicted during training
    
        Returns:
            xarray.Dataset: Tensor represented as dataset
        """

        if pred_vars is None:
            pred_vars = self.pred_vars

        if not self.grid:
            # store data in grid rather than graph
            tensor = rearrange(tensor, "(w h) c -> c w h", w=self.original_dim[0], h=self.original_dim[1])
    
        tensor_data = tensor.numpy()
        data_array = []
    
        for t in tensor_data:
            data_array.append(
                xr.DataArray(
                    data=t,
                    dims=["eta_rho", "xi_rho"],
                    coords={
                        "eta_rho": self.eta_rho,
                        "xi_rho": self.xi_rho,
                    },
                )
            )

        if len(pred_vars) != len(data_array):
            logging.error(f"variable list of length {len(pred_vars)} and tensor of length {len(data_array)} cannot be combined into dataset!")

        dataset = xr.Dataset(dict(zip(pred_vars, data_array)))
        dataset["mask_rho"] = self.mask_rho
        
        for v in pred_vars:
            # reverse normalization
            dataset[v] = (dataset[v] * self.std[v]) + self.mean[v]

        lon = (self.lon_max * self.lon_rho + self.lon_max - self.lon_min * self.lon_rho + self.lon_min) / 2
        lat = (self.lat_max * self.lat_rho + self.lat_max - self.lat_min * self.lat_rho + self.lat_min) / 2

        dataset = dataset.assign_coords(
            lon_rho=lon,
            lat_rho=lat,
        )
    
        return dataset
    
    def plot_dataset(
        self,
        dataset,
        path,
        data_vars=None,
        scales=None,
        return_scales=False,
        mask_coast=True,
        curvilinear=False,
    ):
        """Plot pactcs30 dataset with consistent color scaling.

        Args:
            dataset (xarray.Dataset): Dataset to be visualized.
            path (str | Path): Where to store data.
            data_vars (list[str]): Data variables to be visualized.
            scales (dict, optional): Mapping of {var_name: (vmin, vmax)}.
                If provided, these limits override automatic scaling.
            return_scales (bool): If True, computes and returns the dictionary
                of scales used across all variables. Defaults to False.
            mask_coast (bool): If True, masks land cells using `mask_rho == 1`. Defaults to True.
            curvilinear (bool): If True, plots in `(xi_rho, eta_rho)` grid coordinates instead of lon/lat. Defaults to False.

        Returns:
            dict: {var_name: (vmin, vmax)} if return_scales is True, else None.
        """

        if data_vars is None:
            data_vars = self.pred_vars

        create_dir = Path(path)
        create_dir.mkdir(parents=True, exist_ok=True)

        if return_scales:
            used_scales = dict()

        for v in data_vars:
            fig, ax = plt.subplots(figsize=(8, 6))
            da = dataset[v]

            if mask_coast:
                da = da.where(dataset["mask_rho"] == 1)

            if self.pad is not None:
                # reverse padding if applied for forward pass
                x_pad, y_pad = self.pad
                da = da.isel(eta_rho=slice(x_pad, -x_pad), xi_rho=slice(y_pad, -y_pad))

            if scales is not None and v in scales:
                vmin, vmax = scales[v]
            else:
                # calculate vmin and vmax to keep same scales between label and prediction plots
                vmin, vmax = np.nanpercentile(da, 2), np.nanpercentile(da, 98)

            if return_scales:
                used_scales[v] = (vmin, vmax)

            if curvilinear:
                plot_kwargs = {
                        "ax": ax,
                        "x": "xi_rho",
                        "y": "eta_rho",
                        "center": False,
                        "cmap": "cmo.thermal",
                        "robust": True,
                        "vmin": vmin,
                        "vmax": vmax
                    }
            else:
                plot_kwargs = {
                    "ax": ax,
                    "x": "longitude",
                    "y": "latitude",
                    "center": False,
                    "cmap": "cmo.thermal",
                    "robust": True,
                    "vmin": vmin,
                    "vmax": vmax
                }

            da.cf.plot(**plot_kwargs)

            ax.set_title(f"{v}")
            fig.savefig(create_dir / f"{v}.png", dpi=300, bbox_inches="tight")
            plt.close(fig)

        if return_scales:
            return used_scales

    def plot_error(
        self,
        pred,
        label,
        path,
        data_vars=None,
        error_type="signed",
    ):
        """Plot spatial error between predicted and label pactcs30 datasets.

        Args:
            pred (xarray.Dataset): Predicted dataset.
            label (xarray.Dataset): Ground-truth dataset.
            path (str | Path): Directory to save the plots.
            data_vars (list[str], optional): Variables to plot. Defaults to `self.pred_vars`.
            error_type (str, optional): `"signed"` (`pred - label`) or `"abs"` (`|pred - label|`).
                Defaults to `"signed"`.
        """
        if data_vars is None:
            data_vars = self.pred_vars

        create_dir = Path(path)
        create_dir.mkdir(parents=True, exist_ok=True)

        for v in data_vars:
            fig, ax = plt.subplots(figsize=(8, 6))

            da = pred[v] - label[v]
            if error_type == "abs":
                da = np.abs(da)

            # Preserve CF metadata dropped by arithmetic
            da.attrs = label[v].attrs
            da = da.where(label["mask_rho"] == 1)

            if self.pad is not None:
                x_pad, y_pad = self.pad
                da = da.isel(eta_rho=slice(x_pad, -x_pad), xi_rho=slice(y_pad, -y_pad))

            da.cf.plot(
                ax=ax,
                x="longitude",
                y="latitude",
                center=0 if error_type == "signed" else False,
                cmap="cmo.balance" if error_type == "signed" else "cmo.amp",
                robust=True,
            )

            title_suffix = "pred - label" if error_type == "signed" else "|pred - label|"
            ax.set_title(f"{v} ({title_suffix})")
            fig.savefig(create_dir / f"{v}_error.png", dpi=300, bbox_inches="tight")
            plt.close(fig)

    def plot_warp_fields(
        self,
        flow,
        base_grid,
        img_path,
        dataset=None,
        data_vars=None,
        batch_idx=0,
        max_heads=None,
        max_arrows=100,
        px_per_arrow=40,
        shared_scale=True,
        invert_y=False,
        dpi=600,
    ):
        """Save the first `max_heads` (or all if None) 2D warp fields and overlay on ocean regions of dataset variables.

        Args:
            flow (Tensor): Warp flow of shape `(B, num_heads, H, W, 2)`.
            base_grid (Tensor): Normalized grid of shape `(H, W, 2)`.
            img_path (str | Path): Base directory where PNGs will be written.
            dataset (xarray.Dataset, optional): Dataset to overlay a warp head on.
            data_vars (list[str], optional): Variables to plot. Defaults to `self.pred_vars`.
            batch_idx (int, optional): Sample index in the batch. Defaults to 0.
            max_heads (int | None, optional): Maximum number of warp heads to plot. `None` plots all. Defaults to None.
            max_arrows (int | None, optional): Max arrows per spatial dimension. `None` plots all. Defaults to 100.
            px_per_arrow (int, optional): Target pixels per arrow cell for figure sizing. Defaults to 40.
            shared_scale (bool, optional): Share arrow scaling across heads. Defaults to True.
            invert_y (bool, optional): Invert y-axis for North-up arrays. Defaults to False.
            dpi (int, optional): Output image resolution. Defaults to 600.
        """
        base_path = Path(img_path)
        heads_path = base_path / "warp_heads"
        heads_path.mkdir(parents=True, exist_ok=True)

        f = flow[batch_idx] if max_heads is None else flow[batch_idx, :max_heads]
        f = f.detach().cpu().numpy()
        grid = base_grid.detach().cpu().numpy()

        num_heads = f.shape[0]
        H, W = grid.shape[:2]

        n_y = H if max_arrows is None else min(H, max_arrows)
        n_x = W if max_arrows is None else min(W, max_arrows)
        idx_y = np.round(np.linspace(0, H - 1, n_y)).astype(int)
        idx_x = np.round(np.linspace(0, W - 1, n_x)).astype(int)

        grid_sub = grid[idx_y][:, idx_x]
        f_sub = f[:, idx_y][:, :, idx_x]

        X = grid_sub[..., 0]
        Y = grid_sub[..., 1]
        U_all = f_sub[..., 0]  # dx (along W)
        V_all = f_sub[..., 1]  # dy (along H)
        mag_all = np.hypot(U_all, V_all)

        # Shared color scale across plotted heads
        vmax = float(np.percentile(mag_all, 99))
        vmax = vmax if vmax > 0 else 1.0
        norm = plt.Normalize(vmin=0.0, vmax=vmax)

        # Grid spacing for arrow length and shaft width
        dx_grid = abs(X[0, -1] - X[0, 0]) / (n_x - 1) if n_x > 1 else 1.0
        dy_grid = abs(Y[-1, 0] - Y[0, 0]) / (n_y - 1) if n_y > 1 else 1.0
        grid_step = min(dx_grid, dy_grid)

        if shared_scale:
            quiver_scale = vmax / (1.5 * grid_step)
        else:
            quiver_scale = None

        fig_w = max(8.0, (n_x * px_per_arrow) / dpi)
        fig_h = max(6.0, (n_y * px_per_arrow) / dpi)

        # --- 1. Plot individual warp heads (first `max_heads`) ---
        for head_idx in range(num_heads):
            fig, ax = plt.subplots(figsize=(fig_w, fig_h))

            q = ax.quiver(
                X,
                Y,
                U_all[head_idx],
                V_all[head_idx],
                mag_all[head_idx],
                cmap="viridis",
                norm=norm,
                angles="xy",
                scale_units="xy",
                scale=quiver_scale,
                units="xy",
                width=0.15 * grid_step,
                pivot="mid",
            )

            ax.set_title(
                f"Warp Fields of First Warp Head {head_idx:02d} "
                f"(mean |Δ|={mag_all[head_idx].mean():.3f}, max={mag_all[head_idx].max():.3f})"
            )
            ax.set_xlabel("x (normalized)")
            ax.set_ylabel("y (normalized)")
            ax.set_xlim(-1.05, 1.05)
            ax.set_ylim(-1.05, 1.05)
            ax.set_aspect("equal")

            if invert_y:
                ax.invert_yaxis()

            fig.colorbar(q, ax=ax, label="|Δx| (grid units)", fraction=0.046, pad=0.04)
            fig.tight_layout()
            fig.savefig(heads_path / f"head_{head_idx:02d}.png", dpi=dpi)
            plt.close(fig)

        # --- 2. Overlay selected warp head on dataset variables ---
        if dataset is not None:
            if data_vars is None:
                data_vars = self.pred_vars

            overlay_path = base_path / "warp_overlays"
            overlay_path.mkdir(parents=True, exist_ok=True)

            head_idx = 21
            f0 = f[head_idx]  # Selected warp head: (H_f, W_f, 2)
            H_ds = dataset.sizes["eta_rho"]
            W_ds = dataset.sizes["xi_rho"]

            if self.pad is not None:
                x_pad, y_pad = self.pad
                if f0.shape[:2] == (H_ds, W_ds):
                    f0 = f0[x_pad:-x_pad, y_pad:-y_pad]
                H_ds -= 2 * x_pad
                W_ds -= 2 * y_pad

            H_f, W_f = f0.shape[:2]

            n_y_ov = min(H_f, H_ds) if max_arrows is None else min(H_f, H_ds, max_arrows)
            n_x_ov = min(W_f, W_ds) if max_arrows is None else min(W_f, W_ds, max_arrows)

            fy = np.round(np.linspace(0, H_f - 1, n_y_ov)).astype(int)
            fx = np.round(np.linspace(0, W_f - 1, n_x_ov)).astype(int)
            my = np.round(np.linspace(0, H_ds - 1, n_y_ov)).astype(int)
            mx = np.round(np.linspace(0, W_ds - 1, n_x_ov)).astype(int)

            U0 = f0[fy][:, fx, 0]
            V0 = f0[fy][:, fx, 1]

            ov_w = max(8.0, (n_x_ov * px_per_arrow) / dpi)
            ov_h = max(6.0, (n_y_ov * px_per_arrow) / dpi)

            for v in data_vars:
                fig, ax = plt.subplots(figsize=(ov_w, ov_h))
                da = dataset[v].where(dataset["mask_rho"] == 1)

                if self.pad is not None:
                    x_pad, y_pad = self.pad
                    da = da.isel(eta_rho=slice(x_pad, -x_pad), xi_rho=slice(y_pad, -y_pad))

                da.cf.plot(
                    ax=ax,
                    x="xi_rho",
                    y="eta_rho",
                    center=False,
                    cmap="cmo.thermal",
                    robust=True,
                )

                xi = da["xi_rho"].values
                eta = da["eta_rho"].values
                xi_sub = xi[mx]
                eta_sub = eta[my]
                XI_sub, ETA_sub = np.meshgrid(xi_sub, eta_sub)

                dx_ds = abs(xi_sub[-1] - xi_sub[0]) / (n_x_ov - 1) if n_x_ov > 1 else 1.0
                dy_ds = abs(eta_sub[-1] - eta_sub[0]) / (n_y_ov - 1) if n_y_ov > 1 else 1.0
                ds_step = min(dx_ds, dy_ds)

                # Convert [-1, 1] displacements into (xi_rho, eta_rho) grid units
                U0_grid = U0 * ((xi[-1] - xi[0]) / 2.0)
                V0_grid = V0 * ((eta[-1] - eta[0]) / 2.0)

                ax.quiver(
                    XI_sub,
                    ETA_sub,
                    U0_grid,
                    V0_grid,
                    color="black",
                    angles="xy",
                    scale_units="xy",
                    units="xy",
                    width=0.15 * ds_step,
                    pivot="mid",
                )

                if invert_y:
                    ax.invert_yaxis()

                ax.set_title(f"{v} + Warp Head {head_idx}")
                fig.savefig(overlay_path / f"{v}_warp_overlay.png", dpi=dpi, bbox_inches="tight")
                plt.close(fig)
    
    def curlin_fit(
            self,
            warp_heads,
            batch_idx=0,
            stat_path=None,
            min_lat=-30.0
            ):
        """
        Measure how well the Flowers model can deal with the curvilinear grid.
        Calculates partial correlations between inverse grid cell width (1/sqrt(dA)),
        velocity magnitude, and displacement field magnitude, circular correlations
        with grid rotation, and mean resultant lengths R per head.

        Args:
            warp_heads (torch.Tensor): Displacement fields of shape `(B, num_heads, H, W, 2)`.
            batch_idx (int): Which batch sample of warp heads to use.
            stat_path (str | Path, optional): If provided, writes summary and per-head stats to this file.
            min_lat (float | None): Minimum latitude (degrees) to include; excludes cells below this. Defaults to -30.0.

        Returns:
            dict: Summary and per-head correlation / R statistics.
        """

        if self.model_name != "flower":
            raise ValueError(f"Model is {self.model_name} but function can only be run for flower!")

        area = self.area.to_numpy()
        angle = self.angle.to_numpy()
        u = self.u.isel(time=batch_idx).to_numpy()
        v = self.v.isel(time=batch_idx).to_numpy()
        lat_min = float(self.lat_min)
        lat_max = float(self.lat_max)
        lat = ((self.lat_rho.to_numpy() + 1.0) / 2.0) * (lat_max - lat_min) + lat_min
        mask = self.get_mask().detach().cpu().numpy()
        warp_heads = warp_heads.detach().cpu().numpy()

        u = (u * self.std["u"]) + self.mean["u"]
        v = (v * self.std["v"]) + self.mean["v"]

        area = (area * self.std["dA"]) + self.mean["dA"]
        area = 1 / np.sqrt(area)

        warp_heads = warp_heads[batch_idx]

        if self.pad is not None:
            warp_w, warp_h = warp_heads.shape[1:3]
            ds_w, ds_h = mask.shape
            if warp_w != ds_w or warp_h != ds_h:
                raise ValueError(f"Dataset has shape {ds_w}, {ds_h} but warp fields have shape {warp_w}, {warp_h}, dimensions must match!")
            
            x_pad, y_pad = self.pad
            # shape [heads, H, W, 2]
            warp_heads = warp_heads[:, x_pad:-x_pad, y_pad:-y_pad]

            # shape [H, W]
            area = area[x_pad:-x_pad, y_pad:-y_pad]
            angle = angle[x_pad:-x_pad, y_pad:-y_pad]
            u = u[x_pad:-x_pad, y_pad:-y_pad]
            v = v[x_pad:-x_pad, y_pad:-y_pad]
            lat = lat[x_pad:-x_pad, y_pad:-y_pad]
            mask = mask[x_pad:-x_pad, y_pad:-y_pad]

        if min_lat is not None:
            mask = mask & (lat >= min_lat)

        flipped = angle[:, ::-1]
        mask_flipped = mask[:, ::-1]

        # correlation of displacement field and cell size for fixed u/v

        vel = np.sqrt(u ** 2 + v ** 2)
        vel_rad = np.arctan2(v, u)

        r_grid = float(np.hypot(np.sin(angle[mask]).mean(), np.cos(angle[mask]).mean()))
        r_vel = float(np.hypot(np.sin(vel_rad[mask]).mean(), np.cos(vel_rad[mask]).mean()))
        logging.info(f"Mean resultant length R - grid angle: {r_grid:.4f}, velocity angle: {r_vel:.4f}")

        vel_parcorr = []
        area_parcorr = []
        grid_corr = []
        flipped_corr = []
        arrow_r = []
        
        for f in warp_heads:
            f_mag = np.sqrt(np.square(f[..., 0]) + np.square(f[..., 1]))
            f_rad = np.arctan2(f[..., 1], f[..., 0])
            arrow_r.append(float(np.hypot(np.sin(f_rad[mask]).mean(), np.cos(f_rad[mask]).mean())))

            corr = np.corrcoef([area[mask], f_mag[mask], vel[mask]])

            r_area_mag = corr[0, 1]

            r_area_vel = corr[0, 2]
            r_mag_vel = corr[1, 2]

            vel_parcorr.append(float((r_area_mag - r_area_vel * r_mag_vel) / np.sqrt((1 - r_area_vel ** 2) * (1 - r_mag_vel ** 2))))
            area_parcorr.append(float((r_mag_vel - r_area_vel * r_area_mag) / np.sqrt((1 - r_area_vel ** 2) * (1 - r_area_mag ** 2))))

            # Jammalamadaka-Sarma circular correlation
            grid_mean = np.arctan2(np.sin(angle[mask]).sum(), np.cos(angle[mask]).sum())
            flipped_mean = np.arctan2(np.sin(flipped[mask_flipped]).sum(), np.cos(flipped[mask_flipped]).sum())
            arrow_mean = np.arctan2(np.sin(f_rad[mask]).sum(), np.cos(f_rad[mask]).sum())

            sin_grid = np.sin(angle[mask] - grid_mean)
            sin_flipped = np.sin(flipped[mask_flipped] - flipped_mean)
            sin_arrow = np.sin(f_rad[mask] - arrow_mean)

            grid_corr.append(float(np.sum(sin_grid * sin_arrow) / np.sqrt(np.sum(sin_grid ** 2) * np.sum(sin_arrow ** 2))))
            flipped_corr.append(float(np.sum(sin_flipped * sin_arrow) / np.sqrt(np.sum(sin_flipped ** 2) * np.sum(sin_arrow ** 2))))

        logging.info(
            f"Mean resultant length R - arrow angle (across heads): "
            f"mean={np.mean(arrow_r):.4f}, min={np.min(arrow_r):.4f}, max={np.max(arrow_r):.4f}"
        )

        stats = {
            "vel_parcorr": (float(np.mean(vel_parcorr)), float(np.var(vel_parcorr))),
            "area_parcorr": (float(np.mean(area_parcorr)), float(np.var(area_parcorr))),
            "grid_corr": (float(np.mean(grid_corr)), float(np.var(grid_corr))),
            "flipped_corr": (float(np.mean(flipped_corr)), float(np.var(flipped_corr))),
            "r_grid": r_grid,
            "r_vel": r_vel,
            "arrow_r": (float(np.mean(arrow_r)), float(np.var(arrow_r))),
            "per_head": {
                "vel_parcorr": vel_parcorr,
                "area_parcorr": area_parcorr,
                "arrow_r": arrow_r,
                "grid_corr": grid_corr,
                "flipped_corr": flipped_corr,
            },
        }

        if stat_path is not None:
            stat_file = Path(stat_path)
            stat_file.parent.mkdir(parents=True, exist_ok=True)

            lines = [
                "Partial correlation of arrow and grid cell magnitude (1/sqrt(dA)) for fixed velocity:",
                f"Mean: {stats['vel_parcorr'][0]}",
                f"Variance: {stats['vel_parcorr'][1]}",
                "",
                "Partial correlation of arrow and velocity magnitude for fixed grid cell size:",
                f"Mean: {stats['area_parcorr'][0]}",
                f"Variance: {stats['area_parcorr'][1]}",
                "",
                "Circular correlation of grid and arrow angle:",
                f"Mean: {stats['grid_corr'][0]}",
                f"Variance: {stats['grid_corr'][1]}",
                "",
                "Circular correlation of flipped grid and arrow angle:",
                f"Mean: {stats['flipped_corr'][0]}",
                f"Variance: {stats['flipped_corr'][1]}",
                "",
                "Mean resultant length R:",
                f"Grid angle: {r_grid:.6f}",
                f"Velocity angle: {r_vel:.6f}",
                f"Arrow angle (across heads): mean={stats['arrow_r'][0]:.6f}, var={stats['arrow_r'][1]:.6f}, min={min(arrow_r):.6f}, max={max(arrow_r):.6f}",
                "",
                "Per-head statistics (indexed by head):",
                "head | r_cell(fixed_vel) | r_vel(fixed_cell) |  R_arrow | r_grid_angle | r_flipped_angle",
                "-----+-------------------+-------------------+----------+--------------+----------------",
            ]

            for h in range(len(arrow_r)):
                lines.append(
                    f"  {h:02d} | {vel_parcorr[h]:+17.6f} | {area_parcorr[h]:+17.6f} | {arrow_r[h]:8.6f} | {grid_corr[h]:+12.6f} | {flipped_corr[h]:+15.6f}"
                )

            with open(stat_file, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")

        return stats