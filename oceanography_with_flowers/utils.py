import logging
import sys
import torch
from torch import nn
import xarray as xr
import xroms


class RealTimeStreamHandler(logging.StreamHandler):
    def __init__(self, stream=None):
        super().__init__(stream=stream or sys.stdout)

    def emit(self, record):
        super().emit(record)
        self.flush()


class NRMSE(nn.Module):
    def __init__(
        self,
        reduce_dims=-1,
        eps=1.0e-6
    ):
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
    def __init__(
        self,
        reduce_dims=-1,
        eps=1.0e-6
    ):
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

def open_pactcs30_zarr(path, year=2010):
    """
    Open single pactcs30.zarr file.

    Args:
        path (str): Path to the data file
        year (int): Year of the simulation data

    Returns:
        xarray.Dataset: Data as a dataset
    """
    file_path = f"{path}/pactcs30_{year}_avg.zarr"
    dataset = xr.open_zarr(file_path, decode_times=False)
    # convert time to correct format
    dataset['time'].attrs['units'] = "seconds since 1979-01-01 00:00:00"
    dataset['time'].attrs['calendar'] = "gregorian"
    dataset = xr.decode_cf(dataset)
    # read data with roms package for easy plotting
    dataset, _ = xroms.roms_dataset(dataset, include_3D_metrics=False)
    return dataset.load()

def open_pactcs30_nc(path, year=2010):
    """
    Open single preprocessed pactcs30 .nc file.

    Args:
        path (str): Path to the data file
        year (int): Year of the simulation data

    Returns:
        xarray.Dataset: Data as a dataset
    """
    file_path = f"{path}/pactcs30_{year}.nc"

    with xr.open_dataset(file_path, engine="h5netcdf") as dataset:
        return dataset.load()

def load_pactcs30(path, timespan=[2010], filetype="nc"):
    """
    Load multiple yearly pactcs30 files (.nc or .zarr) into one dataset.

    Args:
        path (str): Path to the data files
        timespan (list[int]): List of all years the data should cover
        filetype (str): File format to load ("nc" or "zarr")

    Returns:
        xarray.Dataset: All data concatenated along time
    """

    match filetype:
        case "nc":
            open_ds = open_pactcs30_nc
        case "zarr":
            open_ds = open_pactcs30_zarr

    all_data = [open_ds(path, year) for year in timespan]
    dataset = xr.concat(
        all_data,
        dim='time',
        data_vars="minimal",
        coords="minimal"
    )
    return dataset


def open_humpac15(path, year=2010):
    """
    Open single humpac15 file.

    Args:
        path (str): Path to the data file
        year (int): Year of the simulation data

    Returns:
        xarray.Dataset: Data as a dataset
    """

    frc_path = f"{path}/humpac15_daily_{year}_frc.nc"
    grd_path = f"{path}/humpac15_grd.nc"

    ds_frc = xr.open_dataset(frc_path, decode_times=False)
    ds_grd = xr.open_dataset(grd_path)

    # Attach grid coordinates (lat_rho, lon_rho, mask_rho, pm, pn, etc.)
    ds = xr.merge([ds_frc, ds_grd], compat="override")

    # Now that grid metrics are included, xroms can process the dataset
    ds, _ = xroms.roms_dataset(ds, include_3D_metrics=False)
    return ds.load()