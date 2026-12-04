import numpy as np
import xarray as xr
import xroms
import logging
import argparse
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix

from oceanography_with_flowers.utils import (
    open_pactcs30_zarr,
    open_humpac15,
    RealTimeStreamHandler
)

atm_vars = ["sustr", "svstr", "shflux", "swrad", "swflux", "SST", "SSS", "pco2_air", "dust", "iron"]
time_vars = ["sms_time", "sms_time", "shf_time", "srf_time", "swf_time", "sst_time", "sss_time", "pco2_time", "dust_time", "iron_time"]
time_map = dict(zip(atm_vars, time_vars))

def main(path):

    for year in range(2000, 2020):
        ocean =  open_pactcs30_zarr(path, year)
        atm = open_humpac15(path, year)

        aug = augment_pactcs30(atm, ocean)

        # normalize time
        aug["time"] = xr.where(
            aug["time"].dt.is_leap_year,
            (aug["time"].dt.dayofyear.values - 1) / 365,
            (aug["time"].dt.dayofyear.values - 1) / 364
        )
        aug["time"].encoding.clear()
        aug["time"].attrs.clear()

        # clip values below 0 to avoid plotting errors
        aug["NO3"] = aug["NO3"].clip(min=0)
        aug["TOT_CHL"] = aug["TOT_CHL"].clip(min=0)
        aug["swrad"] = aug["swrad"].clip(min=0)

        # linear interpolation to go from u to rho grid
        u_first = aug["u"].isel(xi_u=slice(0, -1))
        u_last = aug["u"].isel(xi_u=slice(1, None))
        u_first["xi_u"] = u_first["xi_u"] + 1
        
        u_rho = 0.5 * (u_first + u_last)
        u_rho = u_rho.pad(xi_u=(1,1), mode="edge")
        u_rho = u_rho.rename({"xi_u" : "xi_rho"})
        u_rho = u_rho.assign_coords(xi_rho=aug["xi_rho"])
        logging.info(f"interpolated u shape: {u_rho.shape}")
    
        # linear interpolation to go from v to rho grid
        v_first = aug["v"].isel(eta_v=slice(0, -1))
        v_last = aug["v"].isel(eta_v=slice(1, None))
        v_first["eta_v"] = v_first["eta_v"] + 1
        
        v_rho = 0.5 * (v_first + v_last)
        v_rho = v_rho.pad(eta_v=(1,1), mode="edge")
        v_rho = v_rho.rename({"eta_v" : "eta_rho"})
        v_rho = v_rho.assign_coords(eta_rho=aug["eta_rho"])
        logging.info(f"interpolated v shape: {v_rho.shape}")

        aug["u"] = u_rho.astype("float32")
        aug["v"] = v_rho.astype("float32")

        # keeping all vars in case i need them at some point
        encoding = {v: {"zlib": False} for v in aug.data_vars}
        aug.to_netcdf(f"{path}/pactcs30_{year}.nc", engine="h5netcdf", encoding=encoding)
        logging.info(f"Interpolated forcings onto ocean data for year {year}")

def gis_to_3d(lon, lat):
    lon_r = np.deg2rad(lon.ravel())
    lat_r = np.deg2rad(lat.ravel())

    x = np.cos(lat_r) * np.cos(lon_r)
    y = np.cos(lat_r) * np.sin(lon_r)
    z = np.sin(lat_r)

    return np.column_stack([x, y, z])

def lerp(src, dst, var="SST", time_dim="sst_time", gis="rho", max_dist=50.0, k=4):
    # 1. Build KD-tree and find k nearest neighbors across all CPU cores
    src_3d = gis_to_3d(src[f"lon_{gis}"].values, src[f"lat_{gis}"].values)
    dst_3d = gis_to_3d(dst["lon_rho"].values, dst["lat_rho"].values)

    tree = cKDTree(src_3d)
    dist, idx = tree.query(dst_3d, k=k, workers=-1)

    max_rad = max_dist / 6371.0
    weights = 1.0 / np.maximum(dist, 1e-12)
    weights[dist > max_rad] = 0.0

    # 2. Mask land cells once (using timestep 0) and normalize weights safely
    sample_1d = src[var].isel({time_dim: 0}).values.ravel()
    is_land = np.isnan(sample_1d[idx]) | (src[f"mask_{gis}"].values.ravel()[idx] == 0)
    v_weights = np.where(is_land, 0.0, weights)

    weight_sum = v_weights.sum(axis=1, keepdims=True)
    norm_weights = np.divide(
        v_weights,
        weight_sum,
        out=np.zeros_like(v_weights),
        where=weight_sum > 0,
    )
    dst_land = weight_sum[:, 0] == 0

    # 3. Build sparse regridding matrix W of shape (n_dst, n_src)
    n_dst = idx.shape[0]
    n_src = sample_1d.size

    rows = np.repeat(np.arange(n_dst), k)
    cols = idx.ravel()
    data = norm_weights.ravel()

    keep = data > 0
    W = csr_matrix((data[keep], (rows[keep], cols[keep])), shape=(n_dst, n_src))

    # 4. Regrid every timestep in one matrix multiplication
    n_time = src.sizes[time_dim]
    src_all = src[var].transpose(time_dim, ...).values.reshape(n_time, -1)
    src_all = np.nan_to_num(src_all, nan=0.0)

    out = (W @ src_all.T).T
    out[:, dst_land] = np.nan

    target_shape = dst["lon_rho"].shape
    out_3d = out.reshape(n_time, *target_shape)

    # 5. Wrap back into an xarray DataArray
    if src[time_dim].shape[0] == 12:
        doy = src[time_dim].values.astype(np.float64)
        if doy.max() > 366.0:  # convert to days if stored in seconds
            doy = doy / 86400.0

        # Wrap Dec before Jan and Jan after Dec so Jan 1–15 and Dec 16–31 don't become NaN
        doy_wrapped = np.concatenate([[doy[-1] - 365.0], doy, [doy[0] + 365.0]])
        out_wrapped = np.concatenate([out_3d[-1:], out_3d, out_3d[:1]], axis=0)

        da = xr.DataArray(
            out_wrapped,
            dims=("doy", "eta_rho", "xi_rho"),
            coords={
                "doy": doy_wrapped,
                "lon_rho": dst["lon_rho"],
                "lat_rho": dst["lat_rho"],
            },
        )

        dst_doy = dst["time"].dt.dayofyear + dst["time"].dt.hour / 24.0
        da = (
            da.interp(doy=dst_doy, method="linear")
            .drop_vars("doy")
            .assign_coords(time=dst["time"])
        )
    else:
        da = xr.DataArray(
            out_3d,
            dims=("time", "eta_rho", "xi_rho"),
            coords={
                "time": dst["time"],
                "lon_rho": dst["lon_rho"],
                "lat_rho": dst["lat_rho"],
            },
        )  

    return da.astype("float32")

def augment_pactcs30(src, dst):
    # linear interpolation to go from u to rho grid
    u_first = src["sustr"].isel(xi_u=slice(0, -1))
    u_last = src["sustr"].isel(xi_u=slice(1, None))
    u_first["xi_u"] = u_first["xi_u"] + 1
    
    u_rho = 0.5 * (u_first + u_last)
    u_rho = u_rho.pad(xi_u=(1,1), mode="edge")
    u_rho = u_rho.rename({"xi_u" : "xi_rho"})
    u_rho = u_rho.assign_coords(xi_rho=src["xi_rho"])

    # linear interpolation to go from v to rho grid
    v_first = src["svstr"].isel(eta_v=slice(0, -1))
    v_last = src["svstr"].isel(eta_v=slice(1, None))
    v_first["eta_v"] = v_first["eta_v"] + 1
    
    v_rho = 0.5 * (v_first + v_last)
    v_rho = v_rho.pad(eta_v=(1,1), mode="edge")
    v_rho = v_rho.rename({"eta_v" : "eta_rho"})
    v_rho = v_rho.assign_coords(eta_rho=src["eta_rho"])

    cos_a = np.cos(src["angle"])
    sin_a = np.sin(src["angle"])

    src["rot_sustr"] = u_rho * cos_a - v_rho * sin_a
    src["rot_svstr"] = u_rho * sin_a + v_rho * cos_a

    sustr_lerp = lerp(src, dst, var="rot_sustr", time_dim=time_map["sustr"])
    svstr_lerp = lerp(src, dst, var="rot_svstr", time_dim=time_map["svstr"])

    cos_d = np.cos(dst["angle"])
    sin_d = np.sin(dst["angle"])

    sustr_dst = sustr_lerp * cos_d + svstr_lerp * sin_d
    svstr_dst = svstr_lerp * cos_d - sustr_lerp * sin_d

    # in case angle reverts it back to float64
    dst["sustr"] = sustr_dst.astype("float32")
    dst["svstr"] = svstr_dst.astype("float32")

    data_vars = [v for v in atm_vars if v not in ["sustr", "svstr"]]
    for v in data_vars:
        dst[v] = lerp(src, dst, var=v, time_dim=time_map[v])
        
    return dst

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            RealTimeStreamHandler()
        ]
    )

    parser = argparse.ArgumentParser(description="Interpolate forcings onto ocean data")
    parser.add_argument(
        "--path",
        type=str,
        required=True,
        help="Path to data file",
    )

    args = parser.parse_args()
    main(args.path)