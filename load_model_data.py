import xarray as xr
import numpy as np
import pandas as pd
import datetime as dt
import metpy.calc as mpcalc
from skimage.segmentation import find_boundaries
import dask.array as da
import scipy
import pyproj
import warnings
import glob
from scipy.spatial import KDTree
import sklearn

def interp_scipy(x, xp, fp):
    f = scipy.interpolate.interp1d(xp, fp, kind="linear", fill_value="extrapolate")
    return f(x)

def interp_model_level_to_z(z_da,var_da,mdl_dim,heights,model="ERA5"):

    """
    Linearly interpolate from model level data to height levels. Supported for AUS2200 and ERA5 data.

    Parameters
    ----------
    z_da : xarray.DataArray
        Height data (either AGL or above geoid) for each model level.
    var_da : xarray.DataArray
        Variable to interpolate, with the same model level dimension as z_da.
    mdl_dim : str
        Name of the model level dimension (e.g., 'lev', 'hybrid'). Model levels must be decreasing (height increasing).
    heights : numpy.ndarray
        Array of target height levels to interpolate to.
    model : str, optional
        Model name, either "ERA5" or "AUS2200"

    Returns
    -------
    xarray.DataArray
        Variable interpolated to the specified height levels. If the requested height is below the lowest model level, data from the lowest model level is returned. If above the highest model level, NaNs are returned.

    Notes
    -----
    - If the requested height is below the lowest model level, data from the lowest model level is returned.
    - Note that for ERA5, the lowest model level is within the first few 10s of meters above the surface.
    - If the requested height is above the highest model level, then NaNs are returned.
    """

    if model=="ERA5":
        assert z_da[mdl_dim][0] > z_da[mdl_dim][-1], "Model levels should be decreasing"

    interp_da = xr.apply_ufunc(interp_scipy,
                heights,
                z_da,
                var_da,
                input_core_dims=[ ["height"], [mdl_dim], [mdl_dim]],
                output_core_dims=[["height"]],
                exclude_dims=set((mdl_dim,)),
                dask="parallelized",
                output_dtypes=var_da.dtype,
                vectorize=True)
    interp_da["height"] = heights
    
    return interp_da

def load_era5_ml_and_interp(t1,t2,lat_slice,lon_slice,
                            upaths=None,vpaths=None,zpaths=None,
                            heights=np.arange(0,4600,100),chunks={"time":"auto","hybrid":-1}):

    """
    Load ERA5 model level data downloaded from Google Cloud, including u and v wind components and geopotential height.
    Interpolate from model levels to specified height levels.

    Parameters
    ----------
    t1 : str
        Start time in "%Y-%m-%d %H:%M".
    t2 : str
        End time in "%Y-%m-%d %H:%M".
    lat_slice : slice or array-like
        Slice or indices to restrict latitude domain.
    lon_slice : slice or array-like
        Slice or indices to restrict longitude domain.
    upaths : list of str, optional
        List of file paths for u-component wind data. If None, paths are constructed automatically based on where the data was saved on /g/data/ng72.
    vpaths : list of str, optional
        List of file paths for v-component wind data. If None, paths are constructed automatically based on where the data was saved on /g/data/ng72.
    zpaths : list of str, optional
        List of file paths for geopotential data. If None, paths are constructed automatically based on where the data was saved on /g/data/ng72.
    heights : numpy.ndarray, optional
        Array of target height levels (in metres) to interpolate to. Default is np.arange(0,4600,100).
    chunks : dict, optional
        Dictionary describing chunk sizes for xarray open_dataset. Default is {"time":"auto","hybrid":-1}.

    Returns
    -------
    interp_era5 : xarray.Dataset
        Dataset containing u and v wind components interpolated to specified height levels.
    lsm : xarray.DataArray
        Land-sea mask.

    Notes
    -----
    - Downloaded files are expected to follow a systematic monthly naming convention, but paths can be manually specified.
    - If file paths are not provided, they are constructed based on time and searched in the ng72 directory.
    """

    #Load ERA5 model level data downloaded from ERA5
    if (upaths is None) | (vpaths is None) | (zpaths is None):
        time_starts = pd.date_range(
            pd.to_datetime(t1).replace(day=1),t2,freq="MS").strftime("%Y%m%d").astype(int).values
        time_ends = [(t + dt.timedelta(days=32)).replace(day=1) - dt.timedelta(days=1) 
                     for t in pd.to_datetime(time_starts,format="%Y%m%d")]
        upaths = ["/g/data/ng72/ab4502/era5_model_lvl/era5_mdl_u_component_of_wind_" + 
                  str(t1) + "_" + t2.strftime("%Y%m%d") +".nc" for t1,t2 in zip(time_starts,time_ends)]
        vpaths = ["/g/data/ng72/ab4502/era5_model_lvl/era5_mdl_v_component_of_wind_" + 
                        str(t1) + "_" + t2.strftime("%Y%m%d") +".nc" for t1,t2 in zip(time_starts,time_ends)]
        zpaths = ["/g/data/ng72/ab4502/era5_model_lvl/era5_mdl_geopotential_" + 
                        str(t1) + "_" + t2.strftime("%Y%m%d") +".nc" for t1,t2 in zip(time_starts,time_ends)]                

    #Load the data
    u = xr.combine_by_coords([load_era5_ml(upath,t1,t2,lat_slice,lon_slice,chunks=chunks) for upath in upaths])
    v = xr.combine_by_coords([load_era5_ml(vpath,t1,t2,lat_slice,lon_slice,chunks=chunks) for vpath in vpaths])
    z = xr.combine_by_coords([load_era5_ml(zpath,t1,t2,lat_slice,lon_slice,chunks=chunks) for zpath in zpaths])
    topo,lsm,_= load_era5_static(lon_slice,lat_slice,t1,t2)
    f = xr.merge((u,v,z))

    #Adjust geopotential to height above surface, using topography data saved on ng72
    g = 9.80665    #https://confluence.ecmwf.int/display/CKB/ERA5%3A+compute+pressure+and+geopotential+on+model+levels%2C+geopotential+height+and+geometric+height#heading-Geopotentialheight
    topo = topo / g
    f["geopotential"] = (f["geopotential"] / g) - topo
    f = f.rename({"geopotential":"geopotential_hgt_agl"})

    #Convert to height levels
    interp_v = interp_model_level_to_z(f["geopotential_hgt_agl"],f["v_component_of_wind"],"hybrid",heights)
    interp_u = interp_model_level_to_z(f["geopotential_hgt_agl"],f["u_component_of_wind"],"hybrid",heights)
    interp_era5 = xr.Dataset({"u":interp_u, "v":interp_v})

    return interp_era5, lsm

def load_era5_variable(vnames,t1,t2,lon_slice,lat_slice,chunks="auto"):

    """
    Load ERA5 data using the NCI intake catalog.

    Parameters
    ----------
    vnames : list of str
        List of ERA5 variable names to load.
    t1 : str
        Start time in "%Y-%m-%d %H:%M".
    t2 : str
        End time in "%Y-%m-%d %H:%M".
    lat_slice : slice or array-like
        Slice or indices to restrict latitude domain.
    lon_slice : slice or array-like
        Slice or indices to restrict longitude domain.
    chunks : dict or str, optional
        Chunking for xarray open_mfdataset (default is "auto").

    Returns
    -------
    dict of xarray.Dataset
        Dictionary of datasets for each requested variable.
    """

    #Set up times to search within catalog
    data_catalog = get_intake_cat_era5()
    time_starts = pd.date_range(pd.to_datetime(t1).replace(day=1,hour=0),t2,freq="MS").strftime("%Y%m%d").astype(int).values
    time_ends = [(t + dt.timedelta(days=32)).replace(day=1) - dt.timedelta(days=1) for t in pd.to_datetime(time_starts,format="%Y%m%d")]
    times = [str(t1) + "-" + t2.strftime("%Y%m%d") for t1,t2 in zip(time_starts,time_ends)]
    print(times)

    #Load the data using intake
    out = dict.fromkeys(vnames)
    for vname in vnames:
        ds = data_catalog.search(variable=vname,
                                product="era5-reanalysis",
                                time_range=times).\
                                    to_dask(cdf_kwargs={"chunks":chunks}).\
                                        sel(time=slice(t1,t2))
        ds = ds.isel(latitude=slice(None,None,-1))
        ds["longitude"] = (ds.longitude % 360)
        ds = ds.sortby("longitude")    
        ds = ds.rename({"longitude":"lon","latitude":"lat"}).sel(lon=lon_slice, lat=lat_slice)
        out[vname] = ds
        
    return out

def load_era5_static(lon_slice, lat_slice, t1, t2, chunks="auto"):
    """
    Load ERA5 static variables (orography, land-sea mask, lake mask) for a specified spatial and temporal domain.

    This function retrieves static variables from the ERA5 dataset using the first time step of the specified period.
    It flips the latitude coordinate and converts longitudes from the -180 to 180 range to 0 to 360 for consistency.
    The function returns orography, a binary land-sea mask, and a binary lake mask.

    Parameters
    ----------
    lon_slice : slice
        Slice object to restrict the longitude domain.
    lat_slice : slice
        Slice object to restrict the latitude domain.
    t1 : str
        Start time in "%Y-%m-%d %H:%M" format.
    t2 : str
        End time in "%Y-%m-%d %H:%M" format.
    chunks : str or dict, optional
        Chunking strategy for dask arrays (default is "auto").

    Returns
    -------
    orog : xarray.DataArray
        Orography (surface elevation) data.
    lsm : xarray.DataArray
        Binary land-sea mask (1 for land, 0 for sea).
    cl : xarray.DataArray
        Binary lake mask.

    Notes
    -----
    - Latitude is flipped and longitude is converted to 0-360 for consistency with BARRA dataset conventions.
    - Only the first time step of the period is used for static variables.
    """

    data_catalog = get_intake_cat_era5()
    time_starts = pd.date_range(pd.to_datetime(t1).replace(day=1,hour=0),t2,freq="MS").strftime("%Y%m%d").astype(int).values
    time_ends = [(t + dt.timedelta(days=32)).replace(day=1) - dt.timedelta(days=1) for t in pd.to_datetime(time_starts,format="%Y%m%d")]
    times = [str(t1) + "-" + t2.strftime("%Y%m%d") for t1,t2 in zip(time_starts,time_ends)]

    #times = pd.date_range(pd.to_datetime(t1).replace(day=1),t2,freq="MS").strftime("%Y%m").astype(int).values
    orog = data_catalog.search(variable="z",product="era5-reanalysis",time_range=times,levtype="sfc").to_dask(cdf_kwargs={"chunks":chunks})
    orog = orog.isel(latitude=slice(None,None,-1))
    orog["longitude"] = (orog.longitude % 360)
    orog = orog.sortby("longitude")    
    orog = orog.rename({"longitude":"lon","latitude":"lat"}).sel(lon=lon_slice, lat=lat_slice).isel(time=0)

    lsm = data_catalog.search(variable="lsm",product="era5-reanalysis",time_range=times).to_dask(cdf_kwargs={"chunks":chunks})
    lsm = lsm.isel(latitude=slice(None,None,-1))
    lsm["longitude"] = (lsm.longitude % 360)
    lsm = lsm.sortby("longitude")
    lsm = lsm.rename({"longitude":"lon","latitude":"lat"}).sel(lon=lon_slice, lat=lat_slice).isel(time=0)

    cl = data_catalog.search(variable="cl",product="era5-reanalysis",time_range=times).to_dask(cdf_kwargs={"chunks":chunks})
    cl = cl.isel(latitude=slice(None,None,-1))
    cl["longitude"] = (cl.longitude % 360)
    cl = cl.sortby("longitude")
    cl = cl.rename({"longitude":"lon","latitude":"lat"}).sel(lon=lon_slice, lat=lat_slice).isel(time=0)

    return orog.z, (lsm.lsm >= 0.5) * 1, (cl.cl >= 0.5)

def remove_era5_inland_lakes(lsm,cl):

    '''
    Use the ERA5 lake cover mask (cl) to assign inland lakes as land points in the land sea mask (lsm)
    '''
    return xr.where(cl,1,lsm)
    #return xr.where((lsm.lon>135) & (lsm.lon<142) & (lsm.lat>-32.25) & (lsm.lat<-25), 1, lsm).T

def load_era5_ml(path,t1,t2,lat_slice,lon_slice,chunks={"time":"auto","hybrid":-1}):

    """
    Load ERA5 model level data, as downloaded from the Google cloud and stored on ng72.

    Parameters
    ----------
    path : str
        File path to the ERA5 model level data.
    t1 : str
        Start time in "%Y-%m-%d %H:%M".
    t2 : str
        End time in "%Y-%m-%d %H:%M".
    lat_slice : slice or array-like
        Slice or indices to restrict latitude domain.
    lon_slice : slice or array-like
        Slice or indices to restrict longitude domain.
    chunks : dict, optional
        Chunking for xarray open_dataset (default is {"time":"auto","hybrid":-1}).

    Returns
    -------
    xarray.Dataset
        ERA5 model level data for the specified time and spatial domain.
    """

    if ("lat" in chunks.keys()) | ("lon" in chunks.keys()):
        print("WARNING: LAT OR LON IN CHUNKS IS BEING IGNORED, SHOULD BE LATITUDE OR LONGITUDE...")

    #Load data from disk
    f = xr.open_dataset(path,chunks=chunks)
    f = f.rename({"longitude":"lon","latitude":"lat"}).sel(time=slice(t1,t2))
    
    #Reverse model level data for interpolation, as well as the lat dimension, and slice
    f = f.isel(hybrid=slice(None,None,-1))
    f = f.isel(lat=slice(None,None,-1))
    f = f.sel(lat=lat_slice,lon=lon_slice)

    return f

def era5_sfc_moisture(era5_vars):

    """
    From a dict of ERA5 variables, calculate specific humidity and thetae
    Assumes era5_vars is a dict with keys "sp", "2d", and "2t" and values that contain xarray datasets
    """

    era5_vars["q"] = mpcalc.mixing_ratio_from_specific_humidity(
        mpcalc.specific_humidity_from_dewpoint(era5_vars["sp"]["sp"],era5_vars["2d"]["d2m"]))
    era5_vars["thetae"] = mpcalc.equivalent_potential_temperature(
        era5_vars["sp"]["sp"], era5_vars["2t"]["t2m"], era5_vars["2d"]["d2m"])
    
    return era5_vars

def get_intake_cat_barra():

    '''
    Return the intake catalog for barra
    '''

    #See here: https://opus.nci.org.au/pages/viewpage.action?pageId=264241965
    import intake
    data_catalog = intake.open_esm_datastore("/g/data/ob53/catalog/v2/esm/catalog.json")

    return data_catalog

def get_intake_cat_era5():

    '''
    Return the intake catalog for era5
    '''

    #See here: https://opus.nci.org.au/pages/viewpage.action?pageId=264241965
    import intake
    data_catalog = intake.open_esm_datastore("/g/data/rt52/catalog/v2/esm/catalog.json")

    return data_catalog

def load_barra_variable(vname, t1, t2, domain_id, freq, lat_slice, lon_slice, chunks="auto", smooth=False, sigma=2, smooth_axes=None):

    """
    Load a variable from the BARRA dataset.

    Parameters
    ----------
    vname : str
        Name of BARRA variable to load.
    t1 : str
        Start time in "%Y-%m-%d %H:%M".
    t2 : str
        End time in "%Y-%m-%d %H:%M".
    domain_id : str
        BARRA domain, either "AUS-04", "AUST-11" or "AUS-11".
    freq : str
        Frequency string (e.g., "1h").
    lat_slice : slice or array-like
        Slice or indices to restrict latitude domain.
    lon_slice : slice or array-like
        Slice or indices to restrict longitude domain.
    chunks : dict or str, optional
        Chunking for xarray open_mfdataset (default is "auto").
    smooth : bool, optional
        If True, smooth the data using a Gaussian filter.
    sigma : float, optional
        Sigma value for the Gaussian filter if smoothing.
    smooth_axes : iterable, optional
        Axes to smooth over if smoothing.

    Returns
    -------
    da : xarray.DataArray
        The requested variable, optionally smoothed.

    """

    if domain_id in ["AUST-04"]:
        model = "BARRA-C2"
    elif domain_id in ["AUST-11","AUS-11"]:
        model = "BARRA-R2"
    else:
        raise ValueError("Invalid domain id")

    #data_catalog = get_intake_cat_barra()
    #times = pd.date_range(pd.to_datetime(t1).replace(day=1),t2,freq="MS").strftime("%Y%m").astype(int).values
    times = np.unique(pd.date_range(pd.to_datetime(t1).replace(day=1),t2,freq="h",inclusive="both").strftime("%Y%m").astype(int).values)
    files = [glob.glob("/g/data/ob53/BARRA2/output/reanalysis/"\
                    +domain_id+"/BOM/ERA5/historical/hres/"+model+\
                        "/v1/"+freq+"/"+vname+"/latest/"+\
                            vname+"_"+domain_id+"_*_"+str(t)+"-*.nc") for t in times]
    da = xr.open_mfdataset(
        np.concatenate(files),
        chunks=chunks).\
                sel(lon=lon_slice, lat=lat_slice, time=slice(t1,t2))[vname]
    #da = data_catalog.search(
    #    variable_id=vname,
    #    domain_id=domain_id,
    #    freq=freq,
    #    start_time=times)\
    #        .to_dask(cdf_kwargs={"chunks":chunks}).\
    #            sel(lon=lon_slice, lat=lat_slice, time=slice(t1,t2))[vname]
    
    #Optional smoothing
    da = da.assign_attrs({"smoothed":smooth})
    if smooth:

        if smooth_axes is not None:
            for ax in smooth_axes:
                chunks[ax] = -1
            smooth_axes = (np.where(np.isin(da.isel(time=0).dims,smooth_axes))[0])
        else:
            chunks["lon"] = -1
            chunks["lat"] = -1

        da = da.map_blocks(
            gaussian_filter_time_slice,
            kwargs={"sigma":sigma,"axes":smooth_axes},
            template=da
        )
        da = da.assign_attrs({"gaussian_smoothing_sigma":sigma})
        
    return da

def load_barpa_variable(vname, t1, t2, domain_id, freq, driving_model, scenario, lat_slice, lon_slice, chunks="auto", smooth=False, sigma=2, smooth_axes=None):

    """
    Load a variable from the BARPA dataset.

    Parameters
    ----------
    vname : str
        Name of BARPA variable to load.
    t1 : str
        Start time in "%Y-%m-%d %H:%M".
    t2 : str
        End time in "%Y-%m-%d %H:%M".
    domain_id : str
        BARRA domain, either "AUS-04", "AUST-11" or "AUS-11".
    freq : str
        Frequency string (e.g., "1h").
    driving_model : str
        Driving model for BARPA, either "EC-Earth3", "ACCESS-ESM1-5" or "ERA5".
    scenario: str
        Scenario for BARPA, either "historical", "ssp370" (for ACCESS/EC-Earth driving model) or "evaluation" (for ERA5 driving model).
    lat_slice : slice or array-like
        Slice or indices to restrict latitude domain.
    lon_slice : slice or array-like
        Slice or indices to restrict longitude domain.
    chunks : dict or str, optional
        Chunking for xarray open_mfdataset (default is "auto").
    smooth : bool, optional
        If True, smooth the data using a Gaussian filter.
    sigma : float, optional
        Sigma value for the Gaussian filter if smoothing.
    smooth_axes : iterable, optional
        Axes to smooth over if smoothing.

    Returns
    -------
    da : xarray.DataArray
        The requested variable, optionally smoothed.

    """

    if domain_id in ["AUST-04"]:
        model = "BARPA-C"
    elif domain_id in ["AUST-11","AUS-11"]:
        model = "BARPA-R"
    else:
        raise ValueError("Invalid domain id")

    if driving_model in ["ERA5","EC-Earth3"]:
        ensemble = "r1i1p1f1"
    elif driving_model == "ACCESS-ESM1-5":
        ensemble = "r6i1p1f1"

    #data_catalog = get_intake_cat_barra()
    #times = pd.date_range(pd.to_datetime(t1).replace(day=1),t2,freq="MS").strftime("%Y%m").astype(int).values
    times = np.unique(pd.date_range(pd.to_datetime(t1).replace(day=1),t2,freq="h",inclusive="both").strftime("%Y%m").astype(int).values)
    files = [glob.glob("/g/data/py18/BARPA/output/CMIP6/DD/"\
                    +domain_id+"/BOM/"+driving_model+"/"+scenario+"/"+ensemble+"/"+model+\
                        "/v1-r1/"+freq+"/"+vname+"/latest/"+\
                            vname+"_"+domain_id+"_*_"+str(t)+"-*.nc") for t in times]
    da = xr.open_mfdataset(
        np.concatenate(files),
        chunks=chunks).\
                sel(lon=lon_slice, lat=lat_slice, time=slice(t1,t2))[vname]
    #da = data_catalog.search(
    #    variable_id=vname,
    #    domain_id=domain_id,
    #    freq=freq,
    #    start_time=times)\
    #        .to_dask(cdf_kwargs={"chunks":chunks}).\
    #            sel(lon=lon_slice, lat=lat_slice, time=slice(t1,t2))[vname]
    
    #Optional smoothing
    da = da.assign_attrs({"smoothed":smooth})
    if smooth:

        if smooth_axes is not None:
            for ax in smooth_axes:
                chunks[ax] = -1
            smooth_axes = (np.where(np.isin(da.isel(time=0).dims,smooth_axes))[0])
        else:
            chunks["lon"] = -1
            chunks["lat"] = -1

        da = da.map_blocks(
            gaussian_filter_time_slice,
            kwargs={"sigma":sigma,"axes":smooth_axes},
            template=da
        )
        da = da.assign_attrs({"gaussian_smoothing_sigma":sigma})
        
    return da

def load_barra_static(domain_id,lon_slice,lat_slice):

    """
    Load static variables for a BARRA domain.

    Parameters
    ----------
    domain_id : str
        Identifier for the BARRA domain. Accepted values are "AUST-04", "AUST-11", or "AUS-11".
    lon_slice : slice
        Slice object to restrict the longitude domain.
    lat_slice : slice
        Slice object to restrict the latitude domain.

    Returns
    -------
    orog : xarray.DataArray
        Orography data for the specified domain and region.
    lsm : xarray.DataArray
        Land-sea mask for the specified domain and region, where land is represented by 1 and sea by 0.
    """

    # data_catalog = get_intake_cat_barra()
    # orog = data_catalog.search(variable_id="orog",domain_id=domain_id).to_dask().sel(lon=lon_slice, lat=lat_slice)
    # lsm = data_catalog.search(variable_id="sftlf",domain_id=domain_id).to_dask().sel(lon=lon_slice, lat=lat_slice)

    if domain_id in ["AUST-04"]:
        model = "BARRA-C2"
    elif domain_id in ["AUST-11","AUS-11"]:
        model = "BARRA-R2"
    else:
        raise ValueError("Invalid domain id")

    orog_path = "/g/data/ob53/BARRA2/output/reanalysis/"\
                    +domain_id+"/BOM/ERA5/historical/hres/"+model+\
                        "/v1/fx/orog/latest/"+\
                            "orog_*.nc"
    lsm_path = "/g/data/ob53/BARRA2/output/reanalysis/"\
                    +domain_id+"/BOM/ERA5/historical/hres/"+model+\
                        "/v1/fx/sftlf/latest/"+\
                            "sftlf*.nc"
    orog = xr.open_mfdataset(orog_path).sel(lon=lon_slice, lat=lat_slice)
    lsm = xr.open_mfdataset(lsm_path).sel(lon=lon_slice, lat=lat_slice)

    return orog.orog, (lsm.sftlf >= 50) * 1

def barra_sfc_moisture(huss,ps,tas):

    """
    Calculate specific humidity, dewpoint, and theta-e from BARRA surface variables.
    """

    q = mpcalc.mixing_ratio_from_specific_humidity(huss)
    dp = mpcalc.dewpoint_from_specific_humidity(ps, tas, huss)
    thetae = mpcalc.equivalent_potential_temperature(ps, tas, dp)

    return q, dp, thetae

def load_aus2200_static(exp_id,lon_slice,lat_slice,chunks="auto"):

    """
    Load static fields for the mjo-enso AUS2200 experiment, stored on the bs94 project.

    Parameters
    ----------
    exp_id : str
        Experiment ID. Must be one of 'mjo-elnino2016', 'mjo-lanina2018', or 'mjo-neutral2013'.
    lon_slice : slice or array-like
        Slice or indices to restrict longitude domain.
    lat_slice : slice or array-like
        Slice or indices to restrict latitude domain.
    chunks : str or dict, optional
        Chunking for xarray open_mfdataset (default is "auto").

    Returns
    -------
    orog : xarray.DataArray
        Orography field for the selected domain.
    lsm : xarray.DataArray
        Binary land-sea mask (1 for land, 0 for sea) for the selected domain.
    """

    assert exp_id in ['mjo-elnino2016', 'mjo-lanina2018', 'mjo-neutral2013'], "exp_id must either be 'mjo-elnino2016', 'mjo-lanina2018' or 'mjo-neutral2013'"
    
    orog = xr.open_mfdataset("/g/data/bs94/AUS2200/"+exp_id+"/v1-0/fx/orog/orog_AUS2200_*_fx.nc",chunks=chunks).\
            sel(lat=lat_slice,lon=lon_slice)
    lsm = xr.open_mfdataset("/g/data/bs94/AUS2200/"+exp_id+"/v1-0/fx/lmask/lmask_AUS2200_*_fx.nc",chunks=chunks).\
            sel(lat=lat_slice,lon=lon_slice)

    return orog.orog, ((lsm.lmask==100)*1)

def gaussian_filter_time_slice(time_slice,sigma,axes):
    """
    Apply a gaussian filter to a time slice of data. For use with map_blocks
    """
    #out_ds = xr.DataArray(scipy.ndimage.gaussian_filter(time_slice.squeeze(), sigma, axes=axes),
    #                      dims=time_slice.squeeze().dims, coords=time_slice.squeeze().coords)
    out_ds = xr.DataArray(scipy.ndimage.gaussian_filter(
        time_slice.isel(time=0), sigma, axes=axes
        ),dims=time_slice.isel(time=0).dims, coords=time_slice.isel(time=0).coords)
    out_ds = out_ds.expand_dims("time")
    out_ds["time"] = time_slice.time
    return out_ds

def load_aus2200_variable(vname, t1, t2, exp_id, lon_slice, lat_slice, freq, hgt_slice=None, chunks="auto", staggered=None, dx=0.022, smooth=False, smooth_axes=None, sigma=2, interp_hgts=False, dh=100):

    """
    Load variables from the mjo-enso AUS2200 experiment, stored on the bs94 project.

    Parameters
    ----------
    vname : str
        Name of AUS2200 variable to load.
    t1 : str
        Start time in "%Y-%m-%d %H:%M".
    t2 : str
        End time in "%Y-%m-%d %H:%M".
    exp_id : str
        Experiment ID. Must be one of 'mjo-elnino2016', 'mjo-lanina2018', or 'mjo-neutral2013'.
    lon_slice : slice or array-like
        Slice or indices to restrict longitude domain.
    lat_slice : slice or array-like
        Slice or indices to restrict latitude domain.
    freq : str
        Time frequency. Must be "10min", "1hr", or "1hrPlev".
    hgt_slice : slice or array-like, optional
        Slice to restrict data in the vertical (in m).
    chunks : str or dict, optional
        Chunking for xarray open_mfdataset (default is "auto").
    staggered : str, optional
        If not None, the data is staggered in the specified dimension ("lat", "lon", or "time").
    dx : float, optional
        The distance to stagger the data by if staggered in lat or lon (in degrees, default is 0.022).
    smooth : bool, optional
        If True, smooth the data using a Gaussian filter.
    smooth_axes : iterable, optional
        If smoothing, the axes to smooth over.
    sigma : float, optional
        If smoothing, the sigma of the Gaussian filter (default is 2).
    interp_hgts : bool, optional
        If True, interpolate the data to regular height levels.
    dh : int, optional
        If interpolating to height levels, the height increment (in m, default is 100).

    Returns
    -------
    da : xarray.DataArray
        The requested variable, optionally smoothed and/or interpolated to regular height levels.

    Notes
    -----
    - This code currently does not support interpolating in height, as the relevant AUS2200 variable (Z_agl) is not on bs94. A version of Z_agl has been pre-computed and stored on ng72, and this is used if interp_hgts is True, but may not be accessible to all users.
    - If the data is being smoothed or interpolated, the relevant dimensions are set to -1 in the chunks dict.
    - De-staggering in lat/lon can fail at the domain edges depending on the slice used. If this happens, try extending the slice by one grid point in the relevant direction.
    """

    #This code makes sure the inputs for experiment id and time frequency match what is on disk 
    assert exp_id in ['mjo-elnino2016', 'mjo-lanina2018', 'mjo-neutral2013'], "exp_id must either be 'mjo-elnino2016', 'mjo-lanina2018' or 'mjo-neutral2013'"
    assert freq in ["10min", "1hr", "1hrPlev"], "exp_id must either be '10min', '1hr', '1hrPlev'"

    #We are loading a list of files from disk using xr.open_mfdataset. This preprocessing 
    # just slices the lats, lons and levels we are interested in for each file, which is more efficient
    def _preprocess(ds):
        ds = ds.sel(lat=lat_slice,lon=lon_slice)
        return ds
    def _preprocess_hgt(ds):
            ds = ds.sel(lat=lat_slice,lon=lon_slice,lev=hgt_slice)
            return ds   

    #Set up the time and lat/lon slices if the data is staggered
    orog, lsm = load_aus2200_static(exp_id,lon_slice,lat_slice)
    if staggered is not None:
        if staggered == "lat":
            lat_slice=slice(lat_slice.start-(dx*0.5),lat_slice.stop+(dx*0.5))
        elif staggered == "lon":
            lon_slice=slice(lon_slice.start-(dx*0.5),lon_slice.stop+(dx*0.5))
        elif staggered == "time":
            if freq == "10min":
                time_delta = dt.timedelta(minutes=10)
                freq_str = freq
            elif (freq == "1hr") | (freq == "1hrPlev"):
                time_delta = dt.timedelta(hours=1)
                freq_str = "1h"
            unstaggered_times = pd.date_range(t1,t2,freq=freq_str)
            t1 = pd.to_datetime(t1) - time_delta
            t2 = pd.to_datetime(t2) + time_delta
        else:
            raise ValueError("Invalid stagger dim")
    
    #Load the data from disk. If hgt_slice is not None, then we are loading 3D data
    fnames = "/g/data/bs94/AUS2200/"+exp_id+"/v1-0/"+freq+"/"+vname+"/"+vname+"_AUS2200*.nc"
    if hgt_slice is not None:
        da = xr.open_mfdataset(fnames, 
                               chunks=chunks, 
                               parallel=True, 
                               preprocess=_preprocess_hgt).sel(time=slice(t1,t2))[vname]
    else:
        da = xr.open_mfdataset(fnames,
                               chunks=chunks,
                               parallel=True,
                               preprocess=_preprocess).sel(time=slice(t1,t2))[vname]
    
    #Destagger the data if required
    if staggered == "lat":
        da = (da.isel(lat=slice(0,-1)).assign_coords({"lat":lsm.lat}) +
                        da.isel(lat=slice(1,da.lat.shape[0])).assign_coords({"lat":lsm.lat})) / 2        
    if staggered == "lon":
        da = (da.isel(lon=slice(0,-1)).assign_coords({"lon":lsm.lon}) +
                       da.isel(lon=slice(1,da.lon.shape[0])).assign_coords({"lon":lsm.lon})) / 2         
    if staggered == "time":
        da = (da.isel(time=slice(0,-1)).assign_coords({"time":unstaggered_times}) +\
                    da.isel(time=slice(1,da.time.shape[0])).assign_coords({"time":unstaggered_times})) / 2

    #Optional smoothing using gaussian filter
    if smooth:
        if smooth_axes is not None:
            for ax in smooth_axes:
                chunks[ax] = -1
            smooth_axes = (np.where(np.isin(da.isel(time=0).dims,smooth_axes))[0])
        else:
            chunks["lev"] = -1
            chunks["lat"] = -1
            chunks["lon"] = -1
        da = da.map_blocks(
            gaussian_filter_time_slice,
            kwargs={"sigma":sigma,"axes":smooth_axes},
            template=da
        )

    #Interpolate to regular height levels
    if interp_hgts:
        chunks["lev"] = -1
        #da = da.chunk({"lev":-1}).interp(lev=np.arange(hgt_slice.start,hgt_slice.stop+dh,dh),method="linear",kwargs={"fill_value":"extrapolate"})
        #Created in aus2200_hybrid_height_calc()
        Z_agl = xr.open_zarr("/g/data/ng72/ab4502/sea_breeze_detection/aus2200_z_agl.zarr/",
                             chunks=chunks).Z_agl.sel(lev=da.lev,lat=da.lat,lon=da.lon)
        da = interp_model_level_to_z(
            Z_agl,
            da.chunk({"lev":-1}),
            "lev",
            np.arange(hgt_slice.start,hgt_slice.stop+dh,dh),
            model="AUS2200"
            )        

    da = da.assign_attrs({"smoothed":smooth})
    if smooth:
        da = da.assign_attrs({"gaussian_smoothing_sigma":sigma})

    return da

def round_times(ds,freq):
    
    """
    For dataarray, round the time coordinate to the nearst freq

    Useful for AUS2200 where time values are sometimes very slightly displaced from a 10-minute time step
    """

    #Round the time stamps so that they are easier to work with
    if freq in ["1hrPlev","1hr"]:
        ds["time"] = ds.time.dt.round("1h")
    elif freq in ["10min"]:
        ds["time"] = ds.time.dt.round("10min")
    else:
        raise Exception("Not sure of the time frequency to round to")

    return ds

def interp_times(da,interp_times,method="linear",lower_bound=None):

    """
    For a dataarray, interpolate in time.
    If a lower bound is given, then extrapolation is not allowed below this
    """
        
    da = da.interp(coords={"time":interp_times},method=method,kwargs={"fill_value":"extrapolate"})
    if lower_bound is not None:
        da = xr.where(da < lower_bound, lower_bound, da)
        
    return da

def get_weights(x, p=4, q=2, R=5, slope=-1, r=10000):
    """
    Calculate weights for averaging angles between pixels and coastlines.
    This function computes weights based on the distance from a coastline, using a piecewise function with different inverse powers before and after a specified distance `R`. The weights smoothly transition at `R` with a specified slope, and are set to zero beyond a cutoff distance `r`.
    Parameters
    ----------
    x : array_like
        Distance(s) from the coastline.
    p : float, optional
        Inverse power to decrease weights after distance `R`. Default is 4.
    q : float, optional
        Inverse power to decrease weights before distance `R`. Default is 2.
    R : float, optional
        Distance at which the inverse weighting power changes from `p` to `q`. Default is 5.
    slope : float, optional
        Slope of the function at point `R`. Default is -1.
    r : float, optional
        The distance at which the weights go to zero (to avoid overflows). Default is 10000.
    Returns
    -------
    y : array_like
        Calculated weights for each input distance.
    Notes
    -----
    The function is based on a method by Ewan Short. 
    
    Method
    -------
    Continuity and smoothness is ensured at `x = R` by equating the function and its derivative at that point.

    Let y1 = m1 * (x / R) ** (-p) for x > R.
    Let y2 = S - m2 * (x / R) ** (q) for x <= R.
    Equate y1 and y2 and their derivative at x = R to get
    S = m1 + m2
    slope = -p * m1 = -q * m2 => m1 = -slope/p and m2 = -slope/q
    Thus specifying p, q, R, and the function's slope at x=R determines m1, m2 and S.

    """

    m1 = -slope/p
    m2 = -slope/q
    S = m1 + m2
    #Dispatch to numpy or dask.array depending on input type. This matters when get_weights() is
    #called on plain NumPy arrays from within a function that is itself already running as a task
    #on a dask distributed worker (e.g. _compute_coastline_angle_tile): using da.where() in that
    #situation causes dask to auto-detect the active distributed client and submit the where/
    #getitem/finalize operations as new tasks back to the scheduler, producing many small spurious
    #tasks, instead of just computing locally with NumPy.
    xp = da if isinstance(x, da.Array) else np
    y = xp.where(x>R,  m1 * (x / R) ** (-p), S - m2 * (x / R) ** (q))
    y = xp.where(x==0, np.nan, y)
    y = xp.where(x>r, 0, y)
    return y

def smooth_angles(angles,sigma):
    """
    Smooth angles using a gaussian filter
    Angles is an xarray dataarray from 0 to 360.
    Sigma is the sigma of the gaussian filter
    """
    z = np.exp(1j * np.deg2rad(angles.values))
    z = np.rad2deg(np.angle(scipy.ndimage.gaussian_filter(z, sigma))) % 360
    return xr.DataArray(z,dims=angles.dims,coords=angles.coords)

def get_coastline_angle_kernel(
    lsm=None,
    R=20,
    latlon_chunk_size=10,
    k=0,
    compute=True,
    path_to_load=None,
    save=False,
    path_to_save=None,
    lat_slice=None,
    lon_slice=None,
    smooth=False,
    sigma=4,
    dist_method="geod",
    interp_over_coastline=False
):

    """
    If compute is True, calculate the dominant coastline angle for each point in the domain based on a land-sea mask.

    Otherwise just loads the angles from disk.

    If computing, constructs a "kernel" for each point based on the angle between that point and coastline points, then takes a weighted average. There is an option to restrict the kernel to only the k nearest coastline points to reduce memory usage (see k parameter).
     
    The weighting function can be customised, but is by default an inverse parabola to distance R, then decreases by distance**4. The weights are set to zero at a distance of 10,000 km, and are undefined at the coast (where linear interpolation is done to fill in the coastline gaps).

    Parameters
    ----------
    lsm : xarray.DataArray, optional
        Binary land-sea mask with latitude ("lat") and longitude ("lon") information.
    R : int, default=20
        The distance (in km) at which the weighting function is changed from 1/p to 1/q. Around 2 times the grid spacing of the lsm seems appropriate based on initial tests.
    latlon_chunk_size : int, default=10
        The size of the chunks over the latitude/longitude dimension for computation.
    k : int, default=0
        The number of nearest coastline points to use for each point in the domain. If k=0, then all coastline points are used (memory intensive). If k is None, then a reasonablely large k is chosen based on grid spacing.
    compute : bool, default=True
        Whether to compute the angles or load from disk.
    path_to_load : str, optional
        File path to previous output that can be loaded if compute is False.
    save : bool, default=False
        Whether to save the computed angles output as a zarr directory if compute is True.
    path_to_save : str, optional
        File path to save output if save is True.
    lat_slice : slice or array-like, optional
        Latitude indices or values to slice when loading angles from disk.
    lon_slice : slice or array-like, optional
        Longitude indices or values to slice when loading angles from disk.
    smooth : bool, default=False
        Whether to smooth the interpolated angles output using a Gaussian filter.
    sigma : float, default=4
        Sigma value for the Gaussian filter if smoothing.
    dist_method : str, default="geod"
        Method to calculate distances and angles between points. Options are "geod" (using pyproj.Geod) or "haversine" (using the haversine formula). Haversine is faster but less accurate for large distances.
    interp_over_coastline : bool, default=False
        Whether to interpolate over the coastline to fill in gaps in the angle output. If False, the coastline points will be NaN.

    Returns
    -------
    xarray.Dataset
        Dataset containing arrays of coastline angles (0-360 degrees from North), as well as an array of angle variance as an estimate of uncertainty. Includes additional fields for coastline mask and minimum distance to the coast.

    Notes
    -----
    Thank you to Ewan Short and Jarrah Harrison-Lofthouse for help developing this method.
    """

    if save:
        if path_to_save is None:
            raise AttributeError("Saving but no path speficfied")
        
    if compute:

        assert np.isin([0,1],np.unique(lsm)).all(), "Land-sea mask must be binary"
        
        warnings.simplefilter("ignore")

        #From the land sea mask define the coastline and a label array
        coast_label = find_boundaries(lsm)*1
        land_label = lsm.values

        #Get lat lon info for domain and coastline, and convert to lower precision
        lon = lsm.lon.values
        lat = lsm.lat.values
        xx,yy = np.meshgrid(lon,lat)
        xx = xx.astype(np.float32)
        yy = yy.astype(np.float32)    

        if k == 0:
            #If k is 0 then use all coastline points. This is memory intensive but accurate. Creates complex arrays of shape (n_coast_points, n_lat, n_lon)

            #Define coastline x,y indices from the coastline mask
            xl, yl = np.where(coast_label)

            #Get coastline lat lon vectors
            yy_t = np.array([yy[xl[t],yl[t]] for t in np.arange(len(yl))])
            xx_t = np.array([xx[xl[t],yl[t]] for t in np.arange(len(xl))])

            #Repeat the 2d lat lon array over a third dimension (corresponding to the coast dim). Also repeat the yy_t and xx_t vectors over the spatial arrays
            yy_rep = da.moveaxis(da.stack([da.from_array(yy)]*yl.shape[0],axis=0),0,-1).rechunk({0:-1,1:-1,2:latlon_chunk_size})
            xx_rep = da.moveaxis(da.stack([da.from_array(xx)]*xl.shape[0],axis=0),0,-1).rechunk({0:-1,1:-1,2:latlon_chunk_size})
            xx_t_rep = (xx_rep * 0) + xx_t
            yy_t_rep = (yy_rep * 0) + yy_t

        else:
            #If k is not 0, then only use the k nearest coastline points to each point in the domain. 
            #If k is not provided, then choose a reasonably large k based on grid spacing (based on k=1000 for a 0.25 degree grid). This
            # choice of k was tested on ERA5 grid spacing and found to give similar results to using all coastline points, except where coastline variance is large

            if k is None:
                dx = np.abs(lon[1]-lon[0]) * 100 #Approx km per degree at equator
                k = int(1000 * (25/dx))
                print(f"INFO: k not specified, using k={k} based on grid spacing of {dx} km")

            #Define coastline lat lon points from the coastline mask and define NN lookup using sklearn BallTree with haversine metric
            coast_x, coast_y = np.where(coast_label)
            coast_lon = lon[coast_y].astype(np.float32)
            coast_lat = lat[coast_x].astype(np.float32)
            coast_X = np.array([coast_lat, coast_lon]).T
            coast_balltree = sklearn.neighbors.BallTree(np.deg2rad(coast_X),metric="haversine")

            #Query the k nearest coastline points for each point in the domain using the BallTree. Use dask map_blocks to issues with very large arrays. 
            print(f"INFO: Querying the {k} nearest coastline points for each point in the domain using a BallTree...")
            def query_block(block, tree, k):
                return tree.query(block, k, return_distance=False)

            X = np.deg2rad(
                        np.array(
                            [yy.flatten(),xx.flatten()]).T
                    )
            X_da = da.from_array(X, chunks=(50000, X.shape[1]))
            coast_ind = X_da.map_blocks(
                query_block,
                tree=coast_balltree,
                k=k,
                chunks=(X_da.chunks[0], (k,)),
                dtype=np.int64
            )
            coast_ind_3d = coast_ind.reshape((lat.shape[0], lon.shape[0], k))

            #Get the target coastline points for each point in the domain
            target_lon_coast = da.from_array(coast_lon)[coast_ind_3d.ravel()].reshape(coast_ind_3d.shape)
            target_lat_coast = da.from_array(coast_lat)[coast_ind_3d.ravel()].reshape(coast_ind_3d.shape)
            del coast_ind_3d

            #Repeat the 2d lat lon array k times.
            yy_rep = da.moveaxis(da.stack([da.from_array(yy)]*k,axis=0),0,-1).rechunk({0:-1,1:-1,2:latlon_chunk_size})
            xx_rep = da.moveaxis(da.stack([da.from_array(xx)]*k,axis=0),0,-1).rechunk({0:-1,1:-1,2:latlon_chunk_size})
            xx_t_rep = da.array(target_lon_coast).rechunk({0:-1,1:-1,2:latlon_chunk_size})
            yy_t_rep = da.array(target_lat_coast).rechunk({0:-1,1:-1,2:latlon_chunk_size})        

        print(f"INFO: Calculating distances and angles between coastline points and all other points, using arrays of shape {xx_t_rep.shape}...")

        #Calculate the distance and angle between coastal points and all other points using pyproj, then convert to complex space.
        if dist_method == "geod":

            geod = pyproj.Geod(ellps="WGS84")

            def calc_dist(lon1,lat1,lon2,lat2):
                fa,_,d = geod.inv(lon1,lat1,lon2,lat2)
                return d/1e3 * np.exp(1j * np.deg2rad(fa))
            
            stack = da.map_blocks(
                        calc_dist,
                        xx_t_rep,
                        yy_t_rep,
                        xx_rep,
                        yy_rep,
                        dtype=np.complex64,
                        meta=np.array((), dtype=np.complex64))

        elif dist_method == "haversine":

            stack = haversine_dist_bearing(xx_t_rep, yy_t_rep, xx_rep, yy_rep).astype(np.complex64)

        else:
            raise ValueError("Invalid distance method. Must be 'geod' or 'haversine'")

        del xx_t_rep, yy_t_rep, yy_rep, xx_rep
        
        #Move axes around for convenience later
        stack = da.moveaxis(stack, -1, 0)

        #Get back distance by taking absolute value
        stack_abs = da.abs(stack,dtype=np.float32)
        
        #Create an inverse distance weighting function
        weights = get_weights(stack_abs, p=4, q=2, R=R, slope=-1)

        #Take the weighted mean and convert complex numbers to an angle and magnitude
        print("INFO: Take the weighted mean and convert complex numbers to an angle and magnitude...")
        mean_angles = da.mean((weights*stack), axis=0)
        mean_abs = da.abs(mean_angles)
        mean_angles = da.angle(mean_angles)    

        #Flip the angles inside the coastline for convention, and convert range to 0 to 2*pi
        mean_angles = da.where(land_label==1,(mean_angles+np.pi) % (2*np.pi),mean_angles % (2*np.pi))

        #Calculate the weighted circular variance
        print("INFO: Calculating the sum of the weights...")
        total_weight = da.sum(weights, axis=0)
        print("INFO: Calculating variance...")
        variance = (1 - da.abs(da.sum( (weights/total_weight) * (stack / stack_abs), axis=0)))
        del stack, weights, total_weight

        #Calculate minimum distance to the coast
        print("INFO: Calculating minimum distance to the coast...")
        min_coast_dist = stack_abs.min(axis=0)

        #Convert angles to degrees, and from bearing to orientation of coastline.
        #Also create an xr dataarray object
        angle_da = xr.DataArray(da.rad2deg(mean_angles) - 90,coords={"lat":lat,"lon":lon})
        angle_da = xr.where(angle_da < 0, angle_da+360, angle_da)      

        #Convert variance and coast arrays to xr dataarrays
        var_da = xr.DataArray(variance,coords={"lat":lat,"lon":lon})
        coast = xr.DataArray(coast_label,coords={"lat":lat,"lon":lon})
        mean_abs = xr.DataArray(mean_abs,coords={"lat":lat,"lon":lon})
        mean_angles = xr.DataArray(mean_angles,coords={"lat":lat,"lon":lon})
        min_coast_dist = xr.DataArray(min_coast_dist,coords={"lat":lat,"lon":lon})

        #Create an xarray dataset
        angle_ds =  xr.Dataset({
            "angle":angle_da,
            "variance":var_da,
            "coast":coast,
            "min_coast_dist":min_coast_dist})

        #Attributes
        angle_ds["angle"] = angle_ds["angle"].assign_attrs(
            units = "degrees",
            long_name = "Angle of coastline orientation",
            description = "The angle of dominant coastline orientation in degrees from North. Points with a dominant north-south coastline with ocean to the east will have an angle of 0 degrees. The dominant coastline for each point is determined by the weighted mean of the angles between that point and all coastline points in the domain. The weighting function is an inverse parabola to distance R, then decreases by distance**4. The weights are set to zero at a distance of 2000 km, and are undefined at the coast."
            )
        
        angle_ds["variance"] = angle_ds["variance"].assign_attrs(
            units = "[0,1]",
            long_name = "Variance of coastline angles",
            description = "For each point, the variance of the coastline angles in the domain. This is a measure of how many coastlines are influencing a given point. A value of 0 indicates that coastlines are generally in agreement, and a value of 1 indicates that the point is influenced by coastlines in all directions."
            )
        
        angle_ds["coast"] = angle_ds["coast"].assign_attrs(
            units = "[0,1]",
            long_name = "Coastline mask",
            description = "A binary mask of the coastline determined from the land-sea mask. 1 indicates a coastline point, and 0 indicates a non-coastline point."
            )
        
        angle_ds["min_coast_dist"] = angle_ds["min_coast_dist"].assign_attrs(
            units = "km",
            long_name = "Minimum distance to the coast",
            description = "The minimum distance to the coast for each point in the domain."
            )
        
        #Do the interpolation across the coastline
        if interp_over_coastline:
            angle_ds = interpolate_angles(angle_ds)
            angle_ds = interpolate_variance(angle_ds)

            angle_ds["angle_interp"] = angle_ds["angle_interp"].assign_attrs(
                units = "degrees",
                long_name = "Interpolated coastline orientation",
                description = "The angle of dominant coastline orientation in degrees from North. Points with a dominant north-south coastline with ocean to the east will have an angle of 0 degrees. The dominant coastline for each point is determined by the weighted mean of the angles between that point and all coastline points in the domain. The weighting function is an inverse parabola to distance R, then decreases by distance**4. The weights are set to zero at a distance of 2000 km, and are undefined at the coast, where linear interpolation is then done."
                )
            
            angle_ds["variance_interp"] = angle_ds["variance_interp"].assign_attrs(
                units = "[0,1]",
                long_name = "Interpolated variance of coastline angles",
                description = "For each point, the variance of the coastline angles in the domain. This is a measure of how many coastlines are influencing a given point. A value of 0 indicates that coastlines are generally in agreement, and a value of 1 indicates that the point is influenced by coastlines in all directions. The variance is undefined at the coast, and here the variance is interpolated across the coastline."
                )
        
        angle_ds = angle_ds.assign_attrs(
            description = "Dataset of coastline angles and variance",
            acknowledgmements = "This method was developed with help from Ewan Short and Jarrah Harrison-Lofthouse.",
            R_km = str(R)
            )

    else:

        if path_to_load is not None:
            angle_ds = xr.open_dataset(path_to_load)
            if lat_slice is not None:
                angle_ds = angle_ds.sel(lat=lat_slice)
            if lon_slice is not None:
                angle_ds = angle_ds.sel(lon=lon_slice)
            save = False
        else:
            raise AttributeError("If not computing the angles, path_to_load needs to be specified")

    if save:
        angle_ds.to_zarr(path_to_save,mode="w")

    if smooth:
        angle_ds["angle_interp"] = smooth_angles(angle_ds["angle_interp"],sigma)

    return angle_ds

def interpolate_angles(angle_ds, restrict_to_coast=False):

    """
    From a dataset of coastline angles, interpolate across the coastline.

    This is used because the result of get_coastline_angle_kernel() is not defined along the coastline.

    Parameters
    ----------
    angle_ds : xarray.Dataset
        Dataset containing mean_abs, mean_angles and coast variables.
    restrict_to_coast : bool, optional
        If False (default), interpolated values are computed and kept everywhere (matching the
        original get_coastline_angle_kernel() behaviour, where NaNs only occur in a thin coastline
        band anyway). If True, interpolated values are only kept where angle_ds.coast==1, and set to
        NaN everywhere else. This matters for get_coastline_angle_kernel_global(), where NaNs can also
        occur over large regions with no coastline within the effective cutoff distance (e.g. tiles
        with no coastline at all, or interior/open-ocean pixels beyond r_eff) - for these points,
        scipy.interpolate.griddata() would otherwise fill in physically meaningless values blended
        from distant, unrelated coastlines. Restricting to coast==1 preserves the original intent of
        only filling in the thin undefined band directly at the coastline.
    """

    xx,yy = np.meshgrid(angle_ds.lon,angle_ds.lat)

    mean_complex = angle_ds.mean_abs * da.exp(1j*angle_ds.mean_angles)
    points = mean_complex.values.ravel()
    valid = ~np.isnan(points)
    points_valid = points[valid]
    xx_rav, yy_rav = xx.ravel(), yy.ravel()
    xxv = xx_rav[valid]
    yyv = yy_rav[valid]

    if restrict_to_coast:
        coast_mask = (angle_ds.coast.values==1)
        target_xx = xx[coast_mask]
        target_yy = yy[coast_mask]
        interpolated_at_coast = scipy.interpolate.griddata(
            np.stack([xxv, yyv]).T, points_valid, (target_xx, target_yy), method="linear")
        interpolated_angles = np.full(xx.shape, np.nan, dtype=np.complex128)
        interpolated_angles[coast_mask] = interpolated_at_coast
    else:
        interpolated_angles = scipy.interpolate.griddata(np.stack([xxv, yyv]).T, points_valid, (xx, yy), method="linear").reshape(xx.shape) 

    interpolated_angles = da.rad2deg(da.angle(interpolated_angles))
    interpolated_angle_da = xr.DataArray(interpolated_angles - 90,coords={"lat":angle_ds.lat,"lon":angle_ds.lon})
    interpolated_angle_da = xr.where(interpolated_angle_da < 0, interpolated_angle_da+360, interpolated_angle_da)  

    angle_ds = angle_ds.drop_vars(["mean_abs","mean_angles"])
    angle_ds["angle_interp"] = xr.where(angle_ds.coast==1,interpolated_angle_da,angle_ds["angle"])

    return angle_ds

def interpolate_variance(angle_ds, restrict_to_coast=False):

    """
    From a dataset of coastline variance, interpolate across the coastline.

    This is used because the result of get_coastline_angle_kernel() is not defined along the coastline.

    Parameters
    ----------
    angle_ds : xarray.Dataset
        Dataset containing variance and coast variables.
    restrict_to_coast : bool, optional
        See interpolate_angles(). If True, interpolated values are only kept where angle_ds.coast==1,
        and set to NaN everywhere else.
    """

    xx,yy = np.meshgrid(angle_ds.lon,angle_ds.lat)

    points = angle_ds.variance.values.ravel()
    valid = ~np.isnan(points)
    points_valid = points[valid]
    xx_rav, yy_rav = xx.ravel(), yy.ravel()
    xxv = xx_rav[valid]
    yyv = yy_rav[valid]

    if restrict_to_coast:
        coast_mask = (angle_ds.coast.values==1)
        target_xx = xx[coast_mask]
        target_yy = yy[coast_mask]
        interpolated_at_coast = scipy.interpolate.griddata(
            np.stack([xxv, yyv]).T, points_valid, (target_xx, target_yy), method="linear")
        interpolated_variance = np.full(xx.shape, np.nan)
        interpolated_variance[coast_mask] = interpolated_at_coast
    else:
        interpolated_variance = scipy.interpolate.griddata(np.stack([xxv, yyv]).T, points_valid, (xx, yy), method="linear").reshape(xx.shape)     

    interpolated_variance_da = xr.DataArray(interpolated_variance,dims=angle_ds.dims,coords=angle_ds.coords)

    angle_ds["variance_interp"] = xr.where(angle_ds.coast==1,interpolated_variance_da,angle_ds["variance"])

    return angle_ds

def aus2200_hybrid_height_calc(height_coord="rho"):

    """
    This function calculates model level heights for the AUS2200 model, using either the eta_rho and eta_theta coordinates.
    Model level heights are saved to disk as a zarr file, which can be used for interpolation of model data to the aus2200 height levels.
    
    #Input
    * height_coord: string - either "rho" or "theta". This determines which coordinate to use for the hybrid height calculation. The default is "rho", for wind data
    """

    #From ~access/umdir/vn13.8/ctldata/vert/vertlevs_L70_50t_20s_80km
    #This is a list of AUS2200 model levels and associated metadata, that will be used to reconstruct the hybrid height coordinate
    first_constant_r_rho_level= 62
    if height_coord == "rho":
        eta=np.array([0.6249999E-04,   0.3333333E-03,   0.8333333E-03,   0.1500000E-02,   0.2333333E-02,
            0.3333333E-02,   0.4500000E-02,   0.5833333E-02,   0.7333333E-02,   0.9000000E-02,
            0.1083333E-01,   0.1283333E-01,   0.1500000E-01,   0.1733333E-01,   0.1983333E-01,
            0.2250000E-01,   0.2533333E-01,   0.2833333E-01,   0.3150000E-01,   0.3483333E-01,
            0.3833333E-01,   0.4200000E-01,   0.4583333E-01,   0.4983333E-01,   0.5400000E-01,
            0.5833334E-01,   0.6283334E-01,   0.6750000E-01,   0.7233334E-01,   0.7733333E-01,
            0.8250000E-01,   0.8783333E-01,   0.9333333E-01,   0.9900000E-01,   0.1048333E+00,
            0.1108333E+00,   0.1170000E+00,   0.1233333E+00,   0.1298333E+00,   0.1365000E+00,
            0.1433333E+00,   0.1503334E+00,   0.1575020E+00,   0.1648455E+00,   0.1723789E+00,
            0.1801272E+00,   0.1881285E+00,   0.1964356E+00,   0.2051189E+00,   0.2142687E+00,
            0.2239982E+00,   0.2344463E+00,   0.2457803E+00,   0.2581997E+00,   0.2719388E+00,
            0.2872708E+00,   0.3045112E+00,   0.3240212E+00,   0.3462124E+00,   0.3715503E+00,
            0.4005586E+00,   0.4338236E+00,   0.4719992E+00,   0.5158110E+00,   0.5660614E+00,
            0.6236348E+00,   0.6895022E+00,   0.7647274E+00,   0.8504717E+00,   0.9480625E+00])
        
        #Load the atmosphere_hybrid_height_coordinate variable as levs
        var = xr.open_dataset(
            "/g/data/bs94/AUS2200/mjo-neutral2013/v1-0/1hr/ua/ua_AUS2200_mjo-neutral_1hrPt_201303011900-201303020000.nc",
            chunks={"lev": -1, "lat": {}, "lon": {}}
        )["ua"]
        levs = var.lev.values

    elif height_coord == "theta":
        eta=np.array([0.0000000E+00,   0.1250000E-03,   0.5416666E-03,   0.1125000E-02,   0.1875000E-02,
            0.2791667E-02,   0.3875000E-02,   0.5125000E-02,   0.6541667E-02,   0.8125000E-02,
            0.9875000E-02,   0.1179167E-01,   0.1387500E-01,   0.1612500E-01,   0.1854167E-01,
            0.2112500E-01,   0.2387500E-01,   0.2679167E-01,   0.2987500E-01,   0.3312500E-01,
            0.3654167E-01,   0.4012500E-01,   0.4387500E-01,   0.4779167E-01,   0.5187500E-01,
            0.5612501E-01,   0.6054167E-01,   0.6512500E-01,   0.6987500E-01,   0.7479167E-01,
            0.7987500E-01,   0.8512500E-01,   0.9054167E-01,   0.9612500E-01,   0.1018750E+00,
            0.1077917E+00,   0.1138750E+00,   0.1201250E+00,   0.1265417E+00,   0.1331250E+00,
            0.1398750E+00,   0.1467917E+00,   0.1538752E+00,   0.1611287E+00,   0.1685623E+00,
            0.1761954E+00,   0.1840590E+00,   0.1921980E+00,   0.2006732E+00,   0.2095645E+00,
            0.2189729E+00,   0.2290236E+00,   0.2398690E+00,   0.2516917E+00,   0.2647077E+00,
            0.2791699E+00,   0.2953717E+00,   0.3136506E+00,   0.3343919E+00,   0.3580330E+00,
            0.3850676E+00,   0.4160496E+00,   0.4515977E+00,   0.4924007E+00,   0.5392213E+00,
            0.5929016E+00,   0.6543679E+00,   0.7246365E+00,   0.8048183E+00,   0.8961251E+00,
            0.1000000E+01])

        #Load the atmosphere_hybrid_height_coordinate variable as levs
        var = xr.open_dataset(
            "/g/data/bs94/AUS2200/mjo-neutral2013/v1-0/1hr/hus/hus_AUS2200_mjo-neutral_1hrPt_201303011900-201303020000.nc",
            chunks={"lev": -1, "lat": {}, "lon": {}}
        )["hus"]
        levs = var.lev.values
    else:
        raise ValueError("height_coord must be either 'rho' or 'theta'")        
    

    #Load the orography file
    orog = xr.open_dataset("/g/data/bs94/AUS2200/mjo-neutral2013/v1-0/fx/orog/orog_AUS2200_mjo-neutral_fx.nc")

    #Calculate C 
    C = (1 - eta / eta[first_constant_r_rho_level-1])**2
    C[first_constant_r_rho_level:] = 0

    #Z will be of shape lat,lon,lev, so repeat C over lat/lon dimensions
    C_repeated = np.repeat(
            np.repeat(
            C[np.newaxis,np.newaxis,0:len(levs)],
            orog.orog.shape[0],
            axis=0),
        orog.orog.shape[1],
        axis=1
    )

    #And repeat orography over the level dimension
    orog_repeated = np.repeat(
        orog.orog.values[:,:,np.newaxis],
        len(levs),
        axis=2)
    
    #Calculate the height above sea level
    Z = levs + C_repeated * orog_repeated

    #Convert to height above ground level and assign to a chunked dataarray
    Z_agl_da = xr.DataArray(Z - orog_repeated,
                dims=["lat","lon","lev"],
                coords={"lat":orog.lat,"lon":orog.lon,"lev":var.lev}).chunk({
        "lev":-1,
        "lon":var.chunksizes["lon"][0],
        "lat":var.chunksizes["lat"][0]})

    #Assign attributes and save to disk
    ds = xr.Dataset({"Z_agl":Z_agl_da.assign_attrs(
        {"description":"Height above surface for the AUS2200 grid",
        "units":"m"}
        )})
    ds.to_zarr("/g/data/ng72/ab4502/sea_breeze_detection/aus2200_z_agl_"+height_coord+".zarr",mode="w")    

    return ds

def haversine_dist_bearing(lon1, lat1, lon2, lat2, R=6371.0088):

    """
    Vectorized haversine great-circle distance and initial bearing between two sets of lon/lat points.

    This is an approximate (spherical-Earth) replacement for pyproj.Geod.inv, intended to be much
    faster when applied elementwise/vectorized over large arrays (e.g. within a dask map_blocks call),
    at the cost of ellipsoidal accuracy (which is not required here, since results already feed into
    an approximate inverse-distance weighting scheme).

    Parameters
    ----------
    lon1, lat1 : array_like
        Longitude/latitude of the first set of points, in degrees.
    lon2, lat2 : array_like
        Longitude/latitude of the second set of points, in degrees.
    R : float, optional
        Radius of the Earth in km. Default is the mean radius 6371.0088 km.

    Returns
    -------
    complex array_like
        Distance (km) multiplied by exp(i*bearing), where bearing is the initial bearing (radians,
        clockwise from north) from point 1 to point 2. This matches the convention used by calc_dist()
        in get_coastline_angle_kernel().
    """

    lon1r = np.deg2rad(lon1)
    lat1r = np.deg2rad(lat1)
    lon2r = np.deg2rad(lon2)
    lat2r = np.deg2rad(lat2)

    dlon = lon2r - lon1r
    dlat = lat2r - lat1r

    a = np.sin(dlat/2)**2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    d = R * c

    bearing = np.arctan2(
        np.sin(dlon) * np.cos(lat2r),
        np.cos(lat1r) * np.sin(lat2r) - np.sin(lat1r) * np.cos(lat2r) * np.cos(dlon)
        )

    return d * np.exp(1j * bearing)

def solve_effective_cutoff(R, p=4, slope=-1, threshold=1e-3):

    """
    Analytically solve for the effective cutoff distance (km) beyond which get_weights() returns
    values below a given threshold, using the outer (x>R) branch of the weighting function:
        y = m1 * (x/R)**(-p), with m1 = -slope/p

    Solving y(r_eff) = threshold for r_eff gives:
        r_eff = R * (m1/threshold)**(1/p)

    Parameters
    ----------
    R : float
        The distance (km) at which the weighting function changes from 1/p to 1/q (see get_weights).
    p : float, optional
        Inverse power used to decrease weights after distance R. Default is 4.
    slope : float, optional
        Slope of the weighting function at x=R. Default is -1.
    threshold : float, optional
        The weight value below which contributions are considered negligible. Default is 1e-3.

    Returns
    -------
    float
        The effective cutoff distance (km).
    """

    m1 = -slope/p
    r_eff = R * (m1/threshold)**(1/p)

    return r_eff

def estimate_k(dx_km, r_eff, safety_factor=3, max_k=1000, min_k=50):

    """
    Estimate a reasonable number of nearest coastline points (k) to use in get_coastline_angle_kernel(),
    based on the expected number of coastline points within the effective weighting cutoff distance
    (r_eff), rather than scaling naively with grid spacing alone.

    Since a coastline is approximately a 1D curve, the number of coastline grid points per km of
    coastline is roughly 1/dx_km. The number of coastline points expected within a radius r_eff is
    then approximately (1/dx_km) * r_eff, inflated by a safety factor to account for non-straight/
    curved coastlines, and bounded by [min_k, max_k] to guard against degenerate or excessive values.

    Parameters
    ----------
    dx_km : float
        Approximate grid spacing in km.
    r_eff : float
        Effective cutoff distance (km), e.g. from solve_effective_cutoff().
    safety_factor : float, optional
        Multiplicative safety factor to account for coastline curvature. Default is 3.
    max_k : int, optional
        Upper bound on k, to bound memory usage regardless of resolution. Default is 1000.
    min_k : int, optional
        Lower bound on k. Default is 50.

    Returns
    -------
    int
        Estimated value of k.
    """

    coastline_points_per_km = 1 / dx_km
    k = int(coastline_points_per_km * r_eff * safety_factor)
    k = int(np.clip(k, min_k, max_k))

    return k

def _get_tile_bounds(lon_min, lon_max, lat_min, lat_max, tile_size=10):

    """
    Generate a list of (lon_slice, lat_slice) tuples tiling the domain [lon_min,lon_max] x
    [lat_min,lat_max] into tile_size x tile_size degree boxes.
    """

    lon_edges = np.arange(lon_min, lon_max, tile_size)
    lat_edges = np.arange(lat_min, lat_max, tile_size)

    tiles = []
    for lo in lon_edges:
        for la in lat_edges:
            lon_slice = slice(lo, min(lo+tile_size, lon_max))
            lat_slice = slice(la, min(la+tile_size, lat_max))
            tiles.append((lon_slice, lat_slice))

    return tiles

def _compute_coastline_angle_tile(lsm_tile, core_lon_slice, core_lat_slice, R, k, latlon_chunk_size, r_eff):

    """
    Compute coastline angle/variance/min-distance fields for a single tile+buffer land-sea mask
    (lsm_tile), then crop the result to the tile's core (non-buffered) region.

    If the tile (including its buffer) contains no coastline (i.e. is entirely land or entirely sea),
    NaNs are written for the core region instead of computing distances - these will later be filled in
    by a global interpolation step (interpolate_angles/interpolate_variance) using nearby valid tiles.

    If the tile contains a mix of land and sea but find_boundaries() still yields no coastline points,
    this indicates a bug and an error is raised.

    Returns an xr.Dataset (cropped to the core tile) with variables: mean_abs, mean_angles, variance,
    coast, min_coast_dist.
    """

    lon = lsm_tile.lon.values
    lat = lsm_tile.lat.values

    coast_label = find_boundaries(lsm_tile.values)*1
    land_label = lsm_tile.values

    has_land = np.any(land_label==1)
    has_sea = np.any(land_label==0)
    n_coast = coast_label.sum()

    core = dict(lon=core_lon_slice, lat=core_lat_slice)

    if n_coast == 0:
        if has_land and has_sea:
            raise RuntimeError(
                "Tile contains both land and sea pixels but find_boundaries() found no coastline. "
                "This likely indicates a bug (e.g. an isolated single-pixel island/strait at the tile edge)."
                )
        #Pure land or pure sea tile: no coastline influence computable within this tile+buffer.
        #Write NaNs for the core region; these get filled in later via global interpolation.
        nan_da = xr.DataArray(
            np.full((len(lat), len(lon)), np.nan, dtype=np.float32),
            coords={"lat":lat, "lon":lon})
        coast_da = xr.DataArray(coast_label, coords={"lat":lat, "lon":lon})
        tile_ds = xr.Dataset({
            "mean_abs": nan_da,
            "mean_angles": nan_da,
            "variance": nan_da,
            "coast": coast_da,
            "min_coast_dist": nan_da,
            })
        return tile_ds.sel(**core)

    xx, yy = np.meshgrid(lon, lat)
    xx = xx.astype(np.float32)
    yy = yy.astype(np.float32)

    #NOTE: Tiles are small enough (tile_size + buffer) that plain NumPy broadcasting is used here
    #instead of dask.array. This avoids building a nested dask task graph (stack/moveaxis/rechunk)
    #inside what is already a single task submitted to the distributed client - that nesting was
    #observed to generate large numbers of small transpose/rechunk tasks for little benefit, since
    #the result is immediately computed anyway. latlon_chunk_size is therefore unused in this tiled
    #path (retained as a parameter for API/signature consistency with get_coastline_angle_kernel).

    if k == 0:
        xl, yl = np.where(coast_label)
        yy_t = yy[xl, yl]          #shape (n_coast,)
        xx_t = xx[xl, yl]          #shape (n_coast,)
        #Broadcast coastline points (axis 0) against the full tile grid (axes 1,2)
        xx_t_rep = xx_t[:, None, None]
        yy_t_rep = yy_t[:, None, None]
        xx_rep = xx[None, :, :]
        yy_rep = yy[None, :, :]
    else:
        coast_x, coast_y = np.where(coast_label)
        coast_lon = lon[coast_y]
        coast_lat = lat[coast_x]
        coast_X = np.array([coast_lat, coast_lon]).T
        k_eff = min(k, coast_X.shape[0])
        coast_kdt = scipy.spatial.KDTree(coast_X)
        _, coast_ind = coast_kdt.query(np.array([yy.flatten(), xx.flatten()]).T, k_eff)
        if k_eff == 1:
            coast_ind = coast_ind[:, None]
        target_lon_coast = coast_lon[coast_ind.reshape((lat.shape[0], lon.shape[0]) + (k_eff,))]
        target_lat_coast = coast_lat[coast_ind.reshape((lat.shape[0], lon.shape[0]) + (k_eff,))]

        #Move the k dimension to the front: (k_eff, n_lat, n_lon)
        xx_t_rep = np.moveaxis(target_lon_coast, -1, 0)
        yy_t_rep = np.moveaxis(target_lat_coast, -1, 0)
        xx_rep = xx[None, :, :]
        yy_rep = yy[None, :, :]

    stack = haversine_dist_bearing(xx_t_rep, yy_t_rep, xx_rep, yy_rep).astype(np.complex64)
    del xx_t_rep, yy_t_rep, yy_rep, xx_rep

    stack_abs = np.abs(stack).astype(np.float32)

    weights = get_weights(stack_abs, p=4, q=2, R=R, slope=-1)#, r=r_eff)

    mean_angles_c = np.mean((weights*stack), axis=0)
    mean_abs = np.abs(mean_angles_c)
    mean_angles = np.angle(mean_angles_c)
    mean_angles = np.where(land_label==1, (mean_angles+np.pi) % (2*np.pi), mean_angles % (2*np.pi))

    total_weight = np.sum(weights, axis=0)
    variance = (1 - np.abs(np.sum((weights/total_weight) * (stack / stack_abs), axis=0)))
    min_coast_dist = stack_abs.min(axis=0)
    del stack, weights, total_weight, stack_abs

    #get_weights() returns 0 (not NaN) for distances beyond r_eff. If a pixel's k nearest coastline
    #points (or, for k=0, ALL coastline points in the tile) are beyond r_eff, every weight for that
    #pixel is 0, so mean_angles_c (an unnormalized weighted sum, i.e. not divided by total_weight)
    #comes out as exactly 0 rather than NaN. That would otherwise look like a valid (but meaningless)
    #zero-magnitude/zero-angle result, and would NOT be excluded by the ~np.isnan() mask used in
    #interpolate_angles()/interpolate_variance(), silently polluting the global griddata interpolation
    #with bogus points. Explicitly mask these out as NaN here, so they get properly filled in later via
    #global interpolation instead (consistent with how variance already naturally becomes NaN via 0/0).
    if k is None:
        no_coast_in_range = min_coast_dist > r_eff
        mean_abs = np.where(no_coast_in_range, np.nan, mean_abs)
        mean_angles = np.where(no_coast_in_range, np.nan, mean_angles)
        variance = np.where(no_coast_in_range, np.nan, variance)

    tile_ds = xr.Dataset({
        "mean_abs": xr.DataArray(mean_abs, coords={"lat":lat, "lon":lon}),
        "mean_angles": xr.DataArray(mean_angles, coords={"lat":lat, "lon":lon}),
        "variance": xr.DataArray(variance, coords={"lat":lat, "lon":lon}),
        "coast": xr.DataArray(coast_label, coords={"lat":lat, "lon":lon}),
        "min_coast_dist": xr.DataArray(min_coast_dist, coords={"lat":lat, "lon":lon}),
        })

    return tile_ds.sel(**core)

def get_coastline_angle_kernel_global(lsm, zarr_path, R=20, tile_size=10, k=None, latlon_chunk_size=10,
                                       threshold=1e-3, safety_factor=3, max_k=1000, min_k=50,
                                       client=None, smooth=False, sigma=4):

    """
    Memory- and compute-efficient version of get_coastline_angle_kernel(), designed for very large
    (e.g. global, 4km resolution) land-sea masks. Processes the domain in tile_size x tile_size degree
    tiles (each with a buffer sized to the effective weighting cutoff distance), computes coastline
    angle/variance/min-distance fields per tile in parallel (via a dask distributed Client, e.g. inside
    a single large PBS job), and writes results into a pre-allocated zarr store using region writes.

    After all tiles are processed, a single global interpolation step (using scipy.interpolate.griddata,
    as in interpolate_angles()/interpolate_variance()) fills in points left undefined at/near coastlines
    and within tiles that had no coastline at all.

    The function works as follow:
    1. Calculate the effective cutoff distance (r_eff) based on R, p, slope, and threshold, where the distance no longer contributes significantly to the weighting function.
    2. Estimate the number of nearest coastline points (k) to use based on the grid spacing and r_eff, unless k is explicitly provided.
    3. Divide the domain into tiles of size tile_size x tile_size degrees, with a buffer around each tile to account for the effective cutoff distance.
    4. For each tile, compute the coastline angle/variance/min-distance fields using _compute_coastline_angle_tile(), and write the results to the pre-allocated zarr store at zarr_path.
    5. After all tiles are processed, read the zarr store back into an xarray.Dataset and perform global interpolation to fill in any undefined coastline points.

    Parameters
    ----------
    lsm : xarray.DataArray
        Binary global (or large-domain) land-sea mask with "lat" and "lon" coordinates.
    zarr_path : str
        Path to write the output zarr store to.
    R : float, optional
        Distance (km) at which the weighting function changes from 1/p to 1/q. Default is 20.
    tile_size : float, optional
        Size (degrees) of each lat/lon tile. Default is 10.
    k : int or None, optional
        Number of nearest coastline points to use per tile. k=0 uses all coastline points within the
        tile+buffer. k=None (default) estimates k automatically based on coastline point density and
        the effective cutoff distance (see estimate_k()). An integer value overrides both.
    latlon_chunk_size : int, optional
        Chunk size over lat/lon for the per-tile dask computation. Default is 10.
    threshold : float, optional
        Weight threshold used to solve for the effective cutoff distance (see solve_effective_cutoff()).
        Default is 1e-3.
    safety_factor, max_k, min_k : see estimate_k().
    client : dask.distributed.Client, optional
        An existing dask distributed client to submit tile tasks to. If None, tiles are processed
        serially in-process (useful for testing on small domains).
    smooth : bool, optional
        Whether to smooth the final interpolated angle field with a Gaussian filter. Default is False.
    sigma : float, optional
        Sigma for the Gaussian smoothing filter, if smooth is True. Default is 4.

    Returns
    -------
    xarray.Dataset
        The final dataset, as read back from the zarr store at zarr_path, with the same variables as
        get_coastline_angle_kernel(): angle, variance, coast, min_coast_dist, angle_interp,
        variance_interp.

    Notes
    -----
    - Tile buffers are sized using the effective cutoff distance at the equator (worst case in degrees),
      since this method is not intended to handle polar distortion specially.
    - Zarr chunking is aligned to tile boundaries to avoid concurrent write conflicts between tiles.
    """

    assert np.isin([0,1], np.unique(lsm)).all(), "Land-sea mask must be binary"
    warnings.simplefilter("ignore")

    #IMPORTANT: Force lsm into memory (plain NumPy-backed) up front. If lsm is still a dask-backed
    #DataArray (e.g. loaded via open_dataset/open_zarr with chunks), then every lsm.sel(...) +
    #.values call inside _process_and_write_tile/_compute_coastline_angle_tile - which run as a
    #single task already submitted to the distributed client - would trigger a *nested* dask compute
    #on the original chunked array, spawning many small "getitem"/"finalize" tasks per tile. Loading
    #once here (a single, one-off compute) avoids that entirely, since all per-tile slicing then
    #becomes plain in-memory NumPy indexing with no associated dask tasks.
    if hasattr(lsm.data, "dask"):
        print("INFO: lsm is dask-backed, calling .load() once before tiling to avoid nested per-tile dask graphs")
        lsm = lsm.load()

    lon = lsm.lon.values
    lat = lsm.lat.values
    dx_deg = np.abs(lon[1]-lon[0])
    dx_km = dx_deg * 100 #Approx km per degree at equator

    r_eff = solve_effective_cutoff(R, p=4, slope=-1, threshold=threshold)
    buffer_deg = r_eff / 100 #Approx degrees per km at equator (worst case)

    if k is None:
        k = estimate_k(dx_km, r_eff, safety_factor=safety_factor, max_k=max_k, min_k=min_k)
        print(f"INFO: k not specified, using k={k} based on coastline density within r_eff={r_eff:.1f} km")

    lon_min, lon_max = float(lon.min()), float(lon.max())
    lat_min, lat_max = float(lat.min()), float(lat.max())
    tile_bounds = _get_tile_bounds(lon_min, lon_max, lat_min, lat_max, tile_size=tile_size)

    #Pre-allocate the zarr store with NaN-filled template data, chunked to match tile boundaries
    tile_n_lon = int(np.round(tile_size / dx_deg))
    tile_n_lat = int(np.round(tile_size / dx_deg))
    template = xr.Dataset({
        "mean_abs": xr.DataArray(da.full((len(lat), len(lon)), np.nan, dtype=np.float32,
                                          chunks=(tile_n_lat, tile_n_lon)), coords={"lat":lat, "lon":lon}),
        "mean_angles": xr.DataArray(da.full((len(lat), len(lon)), np.nan, dtype=np.float32,
                                             chunks=(tile_n_lat, tile_n_lon)), coords={"lat":lat, "lon":lon}),
        "variance": xr.DataArray(da.full((len(lat), len(lon)), np.nan, dtype=np.float32,
                                          chunks=(tile_n_lat, tile_n_lon)), coords={"lat":lat, "lon":lon}),
        "coast": xr.DataArray(da.zeros((len(lat), len(lon)), dtype=np.int8,
                                        chunks=(tile_n_lat, tile_n_lon)), coords={"lat":lat, "lon":lon}),
        "min_coast_dist": xr.DataArray(da.full((len(lat), len(lon)), np.nan, dtype=np.float32,
                                                chunks=(tile_n_lat, tile_n_lon)), coords={"lat":lat, "lon":lon}),
        })
    template.to_zarr(zarr_path, compute=False, mode="w")
    print(f"INFO: Pre-allocating zarr store at {zarr_path} with tile chunks of {tile_n_lat} x {tile_n_lon} pixels")

    def _process_and_write_tile(lon_slice, lat_slice, lsm):
        buf_lon_slice = slice(lon_slice.start - buffer_deg, lon_slice.stop + buffer_deg)
        buf_lat_slice = slice(lat_slice.start - buffer_deg, lat_slice.stop + buffer_deg)
        lsm_tile = lsm.sel(lon=buf_lon_slice, lat=buf_lat_slice)

        if lsm_tile.lon.size == 0 or lsm_tile.lat.size == 0:
            return None

        tile_ds = _compute_coastline_angle_tile(
            lsm_tile, lon_slice, lat_slice, R=R, k=k, latlon_chunk_size=latlon_chunk_size, r_eff=r_eff)

        if tile_ds.lon.size == 0 or tile_ds.lat.size == 0:
            return None

        lon_idx = np.searchsorted(lon, tile_ds.lon.values)
        lat_idx = np.searchsorted(lat, tile_ds.lat.values)
        region = {
            "lon": slice(int(lon_idx[0]), int(lon_idx[-1])+1),
            "lat": slice(int(lat_idx[0]), int(lat_idx[-1])+1),
            }
        tile_ds.to_zarr(zarr_path, region=region)
        return True

    if client is not None:
        #Scatter lsm once so it isn't re-serialized/re-sent with every task submission
        [lsm_future] = client.scatter([lsm], broadcast=True)
        futures = [client.submit(_process_and_write_tile, lon_slice, lat_slice, lsm_future)
                   for lon_slice, lat_slice in tile_bounds]
        client.gather(futures)
    else:
        for lon_slice, lat_slice in tile_bounds:
            _process_and_write_tile(lon_slice, lat_slice, lsm)

    #Global interpolation step: fill in undefined (NaN) points across the coastline and within
    #tiles that had no coastline, using scipy.interpolate.griddata over the full (small, 2D) arrays.
    angle_ds = xr.open_zarr(zarr_path)

    angle_da = xr.DataArray(np.rad2deg(angle_ds["mean_angles"].values) - 90,
                             coords={"lat":lat, "lon":lon})
    angle_da = xr.where(angle_da < 0, angle_da+360, angle_da)
    angle_ds["angle"] = angle_da

    #restrict_to_coast=True: only fill in angle_interp/variance_interp at coast==1 pixels (matching
    #the original intent of interpolating across the thin undefined coastline band), rather than at
    #every NaN pixel - which here would also include whole tiles with no coastline and interior/
    #open-ocean pixels beyond the effective cutoff distance (see _compute_coastline_angle_tile()).
    angle_ds = interpolate_angles(angle_ds, restrict_to_coast=True)
    angle_ds = interpolate_variance(angle_ds, restrict_to_coast=True)

    angle_ds["angle"] = angle_ds["angle"].assign_attrs(
        units="degrees",
        long_name="Angle of coastline orientation",
        description="The angle of dominant coastline orientation in degrees from North, computed via tiled processing for large/global domains."
        )
    angle_ds["variance"] = angle_ds["variance"].assign_attrs(
        units="[0,1]",
        long_name="Variance of coastline angles"
        )
    angle_ds["coast"] = angle_ds["coast"].assign_attrs(
        units="[0,1]",
        long_name="Coastline mask"
        )
    angle_ds["min_coast_dist"] = angle_ds["min_coast_dist"].assign_attrs(
        units="km",
        long_name="Minimum distance to the coast"
        )
    angle_ds = angle_ds.assign_attrs(
        description="Dataset of coastline angles and variance, computed via tiled processing for large/global domains",
        R_km=str(R),
        k=str(k),
        r_eff_km=str(r_eff),
        tile_size_deg=str(tile_size)
        )

    if smooth:
        angle_ds["angle_interp"] = smooth_angles(angle_ds["angle_interp"], sigma)

    angle_ds[["angle","variance","coast","min_coast_dist","angle_interp","variance_interp"]].to_zarr(
        zarr_path, mode="a")

    return angle_ds
