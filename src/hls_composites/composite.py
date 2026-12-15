"""Composite creation: masking, median-EVI2 selection, aggregation."""

from collections.abc import Callable
from datetime import date
from functools import partial
from typing import Literal

import dask.array as da
import numpy as np
import rasterio
import rioxarray
import xarray as xr
from dask.base import tokenize
from dask.delayed import delayed
from rasterio.windows import Window

from hls_composites.bands import (
    DEFAULT_BANDS,
    FMASK,
    QA_FILL,
    SPEC_BY_BAND,
    Band,
    BandSpec,
)
from hls_composites.indices import DEFAULT_INDICES, SELECTION_INDEX, Index
from hls_composites.models import Granule
from hls_composites.outputs import DOY, VALID_COUNT, output_bands

CompositeOutput = Literal["indexes", "bands"]
"""Which quantity a composite is built over: spectral indices or raw bands."""

QA_BIT = {
    "cirrus": 0,
    "cloud": 1,
    "adj_cloud": 2,
    "cloud_shadow": 3,
    "snowice": 4,
    "water": 5,
    "aerosol_low": 6,
    "aerosol_high": 7,
}


def asset_url(granule: Granule, band: BandSpec) -> str:
    """Build the URI or local path of one band asset of a granule.

    Parameters
    ----------
    granule : Granule
        Granule to build the asset URL for.
    band : Band
        Band to build the asset URL for.

    Returns
    -------
    str
        The band's GeoTIFF asset, under `granule.path`.
    """
    band_code = band.code[granule.satellite]
    return f"{granule.path}.{band_code}.tif"


def compute_out_of_range_mask(bands: dict[BandSpec, np.ndarray]) -> np.ndarray:
    """Flag observations outside each band's valid range, if any.

    Checked on raw digital numbers, before `Band.scale` is applied --
    `valid_range` is expressed in the same units as the raw data.

    Parameters
    ----------
    bands : dict of Band to numpy.ndarray
        Band stacks, each shaped `(T, Y, X)`, keyed by the `Band` they
        belong to. Bands with `valid_range=(None, None)` (see `Band`,
        the default) are not checked.

    Returns
    -------
    numpy.ndarray
        Boolean mask, shaped `(T, Y, X)`, True where any checked band
        is outside its `valid_range`.
    """
    template = next(iter(bands.values()))
    mask = np.zeros_like(template, dtype=bool)
    for band, arr in bands.items():
        lo, hi = band.valid_range
        if lo is not None:
            mask |= arr < lo
        if hi is not None:
            mask |= arr > hi
    return mask


def compute_basic_mask(
    bands: dict[BandSpec, np.ndarray], fmask: np.ndarray
) -> np.ndarray:
    """Flag cloud, shadow, fill, and out-of-range observations.

    Parameters
    ----------
    bands : dict of Band to numpy.ndarray
        Band stacks, each shaped `(T, Y, X)` (see `compute_out_of_range_mask`).
    fmask : numpy.ndarray
        Fmask QA band stack, shaped `(T, Y, X)`.

    Returns
    -------
    numpy.ndarray
        Boolean mask, shaped `(T, Y, X)`, True where an observation is
        cloud, adjacent-cloud, cloud-shadow, fill, or outside a band's
        valid range.
    """
    cloud = (fmask & (1 << QA_BIT["cloud"])) > 0
    adj_cloud = (fmask & (1 << QA_BIT["adj_cloud"])) > 0
    cloud_shadow = (fmask & (1 << QA_BIT["cloud_shadow"])) > 0
    fill = fmask == QA_FILL
    out_of_range = compute_out_of_range_mask(bands)
    return cloud | adj_cloud | cloud_shadow | fill | out_of_range


def compute_bad_pixel_mask(
    bands: dict[BandSpec, np.ndarray], fmask: np.ndarray
) -> np.ndarray:
    """Flag observations excluded from compositing, aerosol included.

    Extends `compute_basic_mask` with a conditional high-aerosol rule: a
    high-aerosol observation is excluded only if a low/moderate-aerosol
    alternative exists elsewhere in that pixel's temporal stack, to avoid
    manufacturing data holes.

    Parameters
    ----------
    bands : dict of Band to numpy.ndarray
        Band stacks, each shaped `(T, Y, X)` (see `compute_out_of_range_mask`).
    fmask : numpy.ndarray
        Fmask QA band stack, shaped `(T, Y, X)`.

    Returns
    -------
    numpy.ndarray
        Boolean mask, shaped `(T, Y, X)`, True where an observation is
        excluded from compositing.
    """
    basic = compute_basic_mask(bands, fmask)
    is_high_aerosol = ((fmask & (1 << QA_BIT["aerosol_high"])) > 0) & (
        (fmask & (1 << QA_BIT["aerosol_low"])) > 0
    )
    is_low_mod_aerosol = ~is_high_aerosol & ~basic
    any_low_mod_available = np.any(is_low_mod_aerosol, axis=0)
    return basic | (is_high_aerosol & any_low_mod_available)


def compute_all_nan_mask(bad_pixel_mask: np.ndarray) -> np.ndarray:
    """Flag pixels with no valid observation in the temporal stack.

    Parameters
    ----------
    bad_pixel_mask : numpy.ndarray
        Boolean mask, shaped `(T, Y, X)` (see `compute_bad_pixel_mask`).

    Returns
    -------
    numpy.ndarray
        Boolean mask, shaped `(Y, X)`, True where every timestep at
        that pixel is excluded.
    """
    return np.all(bad_pixel_mask, axis=0)


def to_reflectance(
    digital_numbers: dict[BandSpec, np.ndarray], bands: tuple[Band, ...]
) -> dict[Band, np.ndarray]:
    """Scale the requested bands' digital numbers to physical reflectance.

    Parameters
    ----------
    digital_numbers : dict of BandSpec to numpy.ndarray
        Raw band stacks, shaped `(T, Y, X)`, keyed by their `BandSpec`.
    bands : tuple of Band
        Spectral bands to convert, e.g. an `Index`'s `bands`.

    Returns
    -------
    dict of Band to numpy.ndarray
        `float32` reflectance stacks keyed by spectral `Band`, ready to
        pass to an `Index`.
    """
    return {
        band: digital_numbers[SPEC_BY_BAND[band]].astype(np.float32)
        * SPEC_BY_BAND[band].scale
        for band in bands
    }


def spatial_coverage(valid_count: np.ndarray) -> float:
    """Percentage of pixels with at least one contributing observation.

    Every product layer shares one mask, so this is the granule's coverage
    whichever layer it is measured from.
    """
    covered = int(np.count_nonzero(valid_count != VALID_COUNT.nodata))
    return 100 * covered / valid_count.size


def _nan_reduce(reduction: Callable[..., np.ndarray], stack: np.ndarray) -> np.ndarray:
    """Reduce over the time axis, leaving a pixel with no values NaN.

    A pixel can be empty without being masked -- an index is NaN wherever its
    denominator and numerator both vanish -- so emptiness is measured from the
    stack rather than taken from a mask.

    Parameters
    ----------
    reduction : callable
        A NaN-aware reduction taking `axis`, e.g. `numpy.nanstd`.
    stack : numpy.ndarray
        Values shaped `(T, Y, X)`. Mutated at `stack[0]`, where the caller
        already owns a copy.

    Returns
    -------
    numpy.ndarray
        The reduction over axis 0, NaN where the pixel had no values.
    """
    empty = np.all(np.isnan(stack), axis=0)
    stack[0] = np.where(empty, 0.0, stack[0])
    with np.errstate(all="ignore"):
        result = reduction(stack, axis=0)
    result[empty] = np.nan
    return result


def select_best_index(
    evi2: np.ndarray, bad_pixel_mask: np.ndarray, all_nan_mask: np.ndarray
) -> np.ndarray:
    """Pick the observation whose EVI2 is closest to the per-pixel median.

    Parameters
    ----------
    evi2 : numpy.ndarray
        EVI2 values, shaped `(T, Y, X)` (see `compute_evi2`).
    bad_pixel_mask : numpy.ndarray
        Boolean mask, shaped `(T, Y, X)` (see `compute_bad_pixel_mask`).
    all_nan_mask : numpy.ndarray
        Boolean mask, shaped `(Y, X)` (see `compute_all_nan_mask`).

    Returns
    -------
    numpy.ndarray
        `int16` array, shaped `(Y, X)`, with the chosen timestep index
        per pixel. Pixels in `all_nan_mask` get index 0.
    """
    evi2_masked = evi2.copy()
    evi2_masked[bad_pixel_mask] = np.nan
    target = _nan_reduce(np.nanmedian, evi2_masked)
    with np.errstate(all="ignore"):
        diff = np.abs(evi2_masked - target)
    diff[np.isnan(diff)] = 1e9
    idx = np.argmin(diff, axis=0).astype(np.int16)
    idx[all_nan_mask] = 0
    return idx


def composite_band(
    values: np.ndarray, best_idx: np.ndarray, all_nan_mask: np.ndarray, nodata: int
) -> np.ndarray:
    """Select each pixel's band value at its chosen observation index.

    Parameters
    ----------
    values : numpy.ndarray
        Band values, shaped `(T, Y, X)`.
    best_idx : numpy.ndarray
        Chosen timestep index per pixel, shaped `(Y, X)` (see
        `select_best_index`).
    all_nan_mask : numpy.ndarray
        Boolean mask, shaped `(Y, X)` (see `compute_all_nan_mask`).
    nodata : int
        Fill value for pixels in `all_nan_mask`.

    Returns
    -------
    numpy.ndarray
        Composite band values, shaped `(Y, X)`.
    """
    chosen = np.take_along_axis(values, best_idx[None, :, :], axis=0)[0]
    return np.where(all_nan_mask, nodata, chosen)


def band_std(
    values: np.ndarray, bad_pixel_mask: np.ndarray, all_nan_mask: np.ndarray
) -> np.ndarray:
    """Compute the per-pixel standard deviation across valid observations.

    Parameters
    ----------
    values : numpy.ndarray
        Band values, shaped `(T, Y, X)`.
    bad_pixel_mask : numpy.ndarray
        Boolean mask, shaped `(T, Y, X)` (see `compute_bad_pixel_mask`).
    all_nan_mask : numpy.ndarray
        Boolean mask, shaped `(Y, X)` (see `compute_all_nan_mask`).

    Returns
    -------
    numpy.ndarray
        `float32` standard deviation per pixel, shaped `(Y, X)`. Pixels
        in `all_nan_mask` are 0.
    """
    values_f = values.astype(np.float32).copy()
    values_f[bad_pixel_mask] = np.nan
    std = _nan_reduce(np.nanstd, values_f)
    std[all_nan_mask] = 0
    return std


def valid_count(bad_pixel_mask: np.ndarray) -> np.ndarray:
    """Count valid (unmasked) observations per pixel.

    Parameters
    ----------
    bad_pixel_mask : numpy.ndarray
        Boolean mask, shaped `(T, Y, X)` (see `compute_bad_pixel_mask`).

    Returns
    -------
    numpy.ndarray
        Count of unmasked observations per pixel, shaped `(Y, X)`, stored as
        `VALID_COUNT` declares. Pixels with no valid observation get its fill
        rather than 0, so they read as absent data rather than a measured zero.
    """
    counts = np.sum(~bad_pixel_mask, axis=0)
    return np.where(counts == 0, VALID_COUNT.nodata, counts).astype(VALID_COUNT.dtype)


def observation_doy(
    dates: list[date], best_idx: np.ndarray, all_nan_mask: np.ndarray
) -> np.ndarray:
    """Compute the Julian day of each pixel's chosen observation.

    Parameters
    ----------
    dates : list of datetime.date
        Observation date per timestep, same order as the `T` axis of
        `best_idx`'s source stacks.
    best_idx : numpy.ndarray
        Chosen timestep index per pixel, shaped `(Y, X)` (see
        `select_best_index`).
    all_nan_mask : numpy.ndarray
        Boolean mask, shaped `(Y, X)` (see `compute_all_nan_mask`).

    Returns
    -------
    numpy.ndarray
        `int16` Julian day-of-year (1..366) per pixel, shaped `(Y, X)`.
        Pixels in `all_nan_mask` get `DOY`'s fill.
    """
    doy_vals = np.array([d.timetuple().tm_yday for d in dates], dtype=np.int16)
    return np.where(all_nan_mask, DOY.nodata, doy_vals[best_idx]).astype(DOY.dtype)


def _encode_index(
    values: np.ndarray,
    index: Index,
    all_nan_mask: np.ndarray,
    bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    """Scale a raw float index (or its std) to its int16 storage encoding.

    Clips in physical units to `bounds`, applies `index.scale_factor`, rounds,
    and writes `index.fill_value` where the pixel has no valid observation or
    the raw value is non-finite.

    Clipping before scaling is what keeps an ill-conditioned index within
    int16 range. For example, EVI's denominator approaches zero for some
    reflectance combinations, and an unclipped cast of the resulting large
    value wraps around, flipping its sign.

    Parameters
    ----------
    values : numpy.ndarray
        Raw float index values, shaped `(Y, X)`.
    index : Index
        The index these values belong to (supplies `scale_factor` and
        `fill_value`).
    all_nan_mask : numpy.ndarray
        Boolean mask, shaped `(Y, X)` (see `compute_all_nan_mask`).
    bounds : tuple of float, optional
        Physical-unit `(low, high)` to clip to. Defaults to the index's own
        `valid_min`/`valid_max`. A standard deviation passes its own bounds,
        since it is non-negative and cannot exceed the width of the range its
        values were clipped to.

    Returns
    -------
    numpy.ndarray
        `int16` encoded values, shaped `(Y, X)`.
    """
    low, high = bounds if bounds is not None else (index.valid_min, index.valid_max)
    invalid = all_nan_mask | ~np.isfinite(values)
    clipped = np.clip(np.where(invalid, 0.0, values), low, high)
    out = np.round(clipped / index.scale_factor).astype(np.int16)
    out[invalid] = index.fill_value
    return out


def _encode_band_std(
    values: np.ndarray, band: BandSpec, all_nan_mask: np.ndarray
) -> np.ndarray:
    """Round a raw band's temporal standard deviation to its int16 encoding.

    The standard deviation is computed on raw digital numbers, which are
    already the band's storage encoding, so -- unlike `_encode_index` -- no
    rescaling happens here.

    Parameters
    ----------
    values : numpy.ndarray
        Standard deviation in digital numbers, shaped `(Y, X)` (see `band_std`).
    band : BandSpec
        The band these values belong to (supplies `nodata`).
    all_nan_mask : numpy.ndarray
        Boolean mask, shaped `(Y, X)` (see `compute_all_nan_mask`).

    Returns
    -------
    numpy.ndarray
        `int16` encoded standard deviation, shaped `(Y, X)`.
    """
    invalid = all_nan_mask | ~np.isfinite(values)
    info = np.iinfo(np.int16)
    clipped = np.clip(np.where(invalid, 0, values), info.min, info.max)
    out = np.round(clipped).astype(np.int16)
    out[invalid] = band.nodata
    return out


def _composite_block(
    reflectance: dict[BandSpec, np.ndarray],
    fmask: np.ndarray,
    dates: list[date],
    indices: list[Index] = DEFAULT_INDICES,
    output: CompositeOutput = "indexes",
) -> dict[str, np.ndarray]:
    """Composite one spatial block: the whole per-pixel algorithm, fused.

    Runs entirely on in-memory numpy for a single spatial block holding the
    full temporal stack: masks bad observations, selects the median-EVI2
    timestep per pixel, then takes the composite value at the selected
    timestep and the standard deviation across valid timesteps -- either for
    each spectral index or for each reflectance band, per `output`.

    In `"indexes"` mode only one index's temporal stack is materialized at a
    time, so peak memory stays bounded by the reflectance stack plus a single
    index stack. `"bands"` mode composites the reflectance stack directly and
    materializes nothing extra.

    Pixel selection is identical in both modes: median-EVI2, which needs
    `RED` and `NIR_NARROW` regardless of what is being composited.

    Parameters
    ----------
    reflectance : dict of BandSpec to numpy.ndarray
        Reflectance band stacks (raw digital numbers), each shaped
        `(T, Y, X)`, keyed by `BandSpec`. Must include every band referenced
        by `indices` (via `SPEC_BY_BAND`) plus `RED`/`NIR_NARROW` for EVI2.
    fmask : numpy.ndarray
        Fmask QA band stack, shaped `(T, Y, X)`.
    dates : list of datetime.date
        Observation date per timestep, in `T`-axis order.
    indices : list of Index, optional
        Indices to composite, by default `DEFAULT_INDICES`. Ignored when
        `output` is `"bands"`.
    output : {"indexes", "bands"}, optional
        Whether to composite the spectral indices (the default) or the raw
        reflectance bands.

    Returns
    -------
    dict of str to numpy.ndarray
        One `(Y, X)` array per output variable, plus `Fmask` (uint8, the
        selected observation's QA, filled with `QA_FILL`), `ValidCount` and
        `DOY`, each stored and filled as `outputs.SELECTION_BANDS` declares.
        For `"indexes"`, `{index.name}` and `{index.name}_std`
        (int16) per index; for `"bands"`, `{band.name}` and `{band.name}_std`
        (int16) per reflectance band, in `reflectance` order.
    """
    bad = compute_bad_pixel_mask(reflectance, fmask)
    all_nan = compute_all_nan_mask(bad)
    evi2 = SELECTION_INDEX(to_reflectance(reflectance, SELECTION_INDEX.bands))
    best_idx = select_best_index(evi2, bad, all_nan)

    out: dict[str, np.ndarray] = {}
    if output == "bands":
        for band, values in reflectance.items():
            composited = composite_band(values, best_idx, all_nan, band.nodata)
            out[band.name] = composited.astype(band.dtype)
            out[f"{band.name}_std"] = _encode_band_std(
                band_std(values, bad, all_nan), band, all_nan
            )
    else:
        for index in indices:
            per_timestep = to_reflectance(reflectance, index.bands)
            stack = np.where(bad, np.nan, index(per_timestep))
            value = np.take_along_axis(stack, best_idx[None, :, :], axis=0)[0]
            std = _nan_reduce(np.nanstd, stack)
            out[index.name] = _encode_index(value, index, all_nan)
            out[f"{index.name}_std"] = _encode_index(
                std, index, all_nan, bounds=(0.0, index.valid_max - index.valid_min)
            )

    # The QA of the observation each pixel was actually taken from, so a
    # consumer can tell water/snow/aerosol pixels apart after compositing.
    out[FMASK.name] = composite_band(fmask, best_idx, all_nan, FMASK.nodata).astype(
        FMASK.dtype
    )
    out[VALID_COUNT.name] = valid_count(bad)
    out[DOY.name] = observation_doy(dates, best_idx, all_nan)
    return out


INPUT_BLOCK_SIZE = 256
"""Internal tile size of the HLS input COGs."""

BLOCK_SIZE = 2 * INPUT_BLOCK_SIZE
"""Default spatial chunk the composite kernel fuses over.

Keep block sizes a multiple of `INPUT_BLOCK_SIZE`, so each input tile is read
by exactly one block.
"""


ReadWindow = Callable[[str, slice, slice], np.ndarray]
"""Reads rows x cols of a band asset's first band, as `(rows, cols)` numpy."""


def _read_window(url: str, rows: slice, cols: slice) -> np.ndarray:
    """Read one window of a band asset with rasterio.

    Parameters
    ----------
    url : str
        Location of the band's GeoTIFF asset (see `asset_url`).
    rows, cols : slice
        Pixel window to read, with explicit start and stop.

    Returns
    -------
    numpy.ndarray
        The window's pixels, shaped `(rows, cols)`, in the asset's dtype.
    """
    with rasterio.open(url) as src:
        return src.read(1, window=Window.from_slices(rows, cols))


def _reference_grid(url: str) -> xr.DataArray:
    """Open one band asset lazily, for its shape, coords, CRS and attrs.

    Parameters
    ----------
    url : str
        Location of a band's GeoTIFF asset (see `asset_url`).

    Returns
    -------
    xarray.DataArray
        Lazy `(y, x)` array. Its pixels are never read.
    """
    array = rioxarray.open_rasterio(url)
    # open_rasterio's return type spans DataArray/Dataset/list; a single-asset
    # COG always yields a DataArray.
    assert isinstance(array, xr.DataArray)
    if "band" in array.dims:
        array = array.squeeze("band", drop=True)
    return array


def _composite_window(
    rows: slice,
    cols: slice,
    *,
    urls: dict[BandSpec, list[str]],
    dates: list[date],
    indices: list[Index],
    output: CompositeOutput,
    read_window: ReadWindow,
) -> dict[str, np.ndarray]:
    """Read one block's full temporal stack and composite it.

    Each band's stack is read straight into one `(T, rows, cols)` array, so
    the only per-observation memory is the stack and `_composite_block`'s
    working set.
    """
    shape = (len(dates), rows.stop - rows.start, cols.stop - cols.start)
    stacks: dict[BandSpec, np.ndarray] = {}
    # Otherwise every open lists the asset's directory, which holds every
    # downloaded asset of the composite, to look for sidecar files.
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        for band, band_urls in urls.items():
            stack = np.empty(shape, dtype=band.dtype)
            for t, url in enumerate(band_urls):
                stack[t] = read_window(url, rows, cols)
            stacks[band] = stack
    reflectance = {b: stack for b, stack in stacks.items() if b.is_reflectance}
    return _composite_block(reflectance, stacks[FMASK], dates, indices, output)


def _edges(size: int, block_size: int) -> list[slice]:
    return [
        slice(start, min(start + block_size, size))
        for start in range(0, size, block_size)
    ]


def build_composite(
    granules: list[Granule],
    bands: list[BandSpec] | None = None,
    indices: list[Index] | None = None,
    output: CompositeOutput = "indexes",
    read_window: ReadWindow | None = None,
    grid: xr.DataArray | None = None,
    block_size: int = BLOCK_SIZE,
) -> xr.Dataset:
    """Build a lazy composite Dataset from a list of granules.

    Makes one dask task per spatial block. Each task reads that block's
    window from every band of every granule and composites it with
    `_composite_block`. The graph therefore grows with the number of blocks
    only, not with the number of granules. The returned Dataset is lazy, and
    memory per dask thread is bounded to one block's temporal stack.

    Parameters
    ----------
    granules : list of Granule
        Granules to composite, typically local copies from
        `download_granules`. Must be non-empty.
    bands : list of BandSpec or None, optional
        Reflectance + QA bands to read, defaulting to `DEFAULT_BANDS` when None.
        Every band is read whatever `output` is, since the QA band drives
        masking and RED/NIR_NARROW drive selection.
    indices : list of Index or None, optional
        Spectral indices to composite, defaulting to `DEFAULT_INDICES` when
        None. Pass `ALL_INDICES` for every index defined in `indices.py`.
        Ignored when `output` is `"bands"`.
    output : {"indexes", "bands"}, optional
        Whether to composite the spectral indices (the default) or the raw
        reflectance bands.
    read_window : callable or None, optional
        Function taking a URL and row and column slices, and returning that
        window as a numpy array. None reads with rasterio. Overridable for
        testing.
    grid : xarray.DataArray or None, optional
        `(y, x)` array whose shape, coords and attrs the outputs take. None
        opens the first granule's QA band. Overridable for testing.
    block_size : int, optional
        Spatial block edge length in pixels, by default `BLOCK_SIZE`. Peak
        memory per dask thread grows with its square (see
        `hls_composites.resources`).

    Returns
    -------
    xarray.Dataset
        Lazy Dataset carrying the granules' CRS/transform, with `Fmask`
        (uint8), `ValidCount` (int16) and `DOY` (int16) plus, per `output`, either `{index.name}`
        and `{index.name}_std` per index or `{band.name}` and
        `{band.name}_std` per reflectance band (int16 either way).

    Raises
    ------
    ValueError
        If `granules` is empty.
    """
    if not granules:
        raise ValueError("build_composite requires at least one granule")
    if bands is None:
        bands = DEFAULT_BANDS
    if indices is None:
        indices = DEFAULT_INDICES
    if read_window is None:
        read_window = _read_window
    if grid is None:
        grid = _reference_grid(asset_url(granules[0], FMASK))

    written = output_bands(
        [band for band in bands if band.is_reflectance]
        if output == "bands"
        else indices
    )
    kernel = partial(
        _composite_window,
        urls={band: [asset_url(g, band) for g in granules] for band in bands},
        dates=[g.date for g in granules],
        indices=indices,
        output=output,
        read_window=read_window,
    )
    name = f"composite-block-{tokenize(kernel, grid.shape, block_size)}"
    run_block = delayed(kernel, pure=True)
    blocks = [
        [
            (rows, cols, run_block(rows, cols, dask_key_name=(name, i, j)))
            for j, cols in enumerate(_edges(grid.shape[1], block_size))
        ]
        for i, rows in enumerate(_edges(grid.shape[0], block_size))
    ]

    coords = {
        coord_name: coord
        for coord_name, coord in grid.coords.items()
        if set(coord.dims) <= {"y", "x"}
    }
    data_vars = {}
    for layer in written:
        array = da.block(
            [
                [
                    da.from_delayed(
                        block[layer.name],
                        shape=(rows.stop - rows.start, cols.stop - cols.start),
                        dtype=layer.dtype,
                    )
                    for rows, cols, block in row
                ]
                for row in blocks
            ]
        )
        attrs = {
            **grid.attrs,
            "nodata": layer.nodata,
            "long_name": layer.long_name,
            "predictor": layer.predictor,
        }
        if layer.scale != 1.0:
            attrs["scale_factor"] = layer.scale
        data_vars[layer.name] = xr.DataArray(
            array, dims=("y", "x"), coords=coords, attrs=attrs
        )
    return xr.Dataset(data_vars)
