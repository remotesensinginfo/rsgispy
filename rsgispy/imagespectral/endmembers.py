# pylint: disable=too-many-lines
"""
The imagespectral.endmembers module provides spectral endmember table I/O
(:class:`pandas.DataFrame` and legacy ``.mtxt`` conversion), polygon-based
endmember extraction, spectral signature plotting, endmember equality checks,
and Pixel Purity Index (PPI) calculation.

Endmembers are stored and passed as :class:`pandas.DataFrame` tables (in
memory or read from / written to disk in the user's chosen format such as
CSV, TSV, Parquet, Feather, Excel, JSON, Pickle, or HDF5) with **spectral
bands as rows and endmember class names as columns**.
"""

from contextlib import ExitStack
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window
import rasterio.windows

import rsgispy
from rsgispy.imageprocess import (
    create_output_from_dataset,
    ensure_file_exists,
    iter_dataset_windows,
    same_pixel_grid,
)
from rsgispy.imageutils.stats import pop_img_stats
from rsgispy.tools.geometry import do_bboxes_intersect, reproj_bbox
from rsgispy.tools.tables import resolve_table_format
from rsgispy.vectorprocess import (
    VectorInput,
    get_gdf_bbox,
    read_vec_gdf,
    resolve_vector_crs,
)

EndmemberInput = Union[pd.DataFrame, str, os.PathLike]


def _check_gain(gain: float) -> float:
    """
    Return ``gain`` as a float, raising :class:`rsgispy.RSGISPyException`
    unless it is positive and finite. Spectra are divided by it whenever it
    is not ``1``.
    """
    g_val = float(gain)
    if not math.isfinite(g_val) or g_val <= 0.0:
        raise rsgispy.RSGISPyException(
            f"gain must be a positive, finite number, got {gain!r}."
        )
    return g_val

__all__: List[str] = [
    "EndmemberInput",
    "extract_avg_endmembers",
    "read_endmembers_df",
    "write_endmembers_df",
    "coerce_endmembers_df",
    "prepare_endmembers_array",
    "convert_mtxt_to_df",
    "plot_endmembers",
    "are_endmembers_equal",
    "calc_ppi",
    "make_spectral_library",
    "coerce_spectral_library",
    "library_classes",
    "read_spectral_library",
    "write_spectral_library",
]

#: Separator of the class and spectrum names in the flat column names of a
#: spectral library file (``"<class>::<spectrum>"``).
LIBRARY_SEP = "::"


def _resolve_table_format(
    file_path: Union[str, os.PathLike],
    file_format: Optional[str] = None,
) -> str:
    """Resolve normalised table format from explicit ``file_format`` or suffix."""
    return resolve_table_format(file_path, out_format=file_format)


def _normalise_endmembers_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalise an endmembers DataFrame (rows=bands, cols=classes)."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise rsgispy.RSGISPyException(
            "Endmembers DataFrame must be a non-empty pandas.DataFrame."
        )
    out = df.copy()
    out.columns = [str(col) for col in out.columns]
    if len(set(out.columns)) != len(out.columns):
        raise rsgispy.RSGISPyException(
            "Endmembers DataFrame column (class) names must be unique."
        )
    try:
        for col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="raise").astype(
                np.float64
            )
    except (ValueError, TypeError) as err:
        raise rsgispy.RSGISPyException(
            f"All endmember class columns must contain numeric values: {err}"
        ) from err
    if out.index.name is None:
        out.index = pd.Index(out.index, name="band")
    return out


def _promote_band_index_if_present(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect an explicit band/unnamed index column loaded from CSV/TSV/Excel and
    restore it as the DataFrame index; keep all columns when none is present.
    """
    if df.shape[1] >= 2:
        first_col = str(df.columns[0])
        is_idx_name = first_col.lower() in (
            "band",
            "__band__",
        ) or first_col.startswith("Unnamed:")
        is_non_numeric = not pd.api.types.is_numeric_dtype(df.iloc[:, 0])
        if is_idx_name or is_non_numeric:
            idx_vals = df.iloc[:, 0].astype(str)
            rest = df.iloc[:, 1:].copy()
            rest.index = pd.Index(idx_vals, name="band")
            return rest
    out = df.copy()
    out.index = pd.Index(
        [f"band_{i + 1}" for i in range(len(out))], name="band"
    )
    return out


def read_endmembers_df(
    endmembers_file: Union[str, os.PathLike],
    file_format: Optional[str] = None,
    gain: float = 1.0,
    sheet_name: Union[int, str] = 0,
) -> pd.DataFrame:
    """
    Read spectral endmembers from a tabular file into a :class:`pandas.DataFrame`
    with spectral bands as rows and endmember class names as columns.

    Supported formats (specified via ``file_format`` or inferred from file
    extension): ``'csv'``, ``'tsv'``, ``'parquet'``, ``'feather'``,
    ``'excel'`` (``.xlsx``/``.xls``), ``'json'``, ``'pickle'``, and ``'hdf'``.

    :param endmembers_file: Path to the input endmembers file.
    :param file_format: Optional format name overriding extension detection
                        (Default = ``None``).
    :param gain: Positive divisor of the spectral values, applied when it is
                 not ``1`` (Default = ``1.0``; e.g. ``10000`` for reflectance
                 stored as integers ``x 10000``).
    :param sheet_name: Worksheet name or 0-based index when reading Excel files
                       (Default = ``0``).
    :return: :class:`pandas.DataFrame` of shape ``(n_bands, n_classes)`` where
             column names are the endmember class names.

    .. code:: python

        import rsgispy.imagespectral.endmembers as em

        em_df = em.read_endmembers_df("endmembers.csv")
        em_pq = em.read_endmembers_df("endmembers.parquet")
    """
    # pylint: disable=too-many-branches
    path_str = os.fspath(endmembers_file)
    ensure_file_exists(path_str, "Endmembers file")
    fmt = _resolve_table_format(path_str, file_format)

    if fmt == "csv":
        raw_df = pd.read_csv(path_str)
        df = _promote_band_index_if_present(raw_df)
    elif fmt == "tsv":
        raw_df = pd.read_csv(path_str, sep="\t")
        df = _promote_band_index_if_present(raw_df)
    elif fmt == "parquet":
        try:
            df = pd.read_parquet(path_str)
        except ImportError as err:
            raise rsgispy.RSGISPyException(
                "Reading Parquet endmember files requires 'pyarrow' or 'fastparquet'."
            ) from err
    elif fmt == "feather":
        try:
            raw_df = pd.read_feather(path_str)
        except ImportError as err:
            raise rsgispy.RSGISPyException(
                "Reading Feather endmember files requires 'pyarrow'."
            ) from err
        if "__band__" in raw_df.columns:
            idx = pd.Index(raw_df["__band__"].astype(str), name="band")
            df = raw_df.drop(columns=["__band__"]).set_index(idx)
        else:
            df = raw_df
    elif fmt == "excel":
        try:
            raw_df = pd.read_excel(path_str, sheet_name=sheet_name)
        except ImportError as err:
            raise rsgispy.RSGISPyException(
                "Reading Excel endmember files requires 'openpyxl'."
            ) from err
        df = _promote_band_index_if_present(raw_df)
    elif fmt == "json":
        with open(path_str, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict) and {"columns", "data"} <= set(
            payload.keys()
        ):
            df = pd.DataFrame(
                payload["data"],
                columns=payload["columns"],
                index=pd.Index(payload["index"], name="band")
                if "index" in payload
                else None,
            )
        else:
            df = pd.read_json(path_str, orient="columns")
    elif fmt == "pickle":
        df = pd.read_pickle(path_str)
    else:  # hdf
        try:
            df = pd.read_hdf(path_str)
        except ImportError as err:
            raise rsgispy.RSGISPyException(
                "Reading HDF5 endmember files requires 'tables' (PyTables)."
            ) from err

    gain = _check_gain(gain)
    out_df = _normalise_endmembers_df(df)
    if gain != 1.0:
        out_df = out_df / gain
    return out_df


def write_endmembers_df(
    endmembers_df: pd.DataFrame,
    out_file: Union[str, os.PathLike],
    file_format: Optional[str] = None,
    sheet_name: str = "endmembers",
) -> None:
    """
    Write an endmembers :class:`pandas.DataFrame` (bands as rows, endmember
    class names as columns) to ``out_file`` in the user's chosen format.

    Supported formats (specified via ``file_format`` or inferred from file
    extension): ``'csv'``, ``'tsv'``, ``'parquet'``, ``'feather'``,
    ``'excel'`` (``.xlsx``/``.xls``), ``'json'``, ``'pickle'``, and ``'hdf'``.

    :param endmembers_df: :class:`pandas.DataFrame` with spectral bands as rows
                          and endmember class names as columns.
    :param out_file: Output file path.
    :param file_format: Optional format name overriding extension detection
                        (Default = ``None``).
    :param sheet_name: Worksheet name when writing Excel files
                       (Default = ``'endmembers'``).

    .. code:: python

        import pandas as pd
        import rsgispy.imagespectral.endmembers as em

        em_df = pd.DataFrame(
            {"Veg": [0.05, 0.45, 0.20], "Soil": [0.30, 0.35, 0.40]},
            index=["blue", "nir", "swir1"],
        )
        em.write_endmembers_df(em_df, "endmembers.csv")
        em.write_endmembers_df(em_df, "endmembers.parquet")
    """
    # pylint: disable=too-many-branches
    path_str = os.fspath(out_file)
    fmt = _resolve_table_format(path_str, file_format)
    df = _normalise_endmembers_df(endmembers_df)

    out_dir = os.path.dirname(os.path.abspath(path_str))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    if fmt == "csv":
        df.to_csv(path_str, index=True)
    elif fmt == "tsv":
        df.to_csv(path_str, sep="\t", index=True)
    elif fmt == "parquet":
        try:
            df.to_parquet(path_str, index=True)
        except ImportError as err:
            raise rsgispy.RSGISPyException(
                "Writing Parquet endmember files requires 'pyarrow' or 'fastparquet'."
            ) from err
    elif fmt == "feather":
        df_fth = df.reset_index(drop=True).copy()
        df_fth.insert(0, "__band__", df.index.astype(str))
        try:
            df_fth.to_feather(path_str)
        except ImportError as err:
            raise rsgispy.RSGISPyException(
                "Writing Feather endmember files requires 'pyarrow'."
            ) from err
    elif fmt == "excel":
        try:
            df.to_excel(
                path_str, sheet_name=sheet_name, index=True, engine="openpyxl"
            )
        except ImportError:
            try:
                df.to_excel(
                    path_str,
                    sheet_name=sheet_name,
                    index=True,
                    engine="xlsxwriter",
                )
            except ImportError as err:
                raise rsgispy.RSGISPyException(
                    "Writing Excel endmember files requires 'openpyxl' or 'xlsxwriter'."
                ) from err
    elif fmt == "json":
        df.to_json(path_str, orient="split", indent=2)
    elif fmt == "pickle":
        df.to_pickle(path_str)
    else:  # hdf
        try:
            df.to_hdf(path_str, key="endmembers", mode="w")
        except ImportError as err:
            raise rsgispy.RSGISPyException(
                "Writing HDF5 endmember files requires 'tables' (PyTables)."
            ) from err


def convert_mtxt_to_df(
    mtxt_file: Union[str, os.PathLike],
    endmember_names: Optional[Sequence[str]] = None,
    band_names: Optional[Sequence[str]] = None,
    gain: float = 1.0,
    out_file: Optional[Union[str, os.PathLike]] = None,
    file_format: Optional[str] = None,
) -> pd.DataFrame:
    """
    Convert a legacy RSGISLib ``.mtxt`` endmembers matrix file into a
    :class:`pandas.DataFrame` with spectral bands as rows and endmember class
    names as columns.

    Optionally writes the converted DataFrame to ``out_file`` in any format
    supported by :func:`write_endmembers_df`.

    :param mtxt_file: Path to the legacy ``.mtxt`` endmembers file.
    :param endmember_names: Optional sequence of class names matching the ``m``
                            endmembers in ``mtxt_file``. When ``None``, columns
                            are named ``endmember_1``, ..., ``endmember_m``.
    :param band_names: Optional sequence of band labels matching the ``n`` bands
                       in ``mtxt_file``. When ``None``, rows are indexed
                       ``band_1``, ..., ``band_n``.
    :param gain: Positive divisor of the endmember spectra, applied when it
                 is not ``1`` (Default = ``1.0``).
    :param out_file: Optional output file path to write the converted DataFrame.
    :param file_format: Optional format override when ``out_file`` is given
                        (Default = ``None``).
    :return: Converted :class:`pandas.DataFrame` of shape
             ``(n_bands, m_endmembers)``.

    .. code:: python

        import rsgispy.imagespectral.endmembers as em

        em_df = em.convert_mtxt_to_df(
            "old_endmembers.mtxt",
            endmember_names=["Veg", "Soil", "Water"],
            out_file="endmembers.csv",
        )
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    path_str = os.fspath(mtxt_file)
    ensure_file_exists(path_str, "Legacy endmembers (.mtxt) file")
    with open(path_str, "r", encoding="utf-8") as handle:
        data_lst = [line.strip() for line in handle if line.strip() != ""]

    if len(data_lst) < 3:
        raise rsgispy.RSGISPyException(
            f"Invalid endmembers file format in '{path_str}'."
        )

    m = int(data_lst[0].split("=")[-1])
    n = int(data_lst[1].split("=")[-1])
    raw_vals = [val.strip() for val in data_lst[2].split(",") if val.strip() != ""]
    if len(raw_vals) != m * n:
        raise rsgispy.RSGISPyException(
            f"Expected {m * n} values in '{path_str}', found {len(raw_vals)}."
        )

    # Legacy .mtxt stores values in column-major order across (m, n): band-outer,
    # endmember-inner. Transpose to (n_bands, m_endmembers) for DataFrame.
    end_mem_arr = np.zeros((m, n), dtype=np.float64)
    idx = 0
    for n_idx in range(n):
        for m_idx in range(m):
            end_mem_arr[m_idx, n_idx] = float(raw_vals[idx])
            idx += 1

    gain = _check_gain(gain)
    if gain != 1.0:
        end_mem_arr = end_mem_arr / gain

    if endmember_names is not None:
        if len(endmember_names) != m:
            raise rsgispy.RSGISPyException(
                f"Length of endmember_names ({len(endmember_names)}) does not "
                f"match endmember count ({m}) in '{path_str}'."
            )
        col_names = [str(name) for name in endmember_names]
    else:
        col_names = [f"endmember_{i + 1}" for i in range(m)]

    if band_names is not None:
        if len(band_names) != n:
            raise rsgispy.RSGISPyException(
                f"Length of band_names ({len(band_names)}) does not match "
                f"band count ({n}) in '{path_str}'."
            )
        row_idx = pd.Index([str(b) for b in band_names], name="band")
    else:
        row_idx = pd.Index([f"band_{i + 1}" for i in range(n)], name="band")

    df = _normalise_endmembers_df(
        pd.DataFrame(end_mem_arr.T, index=row_idx, columns=col_names)
    )
    if out_file is not None:
        write_endmembers_df(df, out_file, file_format=file_format)
    return df


def coerce_endmembers_df(
    endmembers: EndmemberInput,
    gain: float = 1.0,
    file_format: Optional[str] = None,
) -> pd.DataFrame:
    """
    Resolve an in-memory DataFrame or file path into a validated DataFrame
    (bands as rows, endmembers as columns), divided by ``gain`` when it is
    not ``1``.
    """
    gain = _check_gain(gain)
    if isinstance(endmembers, pd.DataFrame):
        df = _normalise_endmembers_df(endmembers)
        if gain != 1.0:
            df = df / gain
        return df
    return read_endmembers_df(endmembers, file_format=file_format, gain=gain)


def prepare_endmembers_array(
    endmembers: EndmemberInput,
    gain: float = 1.0,
    weight: Optional[float] = None,
    file_format: Optional[str] = None,
) -> Tuple[List[str], int, int, np.ndarray]:
    """
    Convert an endmembers DataFrame or file into solver matrix shape
    ``(m_endmembers, n_bands [+ 1 if weight])`` plus class names.
    """
    df = coerce_endmembers_df(endmembers, gain=gain, file_format=file_format)
    names = [str(col) for col in df.columns]
    # DataFrame has shape (n_bands, m_endmembers); transpose to (m, n_bands)
    arr = df.to_numpy(dtype=np.float64).T
    m, n = arr.shape
    if weight is not None:
        weights = np.full((m, 1), float(weight), dtype=np.float64)
        arr = np.hstack([arr, weights])
        n += 1
    return names, m, n, arr


def plot_endmembers(
    endmembers: EndmemberInput,
    *,
    endmember_names: Optional[Sequence[str]] = None,
    plot_title: Optional[str] = None,
    gain: float = 1.0,
    wavelengths: Optional[Sequence[float]] = None,
    file_format: Optional[str] = None,
    y_label: str = "Reflectance",
    figsize: Tuple[float, float] = (7.0, 5.0),
    ax: Optional[Any] = None,
    out_plot_file: Optional[str] = None,
    out_dpi: int = 300,
) -> Tuple[Any, Any]:
    """
    Plot spectral endmember signatures from a :class:`pandas.DataFrame` (or
    endmembers file).

    :param endmembers: :class:`pandas.DataFrame` (columns = class names,
                       rows = bands) or file path readable by
                       :func:`read_endmembers_df`.
    :param endmember_names: Optional legend labels overriding DataFrame column
                            names (must match endmember count if supplied).
    :param plot_title: Optional plot title string.
    :param gain: Positive divisor of the endmember spectra, applied when it
                 is not ``1`` (Default = ``1.0``).
    :param wavelengths: Optional sequence of band wavelengths (band indices used
                        when ``None``).
    :param file_format: Optional format override when ``endmembers`` is a file
                        path (Default = ``None``).
    :param y_label: y-axis label (Default = ``'Reflectance'``).
    :param figsize: Size of a new figure in inches (Default = ``(7.0, 5.0)``).
    :param ax: Optional Matplotlib axis to draw on (Default = a new figure).
    :param out_plot_file: Optional output image file; the figure is saved and
                          left open (Default = ``None``).
    :param out_dpi: Resolution of the saved image (Default = ``300``).
    :return: Tuple ``(fig, ax)``.

    .. code:: python

        import rsgispy.imagespectral.endmembers as em

        fig, ax = em.plot_endmembers(
            "endmembers.csv",
            plot_title="Endmember Signatures",
            out_plot_file="endmembers.png",
        )
    """
    # pylint: disable=too-many-arguments,too-many-locals,import-outside-toplevel
    from rsgispy.tools.plotting import get_fig_ax, rsgispy_plot_style, save_plot

    df = coerce_endmembers_df(endmembers, gain=gain, file_format=file_format)
    n_bands, n_endmembers = df.shape
    if endmember_names is not None:
        if len(endmember_names) != n_endmembers:
            raise rsgispy.RSGISPyException(
                "The list of names provided does not match the number of "
                "endmembers in the input table."
            )
        labels = [str(name) for name in endmember_names]
    else:
        labels = [str(col) for col in df.columns]

    x_axis_lbl = "Wavelength"
    if wavelengths is not None:
        if not isinstance(wavelengths, (list, tuple, np.ndarray)):
            raise rsgispy.RSGISPyException(
                "If provided the wavelengths variable must be a sequence."
            )
        if len(wavelengths) != n_bands:
            raise rsgispy.RSGISPyException(
                "The number of wavelengths provided is not equal to the "
                "number of image bands in the endmembers."
            )
        x_vals: Sequence[float] = list(wavelengths)
    else:
        x_vals = list(range(n_bands))
        x_axis_lbl = "Band"

    with rsgispy_plot_style():
        arr = df.to_numpy(dtype=np.float64)
        fig, ax = get_fig_ax(ax, figsize=figsize)
        for i in range(n_endmembers):
            ax.plot(x_vals, arr[:, i], label=labels[i], marker="o", markersize=3.5)

        if plot_title is not None:
            ax.set_title(plot_title)
        ax.set_xlabel(x_axis_lbl)
        ax.set_ylabel(y_label)
        ax.legend(title="Endmember")
        if out_plot_file is not None:
            save_plot(fig, out_plot_file, out_dpi=out_dpi)
        return fig, ax


def are_endmembers_equal(
    ref_endmembers: EndmemberInput,
    cmp_endmembers: EndmemberInput,
    flt_dif: float = 0.0001,
    check_names: bool = True,
    ref_file_format: Optional[str] = None,
    cmp_file_format: Optional[str] = None,
) -> bool:
    """
    Compare two endmember tables (:class:`pandas.DataFrame` objects or file
    paths) for shape, optional class column names, and element-wise equality
    within ``flt_dif``.

    :param ref_endmembers: Reference endmembers DataFrame or file path.
    :param cmp_endmembers: Comparison endmembers DataFrame or file path.
    :param flt_dif: Maximum allowed absolute floating-point difference
                    (Default = ``0.0001``).
    :param check_names: If ``True``, also require matching endmember column names
                        in identical order (Default = ``True``).
    :param ref_file_format: Optional format override for ``ref_endmembers``.
    :param cmp_file_format: Optional format override for ``cmp_endmembers``.
    :return: ``True`` if shapes (and optionally column names) match and all
             entries differ by at most ``flt_dif``, ``False`` otherwise.

    .. code:: python

        import rsgispy.imagespectral.endmembers as em

        same = em.are_endmembers_equal("em_ref.csv", "em_cmp.parquet")
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    ref_df = coerce_endmembers_df(ref_endmembers, file_format=ref_file_format)
    cmp_df = coerce_endmembers_df(cmp_endmembers, file_format=cmp_file_format)

    if ref_df.shape != cmp_df.shape:
        return False
    if check_names and list(ref_df.columns) != list(cmp_df.columns):
        return False

    return bool(
        np.all(
            np.abs(
                ref_df.to_numpy(dtype=np.float64)
                - cmp_df.to_numpy(dtype=np.float64)
            )
            <= flt_dif
        )
    )


def _feature_window(
    geom_bounds: Tuple[float, float, float, float],
    transform: rasterio.Affine,
    width: int,
    height: int,
) -> Window:
    """Compute a clipped integer pixel Window covering ``geom_bounds``."""
    min_x, min_y, max_x, max_y = geom_bounds
    raw = rasterio.windows.from_bounds(
        min_x, min_y, max_x, max_y, transform=transform
    )
    c0 = max(0, int(math.floor(raw.col_off)))
    r0 = max(0, int(math.floor(raw.row_off)))
    c1 = min(width, int(math.ceil(raw.col_off + raw.width)))
    r1 = min(height, int(math.ceil(raw.row_off + raw.height)))
    return Window(c0, r0, max(0, c1 - c0), max(0, r1 - r0))


def extract_avg_endmembers(
    input_img: str,
    vec_file: VectorInput,
    vec_lyr: Optional[str] = None,
    out_file: Optional[Union[str, os.PathLike]] = None,
    class_col: Optional[str] = None,
    endmember_names: Optional[Sequence[str]] = None,
    file_format: Optional[str] = None,
    *,
    all_touched: bool = False,
    small_poly_fallback: bool = True,
    no_data_val: Optional[float] = None,
    gain: float = 1.0,
    per: str = "class",
) -> pd.DataFrame:
    """
    Extract the mean spectral signature per class/polygon in ``vec_file`` and
    return a :class:`pandas.DataFrame` (bands as rows, class names as columns).

    When ``class_col`` is provided, polygons sharing the same class name are
    aggregated together to compute the class mean spectrum. When ``out_file``
    is provided, the DataFrame is also written to disk using
    :func:`write_endmembers_df`.

    :param input_img: Path to the input multi-band raster image file.
    :param vec_file: Path to the input vector polygon file or an in-memory
                     :class:`geopandas.GeoDataFrame`.
    :param vec_lyr: Name of the vector layer (or ``None`` for default layer).
    :param out_file: Optional output file path in any format supported by
                     :func:`write_endmembers_df`.
    :param class_col: Optional attribute column in ``vec_file`` providing the
                      endmember class name for each polygon.
    :param endmember_names: Optional explicit sequence of class names matching
                            the polygon count (used when ``class_col`` is
                            ``None``).
    :param file_format: Optional format override when ``out_file`` is provided.
    :param all_touched: If ``True``, use every pixel the polygon touches;
                        if ``False``, the pixels whose centre is inside the
                        polygon (Default = ``False``).
    :param small_poly_fallback: If ``True`` and a polygon has no valid pixel
                                (e.g. it is smaller than a pixel), use the
                                pixels it touches, or failing that the pixel
                                under its ``representative_point()``
                                (Default = ``True``). If ``False``, such a
                                polygon raises an exception.
    :param no_data_val: Image no-data value; pixels with it (or a non-finite
                        value) in any band are skipped (Default = ``None``:
                        the image header's).
    :param gain: Positive divisor of the extracted spectra, applied when it
                 is not ``1`` (Default = ``1.0``).
    :param per: ``'class'`` (Default): one mean spectrum per class;
                ``'polygon'``: one mean spectrum per polygon (named
                ``<class>_<feature index>``); ``'pixel'``: every pixel's
                spectrum (``<class>_<feature index>_<n>``; held in memory). With
                ``'polygon'`` and ``'pixel'`` the result is a spectral library
                (:func:`make_spectral_library`) labelled with the classes,
                e.g. for :mod:`rsgispy.imagespectral.mesma`.
    :return: :class:`pandas.DataFrame` of shape ``(n_bands, n_classes)``, or a
             spectral library.

    .. code:: python

        import rsgispy.imagespectral.endmembers as em

        em_df = em.extract_avg_endmembers(
            "image.tif",
            "rois.gpkg",
            "rois",
            out_file="endmembers.csv",
            class_col="landcover",
        )

    .. versionchanged:: 0.5.0
       ``pxl_in_poly_method`` (RSGISLib codes 0-9, which only selected
       between these behaviours) is replaced by ``all_touched`` and
       ``small_poly_fallback``.
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    ensure_file_exists(input_img, "Input image")
    gain = _check_gain(gain)
    per_key = str(per).lower()
    if per_key not in ("class", "polygon", "pixel"):
        raise rsgispy.RSGISPyException(
            f"per must be 'class', 'polygon' or 'pixel', got {per!r}."
        )

    gdf = read_vec_gdf(vec_file, vec_lyr)
    if gdf.empty:
        vec_desc = (
            vec_lyr
            or (
                "<GeoDataFrame>"
                if isinstance(vec_file, gpd.GeoDataFrame)
                else vec_file
            )
        )
        raise rsgispy.RSGISPyException(
            f"Vector layer '{vec_desc}' contains no features."
        )

    if class_col is not None:
        if class_col not in gdf.columns:
            raise rsgispy.RSGISPyException(
                f"Column '{class_col}' was not found in vector layer."
            )
        poly_labels = [str(val) for val in gdf[class_col].tolist()]
    elif endmember_names is not None:
        if len(endmember_names) != len(gdf):
            raise rsgispy.RSGISPyException(
                f"Length of endmember_names ({len(endmember_names)}) does not "
                f"match feature count ({len(gdf)})."
            )
        poly_labels = [str(name) for name in endmember_names]
    else:
        poly_labels = [f"endmember_{i + 1}" for i in range(len(gdf))]

    with rasterio.open(input_img, "r") as src:
        img_crs = (
            pyproj.CRS.from_user_input(src.crs)
            if src.crs is not None
            else None
        )
        geom_series: gpd.GeoSeries = gdf.geometry
        if gdf.crs is not None and img_crs is not None:
            vec_crs = resolve_vector_crs(gdf)
            if vec_crs != img_crs:
                geom_series = geom_series.to_crs(img_crs)
                vec_bbox = reproj_bbox(get_gdf_bbox(gdf), vec_crs, img_crs)
            else:
                vec_bbox = get_gdf_bbox(gdf)
        else:
            vec_bbox = get_gdf_bbox(gdf)

        bounds = src.bounds
        img_bbox = (
            float(bounds.left),
            float(bounds.right),
            float(bounds.bottom),
            float(bounds.top),
        )
        if not do_bboxes_intersect(img_bbox, vec_bbox):
            raise rsgispy.RSGISPyException(
                "The vector layer and image do not overlap."
            )

        descs = src.descriptions or ()
        if len(descs) == src.count and all(
            d is not None and str(d).strip() for d in descs
        ):
            band_labels = [str(d).strip() for d in descs]
        else:
            band_labels = [f"band_{i + 1}" for i in range(src.count)]

        nodata_val = no_data_val if no_data_val is not None else src.nodata
        class_pxls: Dict[str, List[np.ndarray]] = {}
        class_poly_ids: Dict[str, List[int]] = {}
        class_order: List[str] = []

        for idx, (geom, cls_lbl) in enumerate(zip(geom_series, poly_labels)):
            if geom is None or geom.is_empty:
                raise rsgispy.RSGISPyException(
                    f"Polygon feature at index {idx} is empty or null."
                )

            win = _feature_window(
                geom.bounds, src.transform, src.width, src.height
            )
            if win.width <= 0 or win.height <= 0:
                raise rsgispy.RSGISPyException(
                    f"Polygon feature at index {idx} does not intersect any raster pixels."
                )

            arr = src.read(window=win).astype(np.float64, copy=False)
            sub_transform = rasterio.windows.transform(win, src.transform)
            rv = rasterize(
                [(geom, 1)],
                out_shape=(int(win.height), int(win.width)),
                transform=sub_transform,
                fill=0,
                dtype="uint8",
                all_touched=all_touched,
            )
            mask = rv == 1
            if not np.any(mask) and small_poly_fallback and not all_touched:
                rv = rasterize(
                    [(geom, 1)],
                    out_shape=(int(win.height), int(win.width)),
                    transform=sub_transform,
                    fill=0,
                    dtype="uint8",
                    all_touched=True,
                )
                mask = rv == 1

            pxls = arr[:, mask].T  # (n_pxls, n_bands)
            vld = np.all(np.isfinite(pxls), axis=1)
            if nodata_val is not None and not (
                isinstance(nodata_val, float) and math.isnan(nodata_val)
            ):
                vld &= np.all(pxls != nodata_val, axis=1)
            pxls = pxls[vld]

            if pxls.shape[0] == 0 and small_poly_fallback:
                # Unlike the centroid, this point is always in the polygon.
                rep_pt = geom.representative_point()
                row, col = src.index(rep_pt.x, rep_pt.y)
                if 0 <= row < src.height and 0 <= col < src.width:
                    cent_win = Window(int(col), int(row), 1, 1)
                    c_arr = (
                        src.read(window=cent_win).astype(np.float64).ravel()
                    )
                    c_vld = bool(np.all(np.isfinite(c_arr)))
                    if (
                        c_vld
                        and nodata_val is not None
                        and not (
                            isinstance(nodata_val, float)
                            and math.isnan(nodata_val)
                        )
                    ):
                        c_vld = bool(np.all(c_arr != nodata_val))
                    if c_vld:
                        pxls = c_arr[np.newaxis, :]

            if pxls.shape[0] == 0:
                raise rsgispy.RSGISPyException(
                    f"No valid pixels fell within polygon feature at index {idx}."
                )

            if cls_lbl not in class_pxls:
                class_pxls[cls_lbl] = []
                class_poly_ids[cls_lbl] = []
                class_order.append(cls_lbl)
            class_pxls[cls_lbl].append(pxls)
            class_poly_ids[cls_lbl].append(idx)

    band_idx = pd.Index(band_labels, name="band")
    if per_key == "class":
        em_cols: Dict[str, np.ndarray] = {
            cls_lbl: np.mean(np.vstack(class_pxls[cls_lbl]), axis=0)
            for cls_lbl in class_order
        }
        em_df = _normalise_endmembers_df(pd.DataFrame(em_cols, index=band_idx))
    else:
        lib_cols: Dict[str, np.ndarray] = {}
        lib_classes: List[str] = []
        for cls_lbl in class_order:
            for poly_id, pxls in zip(
                class_poly_ids[cls_lbl], class_pxls[cls_lbl], strict=True
            ):
                if per_key == "polygon":
                    lib_cols[f"{cls_lbl}_{poly_id}"] = np.mean(pxls, axis=0)
                    lib_classes.append(cls_lbl)
                else:
                    for p_idx, spec in enumerate(pxls):
                        lib_cols[f"{cls_lbl}_{poly_id}_{p_idx}"] = spec
                        lib_classes.append(cls_lbl)
        em_df = make_spectral_library(pd.DataFrame(lib_cols, index=band_idx), lib_classes)
    if gain != 1.0:
        em_df = em_df / gain
    if out_file is not None:
        if per_key == "class":
            write_endmembers_df(em_df, out_file, file_format=file_format)
        else:
            write_spectral_library(em_df, out_file, file_format=file_format)
    return em_df


def _ppi_valid_block(
    blk: np.ndarray,
    nodatavals: Sequence[Optional[float]],
    gain: float,
    msk_vld: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract valid finite non-nodata pixel mask and scaled ``(n_valid, n_bands)`` matrix."""
    n_bands = blk.shape[0]
    flat = np.moveaxis(blk, 0, -1).reshape(-1, n_bands)
    vld = np.all(np.isfinite(flat), axis=1)
    if msk_vld is not None:
        vld &= msk_vld.ravel()
    for b_idx in range(n_bands):
        nd = nodatavals[b_idx]
        if nd is not None and not (isinstance(nd, float) and math.isnan(nd)):
            vld &= flat[:, b_idx] != float(nd)
    if not np.any(vld):
        return vld, np.empty((0, n_bands), dtype=np.float64)
    vld_pxls = flat[vld]
    if gain != 1.0:
        vld_pxls = vld_pxls / gain
    return vld, vld_pxls


def _iter_ppi_skewer_batches(
    eff_seed: int,
    n_bands: int,
    n_skewers: int,
    batch_size: int = 256,
):
    """
    Yield deterministic ``(b_start, b_end, skewers)`` batches of shape
    ``(n_bands, cur_batch)``: unit vectors with isotropic random directions
    (normalised standard normal draws).
    """
    rng = np.random.default_rng(eff_seed)
    for b_start in range(0, n_skewers, batch_size):
        cur_batch = min(batch_size, n_skewers - b_start)
        skewers = rng.standard_normal((cur_batch, n_bands))
        skewers /= np.maximum(np.linalg.norm(skewers, axis=1, keepdims=True), 1e-12)
        yield b_start, b_start + cur_batch, skewers.T


def calc_ppi(
    input_img: str,
    output_img: str,
    *,
    n_skewers: int = 1000,
    lower_thres: float = 0.0,
    upper_thres: float = 0.0,
    gain: float = 1.0,
    no_data_val: Optional[float] = None,
    valid_msk_img: Optional[str] = None,
    valid_msk_val: int = 1,
    rnd_seed: Optional[int] = None,
    gdalformat: str = "GTIFF",
    calc_stats: bool = True,
    use_pbar: bool = True,
    creation_opts: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Calculate the Pixel Purity Index (PPI; Boardman et al. 1995): every
    valid pixel is projected onto ``n_skewers`` random unit vectors
    ("skewers"), and each pixel counts how often it is the most extreme (or,
    with a threshold, near the most extreme) on a skewer. The image is
    streamed in two memory-bounded passes.

    PPI is normally run on the first few components of
    :func:`~rsgispy.imagespectral.transforms.calc_mnf`, which are
    legitimately negative, so unlike the unmixing functions values ``<= 0``
    are valid here: a pixel is skipped only when it is outside
    ``valid_msk_img``, non-finite or the no-data value in any band. Skipped
    pixels and pixels never extreme are both written as ``0``. Select
    endmembers from the counts with
    :func:`~rsgispy.imagespectral.endmember_extract.select_ppi_endmembers`
    (MNF -> PPI -> select -> unmix).

    Boardman, J.W., Kruse, F.A. and Green, R.O. (1995) Mapping target
    signatures via partial unmixing of AVIRIS data. Summaries of the Fifth
    JPL Airborne Earth Science Workshop, JPL Publication 95-1, 1, 23-26.

    :param input_img: Path to the input multi-band raster image file.
    :param output_img: Path to the output ``uint16`` PPI count raster file.
    :param n_skewers: Number of random skewer projections (Default = ``1000``).
    :param lower_thres: Distance (in gain-divided image units, along the
                        skewer) above the minimum projection within which a
                        pixel also counts as extreme (Default = ``0``: only
                        the minimum pixel counts).
    :param upper_thres: As ``lower_thres``, below the maximum projection
                        (Default = ``0``).
    :param gain: Positive divisor of the image values, applied when it is not
                 ``1`` (Default = ``1.0``).
    :param no_data_val: Input no-data value (Default = ``None``: the image
                        header's).
    :param valid_msk_img: Optional valid pixel mask on the same pixel grid as
                          ``input_img`` (Default = ``None``).
    :param valid_msk_val: Pixel value in ``valid_msk_img`` marking valid
                          pixels (Default = ``1``).
    :param rnd_seed: Optional random seed for reproducible projections.
    :param gdalformat: Output GDAL format name (Default = ``'GTIFF'``).
    :param calc_stats: If ``True``, compute statistics and pyramids on
                       ``output_img`` (Default = ``True``).
    :param use_pbar: If ``True``, display a tqdm progress bar during processing
                     (Default = ``True``).
    :param creation_opts: Optional GDAL creation options.

    .. versionchanged:: 0.5.1
       ``niters``, ``lthres``, ``uthres`` and ``img_gain`` were renamed
       ``n_skewers``, ``lower_thres``, ``upper_thres`` and ``gain``, all
       options are keyword-only, ``no_data_val`` and ``valid_msk_img`` were
       added, and the skewers are isotropic random unit vectors (they were
       uniform in a cube, which favours its diagonals), so counts differ.

    .. code:: python

        import rsgispy.imagespectral.endmembers as em

        em.calc_ppi("mnf_img.tif", "ppi_out.tif", n_skewers=5000, rnd_seed=42)
    """
    # pylint: disable=too-many-arguments
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    ensure_file_exists(input_img, "Input image")
    if int(n_skewers) < 1:
        raise rsgispy.RSGISPyException("n_skewers must be at least 1.")
    niters = int(n_skewers)
    gain = _check_gain(gain)
    lthres, uthres = float(lower_thres), float(upper_thres)
    if lthres < 0.0 or uthres < 0.0:
        raise rsgispy.RSGISPyException(
            "lower_thres and upper_thres must not be negative."
        )

    eff_seed = (
        int(rnd_seed)
        if rnd_seed is not None
        else int(np.random.default_rng().integers(0, 2**63 - 1))
    )
    u16_max = np.uint32(np.iinfo(np.uint16).max)

    with ExitStack() as stack:
        src = stack.enter_context(rasterio.open(input_img, "r"))
        n_bands = src.count
        height = src.height
        width = src.width
        nodatavals = (
            [no_data_val] * n_bands if no_data_val is not None else list(src.nodatavals)
        )
        msk_src = None
        if valid_msk_img is not None:
            ensure_file_exists(valid_msk_img, "Valid mask image")
            msk_src = stack.enter_context(rasterio.open(valid_msk_img, "r"))
            if not same_pixel_grid(src, msk_src, missing_crs_matches=True):
                raise rsgispy.RSGISPyException(
                    f"Valid mask '{valid_msk_img}' is not on the pixel grid of "
                    f"'{input_img}'."
                )

        def _msk(win: Window) -> Optional[np.ndarray]:
            if msk_src is None:
                return None
            return msk_src.read(1, window=win) == valid_msk_val

        global_min = np.full(niters, np.inf, dtype=np.float64)
        global_max = np.full(niters, -np.inf, dtype=np.float64)
        min_pxl_row = np.full(niters, -1, dtype=np.int64)
        min_pxl_col = np.full(niters, -1, dtype=np.int64)
        max_pxl_row = np.full(niters, -1, dtype=np.int64)
        max_pxl_col = np.full(niters, -1, dtype=np.int64)
        anchor: Optional[np.ndarray] = None
        has_valid = False

        # Pass 1: Stream windows to find global per-skewer extrema.
        for win in iter_dataset_windows(height, width, use_pbar=use_pbar):
            blk = src.read(window=win).astype(np.float64, copy=False)
            vld_flat, vld_pxls = _ppi_valid_block(blk, nodatavals, gain, _msk(win))
            if vld_pxls.shape[0] == 0:
                continue
            has_valid = True
            if anchor is None:
                anchor = vld_pxls[0].copy()
            shifted = vld_pxls - anchor
            vld_idx = np.flatnonzero(vld_flat)
            win_w = int(win.width)
            row_off = int(win.row_off)
            col_off = int(win.col_off)

            for b_start, b_end, skewers in _iter_ppi_skewer_batches(
                eff_seed, n_bands, niters
            ):
                proj = shifted @ skewers
                cur_batch = b_end - b_start
                cols_range = np.arange(cur_batch)

                t_min_idx = np.argmin(proj, axis=0)
                t_min_val = proj[t_min_idx, cols_range]
                g_min_slice = global_min[b_start:b_end]
                better_min = t_min_val < g_min_slice
                if np.any(better_min):
                    g_min_slice[better_min] = t_min_val[better_min]
                    hit_flat = vld_idx[t_min_idx[better_min]]
                    min_pxl_row[b_start:b_end][better_min] = row_off + (
                        hit_flat // win_w
                    )
                    min_pxl_col[b_start:b_end][better_min] = col_off + (
                        hit_flat % win_w
                    )

                t_max_idx = np.argmax(proj, axis=0)
                t_max_val = proj[t_max_idx, cols_range]
                g_max_slice = global_max[b_start:b_end]
                better_max = t_max_val > g_max_slice
                if np.any(better_max):
                    g_max_slice[better_max] = t_max_val[better_max]
                    hit_flat = vld_idx[t_max_idx[better_max]]
                    max_pxl_row[b_start:b_end][better_max] = row_off + (
                        hit_flat // win_w
                    )
                    max_pxl_col[b_start:b_end][better_max] = col_off + (
                        hit_flat % win_w
                    )

        # Pass 2: Accumulate per-tile counts in uint32 and clamp before uint16 write.
        dst = create_output_from_dataset(
            stack=stack,
            src=src,
            output_img=output_img,
            gdalformat=gdalformat,
            out_rio_dtype="uint16",
            count=1,
            creation_opts=creation_opts,
        )
        need_thresh_pass = (lthres != 0) or (uthres != 0)

        for win in iter_dataset_windows(height, width, use_pbar=use_pbar):
            win_h = int(win.height)
            win_w = int(win.width)
            row_off = int(win.row_off)
            col_off = int(win.col_off)
            tile_counts = np.zeros((win_h, win_w), dtype=np.uint32)

            if has_valid:
                if lthres == 0:
                    in_win = (
                        (min_pxl_row >= row_off)
                        & (min_pxl_row < row_off + win_h)
                        & (min_pxl_col >= col_off)
                        & (min_pxl_col < col_off + win_w)
                    )
                    if np.any(in_win):
                        np.add.at(
                            tile_counts,
                            (
                                min_pxl_row[in_win] - row_off,
                                min_pxl_col[in_win] - col_off,
                            ),
                            np.uint32(1),
                        )
                if uthres == 0:
                    in_win = (
                        (max_pxl_row >= row_off)
                        & (max_pxl_row < row_off + win_h)
                        & (max_pxl_col >= col_off)
                        & (max_pxl_col < col_off + win_w)
                    )
                    if np.any(in_win):
                        np.add.at(
                            tile_counts,
                            (
                                max_pxl_row[in_win] - row_off,
                                max_pxl_col[in_win] - col_off,
                            ),
                            np.uint32(1),
                        )
                if need_thresh_pass and anchor is not None:
                    blk = src.read(window=win).astype(np.float64, copy=False)
                    vld_flat, vld_pxls = _ppi_valid_block(
                        blk, nodatavals, gain, _msk(win)
                    )
                    if vld_pxls.shape[0] > 0:
                        shifted = vld_pxls - anchor
                        vld_counts = np.zeros(
                            vld_pxls.shape[0], dtype=np.uint32
                        )
                        for b_start, b_end, skewers in _iter_ppi_skewer_batches(
                            eff_seed, n_bands, niters
                        ):
                            proj = shifted @ skewers
                            if lthres != 0:
                                g_min = global_min[b_start:b_end][
                                    np.newaxis, :
                                ]
                                vld_counts += np.sum(
                                    proj <= (g_min + lthres),
                                    axis=1,
                                    dtype=np.uint32,
                                )
                            if uthres != 0:
                                g_max = global_max[b_start:b_end][
                                    np.newaxis, :
                                ]
                                vld_counts += np.sum(
                                    proj >= (g_max - uthres),
                                    axis=1,
                                    dtype=np.uint32,
                                )
                        tile_counts.ravel()[vld_flat] += vld_counts

            tile_out = np.minimum(tile_counts, u16_max).astype(np.uint16)
            dst.write(tile_out, 1, window=win)

    if calc_stats:
        pop_img_stats(
            output_img,
            no_data_val=0,
            calc_pyramids=True,
            use_pbar=use_pbar,
        )


def _library_from_flat(df: pd.DataFrame) -> pd.DataFrame:
    """Spectral library from flat ``"<class>::<spectrum>"`` column names."""
    classes, names = [], []
    for col in df.columns:
        col_s = str(col)
        if LIBRARY_SEP not in col_s:
            raise rsgispy.RSGISPyException(
                f"Spectral library column '{col_s}' is not of the form "
                f"'<class>{LIBRARY_SEP}<spectrum>'."
            )
        cls, name = col_s.split(LIBRARY_SEP, 1)
        classes.append(cls)
        names.append(name)
    flat = df.copy()
    flat.columns = names
    return make_spectral_library(flat, classes)


def make_spectral_library(
    spectra: pd.DataFrame,
    classes: Union[Sequence[str], Dict[str, str], pd.Series],
) -> pd.DataFrame:
    """
    Build a spectral library: a :class:`pandas.DataFrame` with bands as rows
    and one column per spectrum, the columns a two-level
    :class:`pandas.MultiIndex` (``class``, ``spectrum``). A class is a bundle
    of spectra of one material (e.g. several vegetation spectra), as used by
    :mod:`rsgispy.imagespectral.mesma`.

    :param spectra: DataFrame of spectra (bands as rows, unique spectrum
                    names as columns), e.g. from :func:`read_endmembers_df`.
    :param classes: The class of each spectrum: a sequence in column order,
                    or a mapping (or Series) from spectrum name to class.
    :return: The spectral library.

    .. code:: python

        import rsgispy.imagespectral.endmembers as em

        spectra = em.read_endmembers_df("spectra.csv")
        lib = em.make_spectral_library(spectra, ["veg", "veg", "soil", "soil"])
        em.write_spectral_library(lib, "library.csv")
    """
    flat = _normalise_endmembers_df(spectra)
    names = list(flat.columns)
    if isinstance(classes, (dict, pd.Series)):
        cls_map = {str(k): str(v) for k, v in dict(classes).items()}
        missing = [n for n in names if n not in cls_map]
        if missing:
            raise rsgispy.RSGISPyException(f"No classes given for spectra {missing}.")
        cls_list = [cls_map[n] for n in names]
    else:
        cls_list = [str(c) for c in classes]
        if len(cls_list) != len(names):
            raise rsgispy.RSGISPyException(
                f"{len(cls_list)} classes were given for {len(names)} spectra."
            )
    lib = flat.copy()
    lib.columns = pd.MultiIndex.from_arrays([cls_list, names], names=["class", "spectrum"])
    return lib


def coerce_spectral_library(
    library: Union[pd.DataFrame, str, os.PathLike],
    *,
    gain: float = 1.0,
    file_format: Optional[str] = None,
) -> pd.DataFrame:
    """
    Resolve a spectral library given as a DataFrame with (``class``,
    ``spectrum``) columns, a DataFrame with flat ``"<class>::<spectrum>"``
    columns, or a file written by :func:`write_spectral_library`, divided by
    ``gain`` when it is not ``1``.

    :param library: The library or its file path.
    :param gain: Positive divisor of the spectra (Default = ``1.0``).
    :param file_format: Optional table format of a library file.
    :return: The spectral library (see :func:`make_spectral_library`).
    """
    gain = _check_gain(gain)
    if isinstance(library, pd.DataFrame):
        if isinstance(library.columns, pd.MultiIndex):
            if library.columns.nlevels != 2:
                raise rsgispy.RSGISPyException(
                    "A spectral library needs two column levels (class, spectrum)."
                )
            classes = [str(c) for c in library.columns.get_level_values(0)]
            flat = library.copy()
            flat.columns = [str(c) for c in library.columns.get_level_values(1)]
            lib = make_spectral_library(flat, classes)
        else:
            lib = _library_from_flat(library)
    else:
        lib = _library_from_flat(read_endmembers_df(library, file_format=file_format))
    if gain != 1.0:
        lib = lib / gain
    return lib


def library_classes(library: pd.DataFrame) -> pd.Series:
    """
    The class of each spectrum of a spectral library, as a
    :class:`pandas.Series` indexed by spectrum name (in column order).

    :param library: Spectral library (see :func:`make_spectral_library`).
    :return: Series of class names.
    """
    lib = coerce_spectral_library(library)
    return pd.Series(
        list(lib.columns.get_level_values("class")),
        index=pd.Index(list(lib.columns.get_level_values("spectrum")), name="spectrum"),
        name="class",
    )


def write_spectral_library(
    library: pd.DataFrame,
    out_file: Union[str, os.PathLike],
    file_format: Optional[str] = None,
) -> None:
    """
    Write a spectral library with :func:`write_endmembers_df`, its columns
    named ``"<class>::<spectrum>"``.

    :param library: Spectral library (see :func:`make_spectral_library`).
    :param out_file: Output file path (any :func:`write_endmembers_df` format).
    :param file_format: Optional format name overriding the file extension.
    """
    lib = coerce_spectral_library(library)
    flat = lib.copy()
    flat.columns = [f"{c}{LIBRARY_SEP}{n}" for c, n in lib.columns]
    write_endmembers_df(flat, out_file, file_format=file_format)


def read_spectral_library(
    library_file: Union[str, os.PathLike],
    file_format: Optional[str] = None,
    gain: float = 1.0,
) -> pd.DataFrame:
    """
    Read a spectral library written by :func:`write_spectral_library` (any
    :func:`read_endmembers_df` format, columns ``"<class>::<spectrum>"``).

    :param library_file: Path to the library file.
    :param file_format: Optional format name overriding the file extension.
    :param gain: Positive divisor of the spectra (Default = ``1.0``).
    :return: The spectral library (see :func:`make_spectral_library`).
    """
    return coerce_spectral_library(library_file, gain=gain, file_format=file_format)
