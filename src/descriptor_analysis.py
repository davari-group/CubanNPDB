import re
import string
from itertools import combinations
from math import ceil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from joblib import Parallel, delayed
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from PIL import Image
from scipy.stats import ks_2samp, rankdata, wasserstein_distance
from statsmodels.stats.multitest import multipletests

# Root directory for all descriptor-analysis outputs.
OUTPUT_ROOT = Path("../results/descriptor_analysis")

# Separate output directories by analysis type.
OUTPUT_DIRS = {
    "discrete": OUTPUT_ROOT / "discrete",
    "continuous": OUTPUT_ROOT / "continuous",
    "statistics": OUTPUT_ROOT / "statistics",
    "pairwise": OUTPUT_ROOT / "pairwise",
}

# Consistent styles assigned to each database across all figures.
PALETTE_DB = {
    "Cuban-NPDB": "#ffbd3a",
    "FDA-approved drugs": "#023743FF",
    "LANaPDB": "#72874EFF",
    "COCONUT": "#476F84FF",
}

LINESTYLES = ["-", "-", "-", "-"]

CONTINUOUS_ORDER = [
    "COCONUT",
    "LANaPDB",
    "FDA-approved drugs",
    "Cuban-NPDB",
]

DISCRETE_ORDER = [
    "Cuban-NPDB",
    "FDA-approved drugs",
    "LANaPDB",
    "COCONUT",
]

STATS_DB_ORDER = [
    "Cuban-NPDB",
    "FDA-approved drugs",
    "LANaPDB",
    "COCONUT",
]


# ----------------------------------------------------------------------
# Utility functions
# ----------------------------------------------------------------------

def sanitize_filename(name):
    """Convert a name into a filesystem-safe filename."""
    name = str(name).strip()
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"[^A-Za-z0-9._-]", "", name)
    return name.lower()


def get_output_path(category, file_name, extension=".png"):
    """
    Construct an output path inside the requested analysis directory.
    """
    if category not in OUTPUT_DIRS:
        raise ValueError(
            f"Unknown output category '{category}'. "
            f"Available categories: {list(OUTPUT_DIRS)}"
        )

    output_dir = OUTPUT_DIRS[category]
    output_dir.mkdir(parents=True, exist_ok=True)

    return output_dir / f"{sanitize_filename(file_name)}{extension}"


# ----------------------------------------------------------------------
# Discrete descriptor utilities
# ----------------------------------------------------------------------

def build_discrete_tables(df, group_col, cols, normalize=True):
    """
    Build frequency tables for discrete descriptors.

    Frequencies are normalized independently within each group when
    ``normalize=True`` so that database size does not determine bar heights.
    """
    if group_col not in df.columns:
        raise KeyError(f"Grouping column '{group_col}' not found in DataFrame.")

    tables = {}

    for col in cols:
        if col not in df.columns:
            raise KeyError(f"Descriptor column '{col}' not found in DataFrame.")

        table = pd.crosstab(
            df[col],
            df[group_col],
            dropna=False,
        )

        if normalize:
            group_totals = table.sum(axis=0).replace(0, np.nan)
            table = table.div(group_totals, axis=1)

        tables[col] = table

    return tables

### Continuous descriptor utilities
def _prepare_continuous_data(
    df,
    x,
    group_col,
):
    """
    Prepare numeric, non-missing data for continuous distribution plots.
    """
    if x not in df.columns:
        raise KeyError(f"Descriptor '{x}' not found in dataframe.")

    if group_col not in df.columns:
        raise KeyError(f"Grouping column '{group_col}' not found in dataframe.")

    plot_data = df[[group_col, x]].copy()

    plot_data[x] = pd.to_numeric(
        plot_data[x],
        errors="coerce",
    )

    plot_data = plot_data.dropna(
        subset=[group_col, x]
    )

    return plot_data


def _get_database_order(
    df,
    group_col,
    x,
    draw_order=None,
    palette=None,
):
    """
    Determine the plotting order while retaining only groups containing
    valid observations for the selected descriptor.
    """
    if draw_order is None:
        if palette is not None:
            draw_order = list(palette.keys())
        else:
            draw_order = df[group_col].dropna().unique().tolist()

    present = df[group_col].dropna().unique().tolist()

    order = [
        group
        for group in draw_order
        if (
            group in present
            and df.loc[df[group_col] == group, x].notna().any()
        )
    ]

    # Append groups not explicitly included in draw_order.
    order += [
        group
        for group in present
        if (
            group not in order
            and df.loc[df[group_col] == group, x].notna().any()
        )
    ]

    return order


def _get_quantile_xlim(
    df,
    x,
    clip_q=(0.001, 0.999),
):
    """
    Determine plotting limits from descriptor quantiles.
    """
    if clip_q is None:
        return None

    values = pd.to_numeric(
        df[x],
        errors="coerce",
    ).dropna()

    if values.empty:
        return None

    qlo, qhi = values.quantile(clip_q)

    if not np.isfinite(qlo) or not np.isfinite(qhi):
        return None

    if qlo == qhi:
        return None

    return qlo, qhi

def plot_kde_continuous_distribution(
    df,
    x,
    group_col="database",
    common_norm=False,
    clip_q=(0.001, 0.999),
    xlim=None,
    ylim=None,
    figsize=(9, 8),
    palette=None,
    lw=3,
    y_max_ticks=6,
    show_legend=False,
    legend_fontsize=14,
    save=False,
    file_name=None,
    linestyles=None,
    draw_order=None,
    show=True,
):
    """
    Plot the KDE distribution of one descriptor across databases.

    `y_max_ticks` limits the Y-axis to approximately that maximum
    number of major ticks. Set to None to use Matplotlib defaults.
    """

    plot_data = _prepare_continuous_data(df, x, group_col)

    if plot_data.empty:
        raise ValueError(
            f"No valid numeric observations available for '{x}'."
        )

    palette = PALETTE_DB if palette is None else palette

    if draw_order is None:
        draw_order = CONTINUOUS_ORDER

    order = _get_database_order(
        plot_data,
        group_col,
        x,
        draw_order=draw_order,
        palette=palette,
    )

    if not order:
        raise ValueError(
            f"No valid groups available for descriptor '{x}'."
        )

    if linestyles is None:
        linestyles = ["-"] * len(order)

    if xlim is None:
        xlim = _get_quantile_xlim(
            plot_data,
            x,
            clip_q=clip_q,
        )

    fig, ax = plt.subplots(figsize=figsize)

    plotted_groups = []
    n_total = len(plot_data)

    for i, database in enumerate(order):

        values = plot_data.loc[
            plot_data[group_col].eq(database),
            x,
        ]

        if values.nunique() < 2:
            continue

        sns.kdeplot(
            x=values,
            linewidth=lw,
            color=palette.get(database, "#333333"),
            linestyle=linestyles[i % len(linestyles)],
            label=database,
            ax=ax,
            zorder=i + 1,
        )

        if common_norm and ax.lines:
            line = ax.lines[-1]
            line.set_ydata(
                line.get_ydata()
                * (len(values) / n_total)
            )

        plotted_groups.append(database)

    if not plotted_groups:
        plt.close(fig)
        raise ValueError(
            f"KDE could not be calculated for '{x}'. "
            "Check the number of unique observations in each group."
        )

    if xlim is not None:
        ax.set_xlim(*xlim)

    if ylim is not None:
        ax.set_ylim(*ylim)

    if y_max_ticks is not None:
        ax.yaxis.set_major_locator(
            MaxNLocator(nbins=y_max_ticks)
        )

    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_linewidth(1.8)
    ax.spines["bottom"].set_linewidth(1.8)

    ax.tick_params(
        axis="both",
        which="major",
        pad=5,
        labelsize=25,
    )

    ax.set_xlabel(
        x,
        fontsize=32,
        labelpad=10,
    )

    ax.set_ylabel(
        "Probability density",
        fontsize=32,
        labelpad=10,
    )

    if show_legend:

        handles = [
            line
            for line in ax.get_lines()
            if line.get_label() in plotted_groups
        ]

        handles.sort(
            key=lambda line:
            plotted_groups.index(line.get_label())
        )

        ax.legend(
            handles,
            [handle.get_label() for handle in handles],
            loc="upper center",
            bbox_to_anchor=(0.445, -0.12),
            ncol=min(4, len(handles)),
            frameon=True,
            fontsize=legend_fontsize,
            borderaxespad=0.0,
            handlelength=1.5,
            columnspacing=1.0,
            labelspacing=0.4,
        )

    fig.tight_layout()

    if save:

        fname = x if file_name is None else file_name

        out_path = get_output_path(
            "continuous",
            f"{fname}_kde",
        )

        fig.savefig(
            out_path,
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.05,
        )

        print(f"Saved: {out_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return ax

def plot_ecdf_continuous_distribution(
    df,
    x,
    group_col="database",
    xlim=None,
    ylim=(0, 1),
    clip_q=(0.001, 0.999),
    figsize=(9, 8),
    palette=None,
    lw=3,
    y_max_ticks=6,
    show_legend=False,
    legend_fontsize=14,
    save=False,
    file_name=None,
    linestyles=None,
    draw_order=None,
    show=True,
):
    """
    Plot the empirical cumulative distribution of one descriptor.

    `y_max_ticks` limits the Y-axis to approximately that maximum
    number of major ticks. Set to None to use Matplotlib defaults.
    """

    plot_data = _prepare_continuous_data(
        df,
        x,
        group_col,
    )

    if plot_data.empty:
        raise ValueError(
            f"No valid numeric observations available for '{x}'."
        )

    palette = PALETTE_DB if palette is None else palette

    if draw_order is None:
        draw_order = CONTINUOUS_ORDER

    order = _get_database_order(
        plot_data,
        group_col,
        x,
        draw_order=draw_order,
        palette=palette,
    )

    if not order:
        raise ValueError(
            f"No valid groups available for descriptor '{x}'."
        )

    if linestyles is None:
        linestyles = ["-"] * len(order)

    if xlim is None:
        xlim = _get_quantile_xlim(
            plot_data,
            x,
            clip_q=clip_q,
        )

    fig, ax = plt.subplots(figsize=figsize)

    plotted_groups = []

    for i, database in enumerate(order):

        values = np.sort(
            plot_data.loc[
                plot_data[group_col].eq(database),
                x,
            ].to_numpy()
        )

        if values.size == 0:
            continue

        cumulative = (
            np.arange(1, values.size + 1)
            / values.size
        )

        ax.step(
            values,
            cumulative,
            where="post",
            color=palette.get(database, "#333333"),
            linestyle=linestyles[i % len(linestyles)],
            linewidth=lw,
            label=database,
            zorder=i + 1,
        )

        plotted_groups.append(database)

    if not plotted_groups:
        plt.close(fig)
        raise ValueError(
            f"ECDF could not be calculated for '{x}'."
        )

    if xlim is not None:
        ax.set_xlim(*xlim)

    if ylim is not None:
        ax.set_ylim(*ylim)

    if y_max_ticks is not None:
        ax.yaxis.set_major_locator(
            MaxNLocator(nbins=y_max_ticks)
        )

    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_linewidth(1.8)
    ax.spines["bottom"].set_linewidth(1.8)

    ax.tick_params(
        axis="both",
        which="major",
        pad=5,
        labelsize=25,
    )

    ax.set_xlabel(
        x,
        fontsize=32,
        labelpad=10,
    )

    ax.set_ylabel(
        "Cumulative probability",
        fontsize=32,
        labelpad=10,
    )

    if show_legend:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.445, -0.12),
            ncol=min(4, len(plotted_groups)),
            frameon=True,
            fontsize=legend_fontsize,
            borderaxespad=0.0,
            handlelength=1.5,
            columnspacing=1.0,
            labelspacing=0.4,
        )

    fig.tight_layout()

    if save:

        fname = x if file_name is None else file_name

        out_path = get_output_path(
            "continuous",
            f"{fname}_ecdf",
        )

        fig.savefig(
            out_path,
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.05,
        )

        print(f"Saved: {out_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return ax

def plot_continuous_distribution(
    df,
    x,
    group_col="database",
    common_norm=False,
    clip_q=(0.001, 0.999),
    kde_xlim=None,
    kde_ylim=None,
    ecdf_xlim=None,
    ecdf_ylim=(0, 1),
    figsize=(9, 8),
    palette=None,
    lw=3,
    y_max_ticks=6,
    show_legend=False,
    legend_fontsize=14,
    save=True,
    file_name=None,
    linestyles=None,
    draw_order=None,
    show=True,
):
    """
    Generate independent KDE and ECDF figures for one descriptor.
    """

    file_name = x if file_name is None else file_name

    kde_ax = plot_kde_continuous_distribution(
        df=df,
        x=x,
        group_col=group_col,
        common_norm=common_norm,
        clip_q=clip_q,
        xlim=kde_xlim,
        ylim=kde_ylim,
        figsize=figsize,
        palette=palette,
        lw=lw,
        y_max_ticks=y_max_ticks,
        show_legend=show_legend,
        legend_fontsize=legend_fontsize,
        save=save,
        file_name=file_name,
        linestyles=linestyles,
        draw_order=draw_order,
        show=show,
    )

    ecdf_ax = plot_ecdf_continuous_distribution(
        df=df,
        x=x,
        group_col=group_col,
        xlim=ecdf_xlim,
        ylim=ecdf_ylim,
        clip_q=clip_q,
        figsize=figsize,
        palette=palette,
        lw=lw,
        y_max_ticks=y_max_ticks,
        show_legend=show_legend,
        legend_fontsize=legend_fontsize,
        save=save,
        file_name=file_name,
        linestyles=linestyles,
        draw_order=draw_order,
        show=show,
    )

    return kde_ax, ecdf_ax

def plot_discrete_distribution(
    tabs_dict,
    descriptor,
    xlabel=None,
    ylabel="Fraction",
    xlim=None,
    ylim=None,
    figsize=(9, 8),
    palette=None,
    rotate_xticks=0,
    y_max_ticks=6,
    show_legend=False,
    legend_fontsize=14,
    save=True,
    file_name=None,
    include_pct=None,
    include_agg="mean",
    min_frequency=0.0,
    draw_order=None,
    show=True,
):
    """
    Plot the normalized distribution of a discrete descriptor across databases.

    Parameters
    ----------
    tabs_dict : dict
        Descriptor-specific frequency tables produced by
        `build_discrete_tables()`.

    descriptor : str
        Descriptor to plot.

    include_pct : float, optional
        Show the shortest contiguous range containing the requested fraction
        of the aggregated distribution mass. May be expressed as a fraction
        (e.g. 0.95) or percentage (e.g. 95).

    include_agg : {"mean", "sum", "max"}, default="mean"
        Aggregation used when determining the `include_pct` range.

    min_frequency : float or None, default=0
        Minimum normalized frequency required for an X category to be shown.

        A category is retained when its frequency reaches this threshold in
        at least one database. Therefore, the maximum frequency across
        databases is used.

        Example:
            0.005 = 0.5%

        Set to None or 0 to disable frequency filtering.

    y_max_ticks : int or None, default=6
        Approximate maximum number of major Y-axis ticks.

    Notes
    -----
    Frequency filtering affects visualization only. It does not modify the
    underlying descriptor data or statistical analyses.
    """

    # ------------------------------------------------------------------
    # Validate descriptor
    # ------------------------------------------------------------------

    if descriptor not in tabs_dict:
        raise KeyError(
            f"Descriptor '{descriptor}' not found in tabs_dict."
        )

    tab = tabs_dict[descriptor].copy()

    palette = PALETTE_DB if palette is None else palette

    if draw_order is None:
        draw_order = DISCRETE_ORDER

    # ------------------------------------------------------------------
    # Database order
    # ------------------------------------------------------------------

    cols_present = tab.columns.tolist()

    cols_in_order = [
        column
        for column in draw_order
        if column in cols_present
    ]

    cols_in_order.extend(
        column
        for column in cols_present
        if column not in cols_in_order
    )

    tab = tab.reindex(
        columns=cols_in_order
    )

    # ------------------------------------------------------------------
    # Remove very rare X categories
    # ------------------------------------------------------------------

    if min_frequency is not None:

        min_frequency = float(min_frequency)

        if not 0 <= min_frequency <= 1:
            raise ValueError(
                "min_frequency must be between 0 and 1."
            )

        if min_frequency > 0:

            category_frequency = (
                tab.fillna(0)
                .max(axis=1)
            )

            tab = tab.loc[
                category_frequency >= min_frequency
            ]

            if tab.empty:
                raise ValueError(
                    f"No categories remain for '{descriptor}' after applying "
                    f"min_frequency={min_frequency}."
                )

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------

    colors = [
        palette.get(column, "#333333")
        for column in tab.columns
    ]

    fig, ax = plt.subplots(
        figsize=figsize
    )

    tab.plot(
        kind="bar",
        ax=ax,
        width=0.9,
        edgecolor="black",
        linewidth=0.9,
        color=colors,
        legend=False,
    )

    # ------------------------------------------------------------------
    # X-axis limits
    # ------------------------------------------------------------------

    if xlim is not None:

        ax.set_xlim(*xlim)

    elif include_pct is not None:

        aggregators = {
            "mean": lambda frame:
                frame.fillna(0).mean(axis=1),

            "sum": lambda frame:
                frame.fillna(0).sum(axis=1),

            "max": lambda frame:
                frame.fillna(0).max(axis=1),
        }

        if include_agg not in aggregators:
            raise ValueError(
                "include_agg must be one of: "
                "'mean', 'sum', or 'max'."
            )

        pct = float(include_pct)

        if pct > 1:
            pct /= 100.0

        if not 0 < pct <= 1:
            raise ValueError(
                "include_pct must be in (0, 1] "
                "or expressed as a percentage in (0, 100]."
            )

        row_mass = (
            aggregators[include_agg](tab)
            .to_numpy(dtype=float)
        )

        total = row_mass.sum()

        if total > 0:

            target = pct * total

            left = 0
            current = 0.0

            best_left = 0
            best_right = len(row_mass) - 1
            best_len = len(row_mass) + 1

            for right, value in enumerate(row_mass):

                current += value

                while (
                    left <= right
                    and current - row_mass[left] >= target
                ):
                    current -= row_mass[left]
                    left += 1

                if (
                    current >= target
                    and (right - left + 1) < best_len
                ):
                    best_left = left
                    best_right = right
                    best_len = right - left + 1

            ax.set_xlim(
                best_left - 0.5,
                best_right + 0.5,
            )

    else:

        nonzero = np.flatnonzero(
            tab.gt(0)
            .any(axis=1)
            .to_numpy()
        )

        if nonzero.size:
            ax.set_xlim(
                nonzero[0] - 0.5,
                nonzero[-1] + 0.5,
            )

    # ------------------------------------------------------------------
    # Y-axis
    # ------------------------------------------------------------------

    if ylim is not None:
        ax.set_ylim(*ylim)

    if y_max_ticks is not None:
        ax.yaxis.set_major_locator(
            MaxNLocator(nbins=y_max_ticks)
        )

    # ------------------------------------------------------------------
    # Aesthetics
    # ------------------------------------------------------------------

    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)

    ax.spines["left"].set_linewidth(1.8)
    ax.spines["bottom"].set_linewidth(1.8)

    ax.tick_params(
        axis="both",
        which="major",
        pad=5,
        labelsize=25,
    )

    ax.tick_params(
        axis="x",
        labelrotation=rotate_xticks,
    )

    ax.set_xlabel(
        descriptor if xlabel is None else xlabel,
        fontsize=32,
        labelpad=10,
    )

    ax.set_ylabel(
        ylabel,
        fontsize=32,
        labelpad=10,
    )

    # ------------------------------------------------------------------
    # Legend
    # ------------------------------------------------------------------

    if show_legend and len(tab.columns):

        handles = [
            Patch(
                facecolor=palette.get(column, "#333333"),
                edgecolor="black",
                linewidth=1.0,
            )
            for column in tab.columns
        ]

        ax.legend(
            handles,
            list(tab.columns),
            loc="upper center",
            bbox_to_anchor=(0.445, -0.18),
            ncol=min(4, len(tab.columns)),
            frameon=True,
            fontsize=legend_fontsize,
            borderaxespad=0.0,
            handlelength=1.5,
            columnspacing=1.0,
            labelspacing=0.4,
        )

    fig.tight_layout()

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    if save:

        fname = (
            descriptor
            if file_name is None
            else file_name
        )

        out_path = get_output_path(
            "discrete",
            fname,
        )

        fig.savefig(
            out_path,
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.05,
        )

        print(f"Saved: {out_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return ax

def make_image_grid(
    image_paths,
    out_path=None,
    ncols=3,
    labels="auto",
    panel_label_pos=(-0.04, 0.92),
    panel_label_kwargs=None,
    figsize=None,
    dpi=600,
    hspace=0.03,
    wspace=0.03,
    facecolor="white",
    interpolation="antialiased",
    save=True,
    show=True,
    root_dir=None,
):
    """
    Assemble previously generated image files into a manuscript-ready panel.

    Parameters
    ----------
    image_paths : list of str or pathlib.Path
        Paths to the individual images.

    out_path : str or pathlib.Path, optional
        Path for the assembled figure.

    ncols : int, default=3
        Number of columns in the panel.

    labels : {"auto", None} or list of str, default="auto"
        Panel labels.
        - "auto": a), b), c), ...
        - None: no labels
        - list: user-defined labels

    panel_label_pos : tuple, default=(-0.04, 0.92)
        Position of panel labels in axes-fraction coordinates.

    panel_label_kwargs : dict, optional
        Keyword arguments passed to `ax.annotate()`.

    figsize : tuple, optional
        Figure size in inches. If None, estimated from the first
        available image.

    dpi : int, default=600
        Resolution of the assembled figure.

    hspace : float, default=0.03
        Vertical spacing between panels.

    wspace : float, default=0.03
        Horizontal spacing between panels.

    facecolor : str, default="white"
        Figure background color.

    interpolation : str, default="antialiased"
        Image interpolation passed to `imshow()`.

    save : bool, default=True
        Whether to save the assembled figure.

    show : bool, default=True
        Whether to display the assembled figure.

    root_dir : str or pathlib.Path, optional
        Base directory used to resolve relative image paths and output paths.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Assembled figure.

    axes : list of matplotlib.axes.Axes
        Axes corresponding to each panel.
    """

    # Validate input
    if not image_paths:
        raise ValueError("image_paths must contain at least one image.")

    if ncols < 1:
        raise ValueError("ncols must be >= 1.")

    # Resolve paths
    root = Path(root_dir) if root_dir is not None else None

    def resolve_path(path):
        path = Path(path)

        if path.is_absolute() or root is None:
            return path

        return root / path

    image_paths = [
        resolve_path(path)
        for path in image_paths
    ]

    if out_path is not None:
        out_path = resolve_path(out_path)

    # Check image existence

    exists_mask = [
        path.exists()
        for path in image_paths
    ]

    if not any(exists_mask):
        raise FileNotFoundError(
            "None of the provided image paths exist. "
            f"Tried: {[str(path) for path in image_paths]}"
        )

    # Determine grid dimensions
    n_images = len(image_paths)
    nrows = ceil(n_images / ncols)

    # Determine figure size
    if figsize is None:

        first_idx = exists_mask.index(True)

        with Image.open(image_paths[first_idx]) as image:
            width, height = image.size

        aspect = height / width if width else 1.0

        cell_width = 6.0
        cell_height = cell_width * aspect

        figsize = (
            cell_width * ncols,
            cell_height * nrows,
        )

    # Panel labels
    if labels == "auto":

        panel_labels = [
            f"{letter})"
            for letter in string.ascii_lowercase[:n_images]
        ]

    elif labels is None:

        panel_labels = [None] * n_images

    else:

        if len(labels) != n_images:
            raise ValueError(
                "Length of labels must match the number of images."
            )

        panel_labels = list(labels)

    if panel_label_kwargs is None:
        panel_label_kwargs = {
            "fontsize": 36,
            "weight": "bold",
            "color": "black",
        }

    # Create figure
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        dpi=dpi,
        facecolor=facecolor,
    )

    # Always work with a flat list of axes.
    if isinstance(axes, mpl.axes.Axes):
        axes = [axes]
    else:
        axes = list(np.asarray(axes).flat)

    # Populate panels
    for i, ax in enumerate(axes):

        # Empty axes beyond the number of images.
        if i >= n_images:
            ax.axis("off")
            continue

        path = image_paths[i]

        if path.exists():

            image = plt.imread(path)

            ax.imshow(
                image,
                interpolation=interpolation,
            )

        else:

            ax.text(
                0.5,
                0.5,
                f"Not found:\n{path.name}",
                ha="center",
                va="center",
                fontsize=12,
            )

            ax.set_facecolor("#f0f0f0")

        ax.axis("off")

        # Panel label
        if panel_labels[i] is not None:

            ax.annotate(
                panel_labels[i],
                xy=panel_label_pos,
                xycoords="axes fraction",
                **panel_label_kwargs,
            )

    # Adjust panel spacing
    fig.subplots_adjust(
        hspace=hspace,
        wspace=wspace,
    )

    # Save
    if save:

        if out_path is None:
            raise ValueError(
                "out_path must be provided when save=True."
            )

        out_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig.savefig(
            out_path,
            bbox_inches="tight",
            pad_inches=0.02,
            dpi=dpi,
            facecolor=facecolor,
        )

        print(f"Saved grid to: {out_path}")

    # Display
    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, axes

def _compute_descriptor_pairs(
    descriptor,
    descriptor_data,
    database_pairs,
):
    """
    Compute pairwise statistics for one descriptor.
    """
    rows = []

    for database_1, database_2 in database_pairs:
        x = descriptor_data[database_1]
        y = descriptor_data[database_2]

        if x.size == 0 or y.size == 0:
            ks_statistic = np.nan
            p_value = np.nan
            wasserstein = np.nan
            delta = np.nan

        else:
            ks = ks_2samp(
                x,
                y,
                alternative="two-sided",
                method="auto",
            )

            combined = np.concatenate((x, y))
            ranks = rankdata(combined, method="average")
            n_x = x.size
            n_y = y.size
            u_x = ranks[:n_x].sum() - n_x * (n_x + 1) / 2

            ks_statistic = ks.statistic
            p_value = ks.pvalue
            wasserstein = wasserstein_distance(x, y)
            delta = 2 * u_x / (n_x * n_y) - 1

        rows.append({
            "descriptor": descriptor,
            "database_1": database_1,
            "database_2": database_2,
            "KS statistic": ks_statistic,
            "p-value": p_value,
            "Wasserstein distance": wasserstein,
            "Cliff's delta": delta,
        })

    return rows


def compute_general_statistics(
    df,
    descriptors,
    db_order,
    group_col="database",
    n_jobs=1,
    save=True,
    file_name="general_statistics.xlsx",
    output_dir=None,
):
    """
    Calculate descriptive and pairwise statistics for molecular descriptors.

    Descriptive statistics:
        count, mean, sample standard deviation, minimum, Q1, median, Q3,
        and maximum.

    Pairwise statistics:
        two-sample Kolmogorov-Smirnov statistic and p-value,
        Wasserstein distance, and Cliff's delta.

    KS p-values are adjusted across all descriptor/database comparisons
    using the Benjamini-Hochberg false discovery rate procedure.

    No explicit rounding is applied to statistical results.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataframe.
    descriptors : sequence of str
        Descriptor columns to analyze.
    db_order : sequence of str
        Ordered database names. This order determines pair orientation and
        therefore the sign of Cliff's delta.
    group_col : str, default="database"
        Column identifying the database.
    n_jobs : int, default=1
        Number of parallel workers for pairwise calculations.
        Use -1 for all available CPUs.
    save : bool, default=True
        Whether to export the results to Excel.
    file_name : str, default="general_statistics.xlsx"
        Excel output filename.
    output_dir : str or pathlib.Path, optional
        Output directory. If None, uses OUTPUT_DIRS["statistics"].

    Returns
    -------
    dict
        Dictionary containing descriptive, KS, Wasserstein, and Cliff's
        delta result DataFrames.
    """
    if group_col not in df.columns:
        raise KeyError(f"Grouping column '{group_col}' not found.")

    if n_jobs == 0:
        raise ValueError("n_jobs cannot be 0.")

    descriptors = list(dict.fromkeys(descriptors))
    db_order = list(dict.fromkeys(db_order))

    if not descriptors:
        raise ValueError("No descriptors were provided.")

    if len(db_order) < 2:
        raise ValueError(
            "At least two databases are required for pairwise comparisons."
        )

    missing_descriptors = [
        descriptor
        for descriptor in descriptors
        if descriptor not in df.columns
    ]
    if missing_descriptors:
        raise KeyError(
            f"Descriptor columns not found: {missing_descriptors}"
        )

    available_groups = set(df[group_col].dropna().unique())
    missing_groups = [
        database
        for database in db_order
        if database not in available_groups
    ]
    if missing_groups:
        raise ValueError(
            f"Groups not found in '{group_col}': {missing_groups}"
        )

    database_pairs = list(combinations(db_order, 2))

    # Convert descriptor values once and fail explicitly on unexpected
    # non-numeric entries.
    numeric = df[descriptors].apply(pd.to_numeric, errors="coerce")
    failed_conversion = (
        df[descriptors].notna() & numeric.isna()
    ).sum()
    failed_conversion = failed_conversion[failed_conversion > 0]

    if not failed_conversion.empty:
        raise ValueError(
            "Non-numeric descriptor values detected after processing: "
            f"{failed_conversion.to_dict()}"
        )

    # 1. Descriptive statistics
    descriptive_frames = []

    for descriptor in descriptors:
        descriptor_stats = (
            pd.DataFrame({
                group_col: df[group_col],
                "_value": numeric[descriptor],
            })
            .groupby(group_col, observed=True)["_value"]
            .agg(
                count="count",
                mean="mean",
                std="std",
                min="min",
                Q1=lambda values: values.quantile(0.25),
                median="median",
                Q3=lambda values: values.quantile(0.75),
                max="max",
            )
            .reindex(db_order)
            .reset_index()
        )

        descriptor_stats.insert(0, "descriptor", descriptor)
        descriptive_frames.append(descriptor_stats)

    descriptive_stats = pd.concat(
        descriptive_frames,
        ignore_index=True,
    )
    descriptive_stats["count"] = descriptive_stats["count"].astype("Int64")

    # 2. Prepare database-specific arrays once
    database_masks = {
        database: df[group_col].eq(database)
        for database in db_order
    }

    grouped_data = {
        descriptor: {
            database: numeric.loc[mask, descriptor]
            .dropna()
            .to_numpy()
            for database, mask in database_masks.items()
        }
        for descriptor in descriptors
    }

    # Free the full numeric table before launching parallel workers.
    del numeric

    # 3. Pairwise statistics
    results = Parallel(n_jobs=n_jobs)(
        delayed(_compute_descriptor_pairs)(
            descriptor,
            grouped_data[descriptor],
            database_pairs,
        )
        for descriptor in descriptors
    )

    pairwise_stats = pd.DataFrame(
        row
        for descriptor_rows in results
        for row in descriptor_rows
    )

    pairwise_stats["FDR-adjusted p-value"] = np.nan
    valid_pvalues = pairwise_stats["p-value"].notna()

    if valid_pvalues.any():
        pairwise_stats.loc[
            valid_pvalues,
            "FDR-adjusted p-value",
        ] = multipletests(
            pairwise_stats.loc[valid_pvalues, "p-value"],
            method="fdr_bh",
        )[1]

    identifiers = [
        "descriptor",
        "database_1",
        "database_2",
    ]

    ks_stats = pairwise_stats[
        identifiers
        + [
            "KS statistic",
            "p-value",
            "FDR-adjusted p-value",
        ]
    ].copy()

    wasserstein_stats = pairwise_stats[
        identifiers + ["Wasserstein distance"]
    ].copy()

    cliffs_delta_stats = pairwise_stats[
        identifiers + ["Cliff's delta"]
    ].copy()

    # 4. Excel export
    if save:
        output_dir = (
            Path(output_dir)
            if output_dir is not None
            else OUTPUT_DIRS["statistics"]
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        if not file_name.lower().endswith(".xlsx"):
            file_name = f"{file_name}.xlsx"

        output_path = output_dir / file_name

        metadata = pd.DataFrame({
            "Parameter": [
                "Input records",
                "Grouping column",
                "Databases",
                "Number of descriptors",
                "Number of database pairs",
                "Descriptive statistics",
                "Standard deviation",
                "Quartiles",
                "Distribution test",
                "Distance metric",
                "Effect size",
                "Cliff's delta orientation",
                "Multiple-testing correction",
                "FDR correction family",
                "Parallel workers",
                "Numerical export",
                "KS p-value note",
            ],
            "Value": [
                len(df),
                group_col,
                "; ".join(db_order),
                len(descriptors),
                len(database_pairs),
                "count, mean, std, min, Q1, median, Q3, max",
                "Sample standard deviation (ddof=1)",
                "25th, 50th and 75th percentiles",
                "Two-sample Kolmogorov-Smirnov",
                "First Wasserstein distance",
                "Cliff's delta",
                "database_1 relative to database_2",
                "Benjamini-Hochberg FDR",
                "All descriptor/database KS comparisons",
                n_jobs,
                "No explicit rounding; Excel native numeric precision applies",
                (
                    "Standard KS p-values assume continuous distributions; "
                    "interpret inferential p-values cautiously for discrete "
                    "or strongly tied descriptors."
                ),
            ],
        })

        sheets = {
            "Descriptive statistics": descriptive_stats,
            "KS statistics": ks_stats,
            "Wasserstein distance": wasserstein_stats,
            "Cliff's delta": cliffs_delta_stats,
            "Analysis metadata": metadata,
        }

        with pd.ExcelWriter(
            output_path,
            engine="openpyxl",
        ) as writer:
            for sheet_name, table in sheets.items():
                table.to_excel(
                    writer,
                    sheet_name=sheet_name,
                    index=False,
                )

                worksheet = writer.sheets[sheet_name]
                worksheet.freeze_panes = "A2"
                worksheet.auto_filter.ref = worksheet.dimensions

                for column_cells in worksheet.columns:
                    width = max(
                        len(str(cell.value))
                        if cell.value is not None
                        else 0
                        for cell in column_cells
                    )
                    worksheet.column_dimensions[
                        column_cells[0].column_letter
                    ].width = min(max(width + 2, 12), 40)

        print(f"Saved general statistics to: {output_path}")

    return {
        "descriptive": descriptive_stats,
        "ks": ks_stats,
        "wasserstein": wasserstein_stats,
        "cliffs_delta": cliffs_delta_stats,
    }
