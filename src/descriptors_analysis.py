import re
import string
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import seaborn as sns
from math import ceil
from PIL import Image


pd.set_option('display.max_columns', None)

OUTPUT_DIR = Path("../results/figures/descriptors_analysis")
OUTPUT_DIR.mkdir(parents = True, exist_ok = True)

PALETTE_DB = {
    "Cuban-NPDB": "#FED789FF",
    "FDA-approved drugs": "#023743FF",
    "LANaPDB": "#72874EFF",
    "COCONUT": "#476F84FF"
}

LINESTYLES = ["-", "-", "-", "-"]

CONTINUOUS_ORDER = ["COCONUT", "LANaPDB", "FDA-approved drugs", "Cuban-NPDB"]

DISCRETE_ORDER = ["Cuban-NPDB", "FDA-approved drugs", "LANaPDB", "COCONUT"]

# Build normalized crosstabs once, keep by name (easier to address later)
def build_discrete_tables(df, group_col, cols, normalize=True):
    tables = {}
    for col in cols:
        tab = pd.crosstab(df[col], df[group_col])
        if normalize:
            tab = tab.div(tab.sum(axis=0), axis=1)  # normalize per group (column)
        tables[col] = tab  # keep full precision; round only at display time
    return tables

# --- Continuous (KDE) ---
def plot_continuous_distribution(
    df, x, group_col="database",
    common_norm=False,
    clip_q=(0.001, 0.999),
    xlim=None, ylim=None,
    figsize=(9, 8),
    palette=None,
    lw=8,
    show_legend=True,
    legend_fontsize=14,
    save=False,
    file_name=None,
    linestyles=None,
    draw_order=None   # controls bottom→top layering AND legend order
):
    pal = PALETTE_DB if palette is None else palette

    # default draw order: prefer user arg, then CONTINUOUS_ORDER, else palette order
    if draw_order is None:
        draw_order = globals().get("CONTINUOUS_ORDER", list(pal.keys()))

    # keep only groups present with data in x, in requested draw order
    present = df[group_col].dropna().unique().tolist()
    order = [c for c in draw_order if c in present and df.loc[df[group_col]==c, x].notna().any()]
    # append any remaining categories (rare)
    order += [c for c in present if c not in order and df.loc[df[group_col]==c, x].notna().any()]

    if linestyles is None:
        linestyles = LINESTYLES

    # smart x-limits
    if xlim is None and np.issubdtype(df[x].dtype, np.number):
        qlo, qhi = df[x].quantile(clip_q[0]), df[x].quantile(clip_q[1])
        if np.isfinite(qlo) and np.isfinite(qhi):
            xlim = (qlo, qhi)

    plt.figure(figsize=figsize)
    ax = plt.gca()

    # plot each group explicitly in enforced order (later = on top)
    for i, cat in enumerate(order):
        sub = df.loc[df[group_col] == cat, [x]].dropna()
        if sub.empty:
            continue
        sns.kdeplot(
            data=sub, x=x,
            common_norm=common_norm,
            linewidth=lw,
            color=pal.get(cat, "#333333"),
            linestyle=linestyles[i % len(linestyles)],
            label=cat,
            ax=ax,
            zorder=1+i
        )

    if xlim: plt.xlim(*xlim)
    if ylim: plt.ylim(*ylim)

    # axes aesthetics
    ax.spines['right'].set_visible(False); ax.spines['top'].set_visible(False)
    ax.spines['left'].set_linewidth(1.8);  ax.spines['bottom'].set_linewidth(1.8)
    ax.tick_params(axis='both', which='major', pad=5, labelsize=25)
    plt.xlabel(x, fontsize=32)
    plt.ylabel("Probability density", fontsize=32)

    # legend built from plotted lines in enforced order
    if show_legend:
        lines_by_label = {line.get_label(): line for line in ax.get_lines()}
        handles = [lines_by_label[c] for c in order if c in lines_by_label]
        plt.legend(
            handles, [h.get_label() for h in handles],
            loc="upper center",
            bbox_to_anchor=(0.445, -0.12),
            ncol=min(4, len(handles)),
            frameon=True,
            fontsize=legend_fontsize,
            borderaxespad=0.0,
            handlelength=1.5,
            columnspacing=1.0,
            labelspacing=0.4
        )
    else:
        leg = ax.get_legend()
        if leg: leg.remove()

    plt.tight_layout()

    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fname = file_name if file_name else re.sub(r"\s+", "_", str(x)).lower()
        fname = re.sub(r"[^A-Za-z0-9._-]", "", fname)
        out_path = OUTPUT_DIR / f"{fname}.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
        print(f"Saved: {out_path}")

    plt.show()
    return ax

### --- Discrete (bar plot) ---
def plot_discrete_table(
    tabs_dict, descriptor,
    xlabel=None, ylabel="Fraction",
    xlim=None, ylim=None,
    figsize=(9, 8),
    palette=None,
    rotate_xticks=0,
    show_legend=True,
    legend_fontsize=14,
    save=False,
    file_name=None,
    include_pct=None,
    include_agg="mean",
    draw_order=None   # controls column/legend order (and draw order)
):
    if descriptor not in tabs_dict:
        raise KeyError(f"Descriptor '{descriptor}' not found in tabs_dict.")

    tab = tabs_dict[descriptor].copy()
    pal = PALETTE_DB if palette is None else palette

    # default discrete order: prefer user arg, then DISCRETE_ORDER, else palette keys
    if draw_order is None:
        draw_order = globals().get("DISCRETE_ORDER", list(pal.keys()))

    # order columns by requested draw_order, then append any extras
    cols_present = tab.columns.tolist()
    cols_in_order = [c for c in draw_order if c in cols_present]
    cols_in_order += [c for c in cols_present if c not in cols_in_order]
    tab = tab.reindex(columns=cols_in_order)

    colors = [pal.get(c, "#333333") for c in tab.columns]

    ax = tab.plot(
        kind="bar", figsize=figsize, width=0.9,
        edgecolor="black", linewidth=0.9, color=colors, legend=False
    )

    # x autolimit (same logic you already had)
    if xlim is not None:
        plt.xlim(*xlim)
    else:
        if include_agg == "sum":
            row_mass = tab.fillna(0).sum(axis=1).to_numpy(dtype=float)
        elif include_agg == "max":
            row_mass = tab.fillna(0).max(axis=1).to_numpy(dtype=float)
        else:
            row_mass = tab.fillna(0).mean(axis=1).to_numpy(dtype=float)

        if include_pct is not None:
            pct = float(include_pct)
            if pct > 1: pct /= 100.0
            pct = min(max(pct, 0.0), 1.0)

            total = row_mass.sum()
            if total > 0 and pct > 0:
                target = pct * total
                i = 0
                best_i, best_j = 0, len(row_mass) - 1
                best_len, current = len(row_mass) + 1, 0.0
                for j in range(len(row_mass)):
                    current += row_mass[j]
                    while i <= j and current - row_mass[i] >= target:
                        current -= row_mass[i]; i += 1
                    if current >= target and (j - i + 1) < best_len:
                        best_len, best_i, best_j = (j - i + 1), i, j
                plt.xlim(best_i - 0.5, best_j + 0.5)
            else:
                nz = np.flatnonzero(row_mass > 0)
                if nz.size > 0: plt.xlim(nz[0] - 0.5, nz[-1] + 0.5)
        else:
            nz = np.flatnonzero(tab.gt(0).any(axis=1).to_numpy())
            if nz.size > 0: plt.xlim(nz[0] - 0.5, nz[-1] + 0.5)

    if ylim: plt.ylim(*ylim)

    # aesthetics
    ax.spines['right'].set_visible(False); ax.spines['top'].set_visible(False)
    ax.spines['left'].set_linewidth(1.8);  ax.spines['bottom'].set_linewidth(1.8)
    ax.tick_params(axis='both', which='major', pad=5, labelsize=25)
    plt.xlabel(xlabel if xlabel is not None else descriptor, fontsize=32, labelpad=10)
    plt.ylabel(ylabel, fontsize=32, labelpad=10)
    plt.xticks(rotation=rotate_xticks)

    # legend (order matches columns/draw_order)
    if show_legend and len(tab.columns) > 0:
        handles = [Patch(facecolor=pal.get(c, "#333333"), edgecolor="black", linewidth=1.0) for c in tab.columns]
        plt.legend(
            handles, list(tab.columns),
            loc="upper center",
            bbox_to_anchor=(0.445, -0.18),
            ncol=min(4, len(tab.columns)),
            frameon=True,
            fontsize=legend_fontsize,
            borderaxespad=0.0,
            handlelength=1.5,
            columnspacing=1.0,
            labelspacing=0.4
        )

    plt.tight_layout()

    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fname = file_name if file_name else re.sub(r"[^A-Za-z0-9._-]", "", re.sub(r"\s+", "_", str(descriptor))).lower()
        out_path = OUTPUT_DIR / f"{fname}.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
        print(f"Saved: {out_path}")

    plt.show()
    return ax

def make_image_grid(
    image_paths,
    out_path,                    # used only if save=True
    ncols=3,
    labels="auto",                 # "auto", None, or list like ["a)", "b)", ...]
    panel_label_pos=(-0.04, 0.92), # axes fraction
    panel_label_kwargs=None,       # e.g. dict(fontsize=32, weight="bold")
    figsize=None,                  # (W, H) in inches; if None -> auto from aspect
    dpi=300,
    hspace=0.03,
    wspace=0.03,
    facecolor="w",
    interpolation="antialiased",   # "none" if you prefer no resampling
    save=True,                     # <-- NEW
    show=True                      # <-- NEW
):
    """
    Join multiple images into a single grid figure.
    - Input and (if save=True) output paths are resolved under OUTPUT_DIR unless absolute.
    """
    # Resolve inputs under OUTPUT_DIR (unless absolute)
    image_paths = [Path(p) if Path(p).is_absolute() else (OUTPUT_DIR / p) for p in image_paths]

    # Validate existence; keep position with None for missing
    exists_mask = [p.exists() for p in image_paths]
    if not any(exists_mask):
        raise FileNotFoundError(
            "None of the provided image paths exist under OUTPUT_DIR. "
            f"Tried: {[str(p) for p in image_paths]}"
        )

    # Grid shape
    n = len(image_paths)
    nrows = ceil(n / ncols)

    # Auto figsize from first existing image
    if figsize is None:
        first_idx = exists_mask.index(True)
        with Image.open(image_paths[first_idx]) as im:
            w, h = im.size
        aspect = (h / w) if w else 1.0
        cell_w = 6.0
        cell_h = cell_w * aspect
        figsize = (cell_w * ncols, cell_h * nrows)

    # Panel labels
    if labels == "auto":
        letters = [f"{c})" for c in string.ascii_lowercase[:n]]
    elif labels is None:
        letters = [None] * n
    else:
        if len(labels) != n:
            raise ValueError("Length of labels must match number of images.")
        letters = list(labels)

    if panel_label_kwargs is None:
        panel_label_kwargs = dict(fontsize=36, weight="bold", color="black")

    # Figure
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, dpi=dpi, facecolor=facecolor)
    axes = [axes] if isinstance(axes, mpl.axes.Axes) else list(axes.flat)

    # Fill panels
    for i, ax in enumerate(axes):
        if i >= n:
            ax.axis("off")
            continue
        p = image_paths[i]
        if p.exists():
            img = plt.imread(p)
            ax.imshow(img, interpolation=interpolation)
        else:
            ax.text(0.5, 0.5, f"Not found:\n{p.name}", ha="center", va="center", fontsize=12)
            ax.set_facecolor("#f0f0f0")
        ax.axis("off")
        if letters[i]:
            ax.annotate(letters[i], xy=panel_label_pos, xycoords="axes fraction", **panel_label_kwargs)

    plt.subplots_adjust(hspace=hspace, wspace=wspace)

    # Save (optional)
    if save:
        out_path = Path(out_path)
        out_path = out_path if out_path.is_absolute() else (OUTPUT_DIR / out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.02, dpi=dpi, facecolor=facecolor)
        print(f"Saved grid to: {out_path}")

    # Show (optional)
    if show:
        plt.show()
    else:
        plt.close(fig)

def compute_descriptor_stats(df, descriptors=DESCRIPTORS, group_col="database", db_order=DB_ORDER, decimals=3):
    """
    Returns a tidy DataFrame with:
    - descriptor | database | count | mean | std | min | Q1 | median | Q3 | max
    - descriptors: list of columns to summarize
    - database rows ordered by db_order
    - descriptors sorted alphabetically
    """
    # keep only descriptors that exist in df
    cols = [c for c in descriptors if c in df.columns]
    if not cols:
        raise ValueError("None of the requested descriptor columns are present in the DataFrame.")

    out_frames = []
    for col in cols:
        # coerce to numeric (ignore non-numeric), then group and aggregate
        s = pd.to_numeric(df[col], errors="coerce")
        g = (
            pd.DataFrame({group_col: df[group_col], "_val": s})
            .groupby(group_col)["_val"]
            .agg(
                count=lambda x: x.notna().sum(),
                mean="mean",
                std="std",
                min="min",
                Q1=lambda x: x.quantile(0.25),
                median="median",
                Q3=lambda x: x.quantile(0.75),
                max="max",
            )
            .reset_index()
        )
        g.insert(0, "descriptor", col)
        out_frames.append(g)

    stats = pd.concat(out_frames, ignore_index=True)

    # order databases and sort descriptors alphabetically
    stats[group_col] = pd.Categorical(stats[group_col], categories=db_order, ordered=True)
    stats = stats.sort_values(by=["descriptor", group_col]).reset_index(drop=True)

    # round numeric columns
    num_cols = ["count", "mean", "std", "min", "Q1", "median", "Q3", "max"]
    for c in num_cols:
        if c in stats.columns:
            stats[c] = pd.to_numeric(stats[c], errors="coerce").round(decimals)

    return stats