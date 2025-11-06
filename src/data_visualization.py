import random
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import seaborn as sns

# Build normalized crosstabs once, keep by name (easier to address later)
def build_discrete_tables(df, group_col, cols, normalize=True):
    tables = {}
    for col in cols:
        tab = pd.crosstab(df[col], df[group_col])
        if normalize:
            tab = tab.div(tab.sum(axis=0), axis=1)  # normalize per group (column)
        tables[col] = tab  # keep full precision; round only at display time
    return tables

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
    draw_order=None   # <-- NEW: enforce bottom→top order
):
    pal = PALETTE_DB if palette is None else palette

    # Default draw order: bottom→top (COCONUT, LANaPDB, FDA, Cuban-NPDB)
    if draw_order is None:
        draw_order = ["COCONUT", "LANaPDB", "FDA-approved drugs", "Cuban-NPDB"]

    # Keep only groups present AND with data in x, in requested draw order
    present = df[group_col].dropna().unique().tolist()
    order = [c for c in draw_order if c in present and df.loc[df[group_col]==c, x].notna().any()]
    # Append any other categories (rare) after the requested ones
    extras = [c for c in present if c not in order and df.loc[df[group_col]==c, x].notna().any()]
    order += extras

    # default linestyles
    if linestyles is None:
        linestyles = ["-", "-", "-", "-"]

    # smart x-limits from quantiles if numeric
    if xlim is None and np.issubdtype(df[x].dtype, np.number):
        qlo, qhi = df[x].quantile(clip_q[0]), df[x].quantile(clip_q[1])
        if np.isfinite(qlo) and np.isfinite(qhi):
            xlim = (qlo, qhi)

    plt.figure(figsize=figsize)
    ax = plt.gca()

    # ---- plot each group explicitly in the enforced order (controls layering) ----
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
            zorder=1+i   # later items sit on top
        )
    # -----------------------------------------------------------------------------

    if xlim: plt.xlim(*xlim)
    if ylim: plt.ylim(*ylim)

    # tidy axes
    ax.spines['right'].set_visible(False); ax.spines['top'].set_visible(False)
    ax.spines['left'].set_linewidth(1.8);  ax.spines['bottom'].set_linewidth(1.8)
    ax.tick_params(axis='both', which='major', pad=5, labelsize=14)
    plt.xlabel(x, fontsize=16)
    plt.ylabel("Probability density", fontsize=16)

    # Legend built from the actual plotted lines in the enforced order
    if show_legend:
        lines_by_label = {line.get_label(): line for line in ax.get_lines()}
        handles = [lines_by_label[c] for c in order if c in lines_by_label]
        plt.legend(
            handles, [h.get_label() for h in handles],
            loc="upper center",
            bbox_to_anchor=(0.445, -0.12),
            ncol=4,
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