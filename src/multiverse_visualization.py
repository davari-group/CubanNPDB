from typing import List, Dict
import pandas as pd
import plotly.express as px
import molplotly
import kaleido
import re
from pathlib import Path
from plotly import io as pio
from plotly.subplots import make_subplots
import plotly.graph_objects as go
from dash import Dash

def drop_highly_correlated(df: pd.DataFrame, threshold: float, columns_range: list[str] | None = None):
    
    """
    Drop columns from a DataFrame that are highly correlated above a given threshold.

    This function computes the Pearson pairwise correlation between the specified columns
    (or all numeric columns if none are specified). For each pair of columns with an 
    absolute correlation greater than the threshold, the second column in the pair is dropped.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    threshold : float
        Correlation threshold (0 < threshold <= 1). Columns with correlation above this 
        threshold are considered redundant.
    columns_range : list of str, optional
        List of column names to consider. If None, all numeric columns are used.

    Returns
    -------
    df_reduced : pd.DataFrame
        DataFrame with highly correlated columns removed.
    remaining_columns : list of str
        List of the retained column names.
    """
    # Subset correlation matrix to selected columns, or use all numeric columns
    if columns_range is not None:
        corr_matrix = df[columns_range].corr(method="pearson")
    else:
        corr_matrix = df.corr(method="pearson")

    # Set to keep track of columns to be removed
    columns_to_drop = set()

    # Iterate over the upper triangle of the correlation matrix
    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            # If correlation exceeds threshold, mark the second column for removal
            if abs(corr_matrix.iloc[i, j]) > threshold:
                colname = corr_matrix.columns[j]
                columns_to_drop.add(colname)

    # Drop the marked columns
    df_reduced = df.drop(columns=columns_to_drop)
    remaining_columns = [col for col in corr_matrix.columns if col not in columns_to_drop]

    # Log information on dropped columns
    print(f"Removed {len(columns_to_drop)} columns: {sorted(columns_to_drop)}")

    return df_reduced, remaining_columns

### Define the function for creating PCA subplots
def create_pca_subplots(df: pd.DataFrame,
                        name: str, 
                         *, 
                        category_col: str = "DATASET", 
                        x_col: str = "component1", 
                        y_col: str = "component2",
                        subplot_highlights: List[List[str]] = None,
                        palette: Dict[str, str] = None, 
                        height: int = 900, 
                        width: int = 1500, 
                        big_col_width: float = 0.55,
                        dot_size: int = 8,
                        dot_alpha: float = 0.9,
                        margin_ratio: float = 0.02,
                        legend_font_size: int = 24
                        ):
    
    if palette is None:
        raise ValueError("Please pass a color palette dict via 'palette'.")
    
    # Consistent matching
    df = df.copy()
    df[category_col] = df[category_col].astype(str)
    
    # Axis limits (global across all subplots for visual comparability)
    x_min, x_max = df[x_col].min(), df[x_col].max()
    y_min, y_max = df[y_col].min(), df[y_col].max()
    x_span = x_max - x_min
    y_span = y_max - y_min
    x_limits = [x_min - margin_ratio * x_span, x_max + margin_ratio * x_span]
    y_limits = [y_min - margin_ratio * y_span, y_max + margin_ratio * y_span]


    # Subplot grid: 2 rows × 3 cols; left pane spans both rows
    fig = make_subplots(
        rows=2,
        cols=3,
        specs=[
            [{"type": "xy", "rowspan": 2}, {"type": "xy"}, {"type": "xy"}],  # row 1
            [None,                          {"type": "xy"}, {"type": "xy"}],  # row 2
        ],
        horizontal_spacing=0.05,
        vertical_spacing=0.08,
        # No subplot titles
        subplot_titles=None,
        column_widths=[big_col_width, (1 - big_col_width) / 2, (1 - big_col_width) / 2],
    )

    # Map panel index -> (row, col)
    # 0 -> big left (row=1,col=1, spans 2 rows); 1..4 fill right grid row-wise
    panel_positions = {
        0: (1, 1),
        1: (1, 2),
        2: (1, 3),
        3: (2, 2),
        4: (2, 3),
    }
    
    # Show each legend entry only once across the whole figure
    shown_labels = set()
    
    for panel_idx, highlight_categories in enumerate(subplot_highlights):
        row, col = panel_positions[panel_idx]

        df_sub = df[df[category_col].isin(highlight_categories)]
        
        # Add a scatter trace per category (consistent color, legend once)
        for label in highlight_categories:
            df_label = df_sub[df_sub[category_col] == label]
            if df_label.empty:
                continue

            show_legend = label not in shown_labels
            if show_legend:
                shown_labels.add(label)

            fig.add_trace(
                go.Scatter(
                    x=df_label[x_col],
                    y=df_label[y_col],
                    mode="markers",
                    marker=dict(
                        size=dot_size,
                        color=palette.get(label, "#000000"),
                        opacity=dot_alpha,
                        line=dict(width=1, color="grey"),
                    ),
                    name=label,
                    showlegend=show_legend,   # legend entries only once
                    hovertemplate=f"{category_col}: {label}<br>{x_col}=%{{x:.3f}}<br>{y_col}=%{{y:.3f}}<extra></extra>",
                ),
                row=row,
                col=col,
            )

        # Axes styling for this panel
        fig.update_xaxes(
            title_text="Principal component 1 (18.63%)",
            title_font=dict(size=18, color="black"),
            tickfont=dict(size=16, color="black"),
            range=x_limits,
            row=row,
            col=col,
            showgrid=False,
            showline=True,
            linecolor="black",
            mirror=True,
            ticks="outside",
            title_standoff=2,
        )
        fig.update_yaxes(
            title_text="Principal component 2 (13.82%)",
            title_font=dict(size=18, color="black"),
            tickfont=dict(size=16, color="black"),
            range=y_limits,
            row=row,
            col=col,
            showgrid=False,
            showline=True,
            linecolor="black",
            mirror=True,
            ticks="outside",
            title_standoff=0,
        )

    # Global layout: no per-panel titles, legend at bottom center
    fig.update_layout(
        height=height,
        width=width,
        title_text=None,  # no overall title unless you want one
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(size=14),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.08,   # a bit below the plot
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0)",
            bordercolor="black",
            borderwidth=0,
            font=dict(size=legend_font_size),
        ),
        margin=dict(b=110, t=20, l=40, r=20),
    )

    # Save + show
    out_path = f"../figures/subplots_{name}.png"
    pio.write_image(fig, out_path, format = "png", width = width, height = height, scale = 1)
    print(f"Saved: {out_path}")

### Define the function for creating t-SNE subplots
def create_tsne_subplots(df: pd.DataFrame,
                        name: str,
                         *,
                        category_col: str = "DATASET",
                        x_col: str = "component1",
                        y_col: str = "component2",
                        palette: Dict[str, str] = None,
                        subplot_highlights: List[List[str]] = None,
                        height: int = 900,
                        width: int = 1500,
                        big_col_width: float = 0.55,
                        dot_size: int = 8,
                        dot_alpha: float = 0.9,
                        margin_ratio: float = 0.02,
                        legend_font_size: int = 24,
                        layer_order: List[str] = ("COCONUT", "LANaPDB", "Cuban-NPDB", "FDA"),
                        root_path
                        ):

    if palette is None:
        raise ValueError("Please pass a color palette dict via 'palette'.")

    # Consistent matching
    df = df.copy()
    df[category_col] = df[category_col].astype(str)

    # Axis limits (global across all subplots for visual comparability)
    x_min, x_max = df[x_col].min(), df[x_col].max()
    y_min, y_max = df[y_col].min(), df[y_col].max()
    x_span = x_max - x_min
    y_span = y_max - y_min
    x_limits = [x_min - margin_ratio * x_span, x_max + margin_ratio * x_span]
    y_limits = [y_min - margin_ratio * y_span, y_max + margin_ratio * y_span]


    # Subplot grid: 2 rows × 3 cols; left pane spans both rows
    fig = make_subplots(
        rows=2,
        cols=3,
        specs=[
            [{"type": "xy", "rowspan": 2}, {"type": "xy"}, {"type": "xy"}],  # row 1
            [None,                          {"type": "xy"}, {"type": "xy"}],  # row 2
        ],
        horizontal_spacing=0.05,
        vertical_spacing=0.08,
        # No subplot titles
        subplot_titles=None,
        column_widths=[big_col_width, (1 - big_col_width) / 2, (1 - big_col_width) / 2],
    )

    # Map panel index -> (row, col)
    # 0 -> big left (row=1,col=1, spans 2 rows); 1..4 fill right grid row-wise
    panel_positions = {
        0: (1, 1),
        1: (1, 2),
        2: (1, 3),
        3: (2, 2),
        4: (2, 3),
    }

    # Show each legend entry only once across the whole figure
    shown_labels = set()

    for panel_idx, highlight_categories in enumerate(subplot_highlights):
        row, col = panel_positions[panel_idx]
        
        requested = [c for c in highlight_categories if c in df[category_col].unique()]
        if not requested:
            continue
        
        cats_to_plot = [c for c in layer_order if c in requested]
        
        df_sub = df[df[category_col].isin(cats_to_plot)]

        # Add a scatter trace per category (consistent color, legend once)
        for label in cats_to_plot:
            df_label = df_sub[df_sub[category_col] == label]
            if df_label.empty:
                continue

            show_legend = label not in shown_labels
            if show_legend:
                shown_labels.add(label)

            fig.add_trace(
                go.Scatter(
                    x=df_label[x_col],
                    y=df_label[y_col],
                    mode="markers",
                    marker=dict(
                        size=dot_size,
                        color=palette.get(label, "#000000"),
                        opacity=dot_alpha,
                        line=dict(width=1, color="#5e5c5c"),
                    ),
                    name=label,
                    showlegend=show_legend,   # legend entries only once
                    hovertemplate=f"{category_col}: {label}<br>{x_col}=%{{x:.3f}}<br>{y_col}=%{{y:.3f}}<extra></extra>",
                ),
                row=row,
                col=col,
            )

        # Axes styling for this panel
        fig.update_xaxes(
            title_text="tSNE dimension 1",
            title_font=dict(size=18, color="black"),
            tickfont=dict(size=16, color="black"),
            range=x_limits,
            row=row,
            col=col,
            showgrid=False,
            showline=True,
            linecolor="black",
            mirror=True,
            ticks="outside",
            title_standoff=2,
        )
        fig.update_yaxes(
            title_text="tSNE dimension 2",
            title_font=dict(size=18, color="black"),
            tickfont=dict(size=16, color="black"),
            range=y_limits,
            row=row,
            col=col,
            showgrid=False,
            showline=True,
            linecolor="black",
            mirror=True,
            ticks="outside",
            title_standoff=0,
        )

    # Global layout: no per-panel titles, legend at bottom center
    fig.update_layout(
        height=height,
        width=width,
        title_text=None,  # no overall title unless you want one
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(size=14),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.08,   # a bit below the plot
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0)",
            bordercolor="black",
            borderwidth=0,
            font=dict(size=legend_font_size),
        ),
        margin=dict(b=110, t=20, l=40, r=20),
    )

    # Save + show
    root = Path(f"{root_path}/figures")
    root.mkdir(parents = True, exist_ok = True)
    safe_name = re.sub(r'\s+', '_', name.strip())
    out_path = root / f"{safe_name}.png"
    pio.write_image(fig, out_path, format = "png", width = width, height = height, scale = 3)
    print(f"Saved: {out_path}")

    return fig