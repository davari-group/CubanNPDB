from __future__ import annotations

import ast
import math
import re
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from rdkit import Chem
from rdkit.Chem import Draw
from openpyxl.styles import Alignment, Font, PatternFill


DB_ORDER = [
    "Cuban-NPDB",
    "FDA-approved drugs",
    "LANaPDB",
    "COCONUT",
]

DB_COLORS = {
    "Cuban-NPDB": "#ffbd3a",
    "FDA-approved drugs": "#023743",
    "LANaPDB": "#72874E",
    "COCONUT": "#476F84",
}

FIGURE_DB_LABELS = {
    "Cuban-NPDB": "Cuban-NPDB",
    "FDA-approved drugs": "FDA",
    "LANaPDB": "LANaPDB",
    "COCONUT": "COCONUT",
}

SUBSTRUCTURE_TYPES = [
    "BM scaffold",
    "Generic scaffold",
    "Ring system",
]

SUBSTRUCTURE_SHEETS = {
    "BM scaffold": "BM_scaffolds",
    "Generic scaffold": "Generic_scaffolds",
    "Ring system": "Ring_systems",
}


def _slug(text):
    """Convert text into a filesystem-safe identifier."""
    return (
        re.sub(
            r"[^A-Za-z0-9._-]+",
            "_",
            str(text).strip(),
        )
        .strip("_")
        .lower()
    )


def _canon_single_substructure(
    value,
    acyclic_label="Acyclic",
):
    """
    Normalize BM or generic scaffold values.

    Missing, blank, null-like, and acyclic representations are collapsed
    into the explicit `Acyclic` category.
    """
    if value is None or pd.isna(value):
        return acyclic_label

    value = str(value).strip()

    norm = re.sub(
        r"[^a-z]",
        "",
        value.lower(),
    )

    if (
        not value
        or norm in {
            "none",
            "nan",
            "null",
            "acyclic",
        }
    ):
        return acyclic_label

    return value


def _parse_ring_systems(
    value,
    acyclic_label="Acyclic",
):
    """
    Parse the Ring system SMILES column.

    Repeated identical ring systems within the same molecule are collapsed.
    Molecules without ring systems are assigned to the explicit Acyclic
    category.
    """
    if isinstance(
        value,
        (list, tuple, set),
    ):
        parsed = list(value)

    elif (
        value is None
        or (
            isinstance(value, float)
            and np.isnan(value)
        )
    ):
        parsed = []

    elif isinstance(value, str):
        text = value.strip()

        if (
            not text
            or text.lower()
            in {
                "none",
                "nan",
                "null",
                "[]",
            }
        ):
            parsed = []

        else:
            try:
                obj = ast.literal_eval(text)

                if isinstance(obj, str):
                    parsed = [obj]

                elif isinstance(
                    obj,
                    (list, tuple, set),
                ):
                    parsed = list(obj)

                else:
                    raise ValueError

            except (
                ValueError,
                SyntaxError,
            ):
                parsed = [text]

    else:
        raise TypeError(
            f"Unsupported ring-system value: {value!r}"
        )

    cleaned = []
    seen = set()

    for item in parsed:
        if item is None:
            continue

        item = str(item).strip()

        if not item:
            continue

        if item not in seen:
            cleaned.append(item)
            seen.add(item)

    if not cleaned:
        return [acyclic_label]

    return cleaned


def prepare_substructure_data(
    df,
    database_col="database",
    dedup_col="sugar_removed_curated_smiles",
    bm_col="scaffold",
    generic_col="generic_scaffold",
    ring_col="Ring system SMILES",
    acyclic_label="Acyclic",
    db_order=DB_ORDER,
):
    """
    Deduplicate molecules and construct a molecule-substructure incidence
    table.

    Molecules are deduplicated independently within each database using
    `sugar_removed_curated_smiles`.

    Ring systems are counted according to compound coverage: a molecule
    contributes at most once to a given ring system, even when that ring
    system occurs more than once in the molecule.
    """
    required = {
        database_col,
        dedup_col,
        bm_col,
        generic_col,
        ring_col,
    }

    missing = required - set(df.columns)

    if missing:
        raise KeyError(
            f"Missing required columns: {sorted(missing)}"
        )

    work = df.copy()

    work[database_col] = (
        work[database_col]
        .astype("string")
    )

    work = work.loc[
        work[database_col].isin(db_order)
    ].copy()

    raw_counts = (
        work.groupby(
            database_col,
            observed=True,
        )
        .size()
        .to_dict()
    )

    missing_smiles = (
        work[dedup_col].isna()
        | work[dedup_col]
        .astype("string")
        .str.strip()
        .eq("")
    )

    if missing_smiles.any():
        warnings.warn(
            f"Dropping {int(missing_smiles.sum()):,} "
            f"rows with missing {dedup_col!r}.",
            RuntimeWarning,
        )

        work = work.loc[
            ~missing_smiles
        ].copy()

    # Check whether exact duplicates contain conflicting
    # precomputed substructure information.
    duplicate_rows = work.duplicated(
        [
            database_col,
            dedup_col,
        ],
        keep=False,
    )

    if duplicate_rows.any():
        duplicate_data = work.loc[
            duplicate_rows,
            [
                database_col,
                dedup_col,
                bm_col,
                generic_col,
                ring_col,
            ],
        ].copy()

        conflicts = []

        for column in [
            bm_col,
            generic_col,
            ring_col,
        ]:
            n_conflicts = (
                duplicate_data
                .groupby(
                    [
                        database_col,
                        dedup_col,
                    ],
                    observed=True,
                )[column]
                .nunique(
                    dropna=False
                )
                .gt(1)
                .sum()
            )

            if n_conflicts:
                conflicts.append(
                    f"{column}: "
                    f"{int(n_conflicts)}"
                )

        if conflicts:
            warnings.warn(
                "Conflicting precomputed substructures were found "
                "among exact sugar-removed duplicates "
                f"({'; '.join(conflicts)}). "
                "The first row is retained.",
                RuntimeWarning,
            )

    work = (
        work.drop_duplicates(
            [
                database_col,
                dedup_col,
            ],
            keep="first",
        )
        .reset_index(drop=True)
    )

    work["molecule_key"] = (
        work[database_col].astype(str)
        + "::"
        + work[dedup_col].astype(str)
    )

    work["BM scaffold"] = (
        work[bm_col]
        .map(
            lambda value:
            _canon_single_substructure(
                value,
                acyclic_label,
            )
        )
    )

    work["Generic scaffold"] = (
        work[generic_col]
        .map(
            lambda value:
            _canon_single_substructure(
                value,
                acyclic_label,
            )
        )
    )

    work["Ring system"] = (
        work[ring_col]
        .map(
            lambda value:
            _parse_ring_systems(
                value,
                acyclic_label,
            )
        )
    )

    incidence_parts = []

    # BM and generic scaffolds:
    # one category per molecule.
    for substructure_type in [
        "BM scaffold",
        "Generic scaffold",
    ]:
        part = (
            work[
                [
                    database_col,
                    "molecule_key",
                    substructure_type,
                ]
            ]
            .rename(
                columns={
                    substructure_type:
                        "substructure"
                }
            )
        )

        part[
            "substructure_type"
        ] = substructure_type

        incidence_parts.append(
            part
        )

    # Ring systems:
    # one molecule may contribute multiple distinct systems.
    ring = (
        work[
            [
                database_col,
                "molecule_key",
                "Ring system",
            ]
        ]
        .explode(
            "Ring system"
        )
        .rename(
            columns={
                "Ring system":
                    "substructure"
            }
        )
    )

    ring[
        "substructure_type"
    ] = "Ring system"

    incidence_parts.append(
        ring
    )

    incidence = pd.concat(
        incidence_parts,
        ignore_index=True,
    )

    incidence["substructure"] = (
        incidence["substructure"]
        .astype("string")
        .str.strip()
    )

    # Compound coverage:
    # repeated identical motifs within one molecule count once.
    incidence = (
        incidence.drop_duplicates(
            [
                database_col,
                "molecule_key",
                "substructure_type",
                "substructure",
            ]
        )
        .reset_index(drop=True)
    )

    dedup_counts = (
        work.groupby(
            database_col,
            observed=True,
        )
        .size()
        .to_dict()
    )

    metadata_rows = []

    for database in db_order:
        raw_n = int(
            raw_counts.get(
                database,
                0,
            )
        )

        dedup_n = int(
            dedup_counts.get(
                database,
                0,
            )
        )

        metadata_rows.append({
            "database":
                database,

            "raw_records":
                raw_n,

            "deduplicated_molecules":
                dedup_n,

            "duplicates_removed":
                raw_n - dedup_n,

            "deduplication_column":
                dedup_col,

            "acyclic_included":
                True,

            "ring_counting_rule":
                (
                    "Compound coverage; repeated identical ring "
                    "systems within a molecule are counted once; "
                    "molecules without ring systems are assigned "
                    "Acyclic."
                ),
        })

    dataset_metadata = (
        pd.DataFrame(
            metadata_rows
        )
    )

    return (
        work,
        incidence,
        dataset_metadata,
    )


def build_frequency_tables(
    prepared,
    incidence,
    database_col="database",
    db_order=DB_ORDER,
):
    """
    Calculate absolute compound counts and relative compound coverage.

    Relative frequency is always normalized by the number of unique
    sugar-removed molecules in the corresponding database.

    For ring systems, percentages may sum to more than 100% because one
    molecule may contain multiple distinct ring systems.
    """
    totals = (
        prepared.groupby(
            database_col,
            observed=True,
        )["molecule_key"]
        .nunique()
        .to_dict()
    )

    frequencies = {}

    for substructure_type in (
        SUBSTRUCTURE_TYPES
    ):
        sub = incidence.loc[
            incidence[
                "substructure_type"
            ].eq(
                substructure_type
            )
        ].copy()

        frequency = (
            sub.groupby(
                [
                    database_col,
                    "substructure",
                ],
                observed=True,
            )["molecule_key"]
            .nunique()
            .rename(
                "compound_count"
            )
            .reset_index()
        )

        frequency[
            "total_molecules"
        ] = (
            frequency[
                database_col
            ]
            .map(totals)
            .astype(int)
        )

        frequency[
            "compound_pct"
        ] = (
            frequency[
                "compound_count"
            ]
            / frequency[
                "total_molecules"
            ]
            * 100
        )

        frequency = (
            frequency.sort_values(
                [
                    database_col,
                    "compound_count",
                    "substructure",
                ],
                ascending=[
                    True,
                    False,
                    True,
                ],
            )
            .reset_index(drop=True)
        )

        frequency["rank"] = (
            frequency.groupby(
                database_col,
                observed=True,
            )
            .cumcount()
            + 1
        )

        frequencies[
            substructure_type
        ] = frequency

    return frequencies


def _topn_metrics_one(
    frequency_db,
    n,
):
    """
    Calculate Pi, SE(i), Shannon entropy, log2(n), and SSE for the
    top-N substructures of one database.

    Pi is normalized within the selected top-N slice, reproducing the
    interpretation used in the previous scaffold analysis.
    """
    top = (
        frequency_db.sort_values(
            [
                "compound_count",
                "substructure",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .head(n)
        .copy()
    )

    M = float(
        top[
            "compound_count"
        ].sum()
    )

    n_effective = int(
        len(top)
    )

    if (
        M <= 0
        or n_effective == 0
    ):
        return (
            top,
            np.nan,
            np.nan,
            np.nan,
            0.0,
            n_effective,
        )

    top["Pi"] = (
        top[
            "compound_count"
        ]
        / M
    )

    # Negative individual Shannon contribution.
    top["SE"] = (
        top["Pi"]
        * np.log2(
            top["Pi"]
        )
    )

    H = float(
        -top[
            "SE"
        ].sum()
    )

    Hmax = (
        float(
            math.log2(
                n_effective
            )
        )
        if n_effective > 1
        else 0.0
    )

    SSE = (
        float(
            H / Hmax
        )
        if Hmax > 0
        else np.nan
    )

    return (
        top,
        H,
        Hmax,
        SSE,
        M,
        n_effective,
    )


def build_diversity_metrics(
    frequencies,
    incidence,
    ns=(15, 20, 25, 30),
    database_col="database",
    db_order=DB_ORDER,
    acyclic_label="Acyclic",
):
    """
    Calculate top-N Shannon metrics and singleton statistics.
    """
    metric_rows = []
    singleton_rows = []

    for (
        substructure_type,
        frequency,
    ) in frequencies.items():

        incidence_type = (
            incidence.loc[
                incidence[
                    "substructure_type"
                ].eq(
                    substructure_type
                )
            ]
        )

        for database in db_order:
            frequency_db = (
                frequency.loc[
                    frequency[
                        database_col
                    ].eq(
                        database
                    )
                ]
                .copy()
            )

            if frequency_db.empty:
                continue

            for n in ns:
                (
                    _,
                    H,
                    Hmax,
                    SSE,
                    M,
                    n_effective,
                ) = _topn_metrics_one(
                    frequency_db,
                    n,
                )

                metric_rows.append({
                    "substructure_type":
                        substructure_type,

                    "database":
                        database,

                    "N":
                        int(n),

                    "n_effective":
                        n_effective,

                    "M_topN_compound_coverage_sum":
                        M,

                    "Shannon_entropy_H":
                        H,

                    "log2_n":
                        Hmax,

                    "SSE":
                        SSE,
                })

            singleton_substructures = set(
                frequency_db.loc[
                    frequency_db[
                        "compound_count"
                    ].eq(1),
                    "substructure",
                ]
                .astype(str)
            )

            database_incidence = (
                incidence_type.loc[
                    incidence_type[
                        database_col
                    ].eq(
                        database
                    )
                ]
            )

            molecules_with_singletons = (
                database_incidence.loc[
                    database_incidence[
                        "substructure"
                    ]
                    .astype(str)
                    .isin(
                        singleton_substructures
                    ),
                    "molecule_key",
                ]
                .nunique()
            )

            unique_substructures = int(
                frequency_db[
                    "substructure"
                ].nunique()
            )

            total_molecules = int(
                frequency_db[
                    "total_molecules"
                ].iloc[0]
            )

            acyclic_row = (
                frequency_db.loc[
                    frequency_db[
                        "substructure"
                    ].eq(
                        acyclic_label
                    )
                ]
            )

            acyclic_count = (
                int(
                    acyclic_row[
                        "compound_count"
                    ].iloc[0]
                )
                if not acyclic_row.empty
                else 0
            )

            singleton_rows.append({
                "substructure_type":
                    substructure_type,

                "database":
                    database,

                "total_molecules":
                    total_molecules,

                "unique_substructures":
                    unique_substructures,

                "acyclic_included":
                    True,

                "acyclic_compound_count":
                    acyclic_count,

                "acyclic_compound_pct":
                    (
                        acyclic_count
                        / total_molecules
                        * 100
                        if total_molecules
                        else np.nan
                    ),

                "singleton_substructures":
                    len(
                        singleton_substructures
                    ),

                "singleton_substructure_pct":
                    (
                        len(
                            singleton_substructures
                        )
                        / unique_substructures
                        * 100
                        if unique_substructures
                        else np.nan
                    ),

                "molecules_with_singletons":
                    int(
                        molecules_with_singletons
                    ),

                "molecules_with_singletons_pct":
                    (
                        molecules_with_singletons
                        / total_molecules
                        * 100
                        if total_molecules
                        else np.nan
                    ),
            })

    return (
        pd.DataFrame(
            metric_rows
        ),
        pd.DataFrame(
            singleton_rows
        ),
    )


def build_cumulative_coverage(
    frequencies,
    incidence,
    database_col="database",
    db_order=DB_ORDER,
):
    """
    Construct cumulative substructure-coverage curves.

    X-axis
    ------
    Fraction of the unique substructure set, ordered from the most to
    least prevalent substructure.

    Y-axis
    ------
    Fraction of unique molecules covered by at least one of the
    substructures included up to that rank.

    For BM and generic scaffolds, each molecule belongs to exactly one
    category.

    For ring systems, the Y-axis is calculated as a union of molecules.
    Consequently, a molecule containing several top-ranked ring systems
    is counted only once at each cumulative step.
    """
    rows = []

    for (
        substructure_type,
        frequency,
    ) in frequencies.items():

        incidence_type = (
            incidence.loc[
                incidence[
                    "substructure_type"
                ].eq(
                    substructure_type
                )
            ]
        )

        for database in db_order:
            frequency_db = (
                frequency.loc[
                    frequency[
                        database_col
                    ].eq(
                        database
                    )
                ]
                .sort_values(
                    [
                        "compound_count",
                        "substructure",
                    ],
                    ascending=[
                        False,
                        True,
                    ],
                )
                .reset_index(
                    drop=True
                )
            )

            if frequency_db.empty:
                continue

            n_unique = len(
                frequency_db
            )

            total_molecules = int(
                frequency_db[
                    "total_molecules"
                ].iloc[0]
            )

            rank_map = dict(
                zip(
                    frequency_db[
                        "substructure"
                    ].astype(str),
                    np.arange(
                        1,
                        n_unique + 1,
                    ),
                )
            )

            database_incidence = (
                incidence_type.loc[
                    incidence_type[
                        database_col
                    ].eq(
                        database
                    ),
                    [
                        "molecule_key",
                        "substructure",
                    ],
                ]
                .copy()
            )

            database_incidence[
                "rank"
            ] = (
                database_incidence[
                    "substructure"
                ]
                .astype(str)
                .map(
                    rank_map
                )
            )

            # For each molecule, identify the earliest ranked
            # substructure that covers it.
            first_rank = (
                database_incidence
                .groupby(
                    "molecule_key",
                    observed=True,
                )["rank"]
                .min()
                .astype(int)
            )

            first_rank_counts = (
                first_rank
                .value_counts()
                .reindex(
                    range(
                        1,
                        n_unique + 1,
                    ),
                    fill_value=0,
                )
                .sort_index()
            )

            cumulative = (
                first_rank_counts
                .cumsum()
            )

            # Explicit origin.
            rows.append({
                "substructure_type":
                    substructure_type,

                "database":
                    database,

                "rank":
                    0,

                "n_unique_substructures":
                    n_unique,

                "substructure_fraction":
                    0.0,

                "cumulative_molecules":
                    0,

                "cumulative_coverage_fraction":
                    0.0,
            })

            for (
                rank,
                covered,
            ) in cumulative.items():

                rows.append({
                    "substructure_type":
                        substructure_type,

                    "database":
                        database,

                    "rank":
                        int(rank),

                    "n_unique_substructures":
                        n_unique,

                    "substructure_fraction":
                        rank / n_unique,

                    "cumulative_molecules":
                        int(covered),

                    "cumulative_coverage_fraction":
                        (
                            covered
                            / total_molecules
                        ),
                })

    return pd.DataFrame(
        rows
    )


def coverage_profile_metrics(
    curves,
    db_order=DB_ORDER,
    grid_size=10001,
):
    """
    Calculate AUC and pairwise Wasserstein-1 distances between
    rank-normalized cumulative coverage profiles.

    W1 is defined as:

        W1 = integral_0^1 |F(x) - G(x)| dx

    where x is the fraction of unique substructures included and F/G
    are the cumulative fractions of molecules covered.

    This metric therefore compares substructure-coverage concentration,
    not chemical identity.

    A larger coverage AUC indicates that fewer highly prevalent
    substructures cover a larger fraction of the database.
    """
    auc_rows = []
    wasserstein_rows = []

    grid = np.linspace(
        0.0,
        1.0,
        grid_size,
    )

    for substructure_type in (
        SUBSTRUCTURE_TYPES
    ):
        curves_by_database = {}

        for database in db_order:
            sub = (
                curves.loc[
                    curves[
                        "substructure_type"
                    ].eq(
                        substructure_type
                    )
                    & curves[
                        "database"
                    ].eq(
                        database
                    )
                ]
                .sort_values(
                    "substructure_fraction"
                )
            )

            if sub.empty:
                continue

            x = (
                sub[
                    "substructure_fraction"
                ]
                .to_numpy(
                    dtype=float
                )
            )

            y = (
                sub[
                    "cumulative_coverage_fraction"
                ]
                .to_numpy(
                    dtype=float
                )
            )

            curves_by_database[
                database
            ] = (
                x,
                y,
            )

            if hasattr(
                np,
                "trapezoid",
            ):
                auc = float(
                    np.trapezoid(
                        y,
                        x,
                    )
                )

            else:
                auc = float(
                    np.trapz(
                        y,
                        x,
                    )
                )

            auc_rows.append({
                "substructure_type":
                    substructure_type,

                "database":
                    database,

                "coverage_AUC":
                    auc,
            })

        for (
            database_1,
            database_2,
        ) in combinations(
            db_order,
            2,
        ):
            if (
                database_1
                not in curves_by_database
                or database_2
                not in curves_by_database
            ):
                continue

            (
                x1,
                y1,
            ) = curves_by_database[
                database_1
            ]

            (
                x2,
                y2,
            ) = curves_by_database[
                database_2
            ]

            F1 = np.interp(
                grid,
                x1,
                y1,
            )

            F2 = np.interp(
                grid,
                x2,
                y2,
            )

            difference = (
                np.abs(
                    F1 - F2
                )
            )

            if hasattr(
                np,
                "trapezoid",
            ):
                wasserstein = float(
                    np.trapezoid(
                        difference,
                        grid,
                    )
                )

            else:
                wasserstein = float(
                    np.trapz(
                        difference,
                        grid,
                    )
                )

            wasserstein_rows.append({
                "substructure_type":
                    substructure_type,

                "database_1":
                    database_1,

                "database_2":
                    database_2,

                "coverage_Wasserstein_1":
                    wasserstein,
            })

    return (
        pd.DataFrame(
            auc_rows
        ),
        pd.DataFrame(
            wasserstein_rows
        ),
    )


def build_consolidated_frequency_table(
    frequency,
    ns=(15, 20, 25, 30),
    database_col="database",
    db_order=DB_ORDER,
):
    """
    Create one wide table containing all database frequencies plus Pi,
    SE(i), and Shannon entropy for each requested top-N slice.
    """
    all_substructures = (
        pd.DataFrame({
            "substructure":
                sorted(
                    frequency[
                        "substructure"
                    ]
                    .astype(str)
                    .unique()
                )
        })
    )

    output = (
        all_substructures
        .copy()
    )

    for database in db_order:
        database_frequency = (
            frequency.loc[
                frequency[
                    database_col
                ].eq(
                    database
                )
            ]
            .copy()
        )

        basic = (
            database_frequency[
                [
                    "substructure",
                    "rank",
                    "compound_count",
                    "compound_pct",
                ]
            ]
            .copy()
        )

        basic = basic.rename(
            columns={
                "rank":
                    f"rank__{database}",

                "compound_count":
                    f"compound_count__{database}",

                "compound_pct":
                    f"compound_pct__{database}",
            }
        )

        output = output.merge(
            basic,
            on="substructure",
            how="left",
        )

        output[
            f"compound_count__{database}"
        ] = (
            output[
                f"compound_count__{database}"
            ]
            .fillna(0)
            .astype(int)
        )

        output[
            f"compound_pct__{database}"
        ] = (
            output[
                f"compound_pct__{database}"
            ]
            .fillna(0.0)
        )

        for n in ns:
            (
                top,
                H,
                _,
                _,
                _,
                _,
            ) = _topn_metrics_one(
                database_frequency,
                n,
            )

            if "Pi" in top.columns:
                pi_map = (
                    top.set_index(
                        "substructure"
                    )["Pi"]
                    .to_dict()
                )

                se_map = (
                    top.set_index(
                        "substructure"
                    )["SE"]
                    .to_dict()
                )

            else:
                pi_map = {}
                se_map = {}

            pi_column = (
                f"Pi_N{n}__"
                f"{database}"
            )

            se_column = (
                f"SE_N{n}__"
                f"{database}"
            )

            H_column = (
                f"H_N{n}__"
                f"{database}"
            )

            output[
                pi_column
            ] = (
                output[
                    "substructure"
                ]
                .map(
                    pi_map
                )
            )

            output[
                se_column
            ] = (
                output[
                    "substructure"
                ]
                .map(
                    se_map
                )
            )

            output[
                H_column
            ] = np.where(
                output[
                    pi_column
                ].notna(),
                H,
                np.nan,
            )

    def build_legend(row):
        return "\n".join([
            (
                f"{database} = "
                f"{int(row[f'compound_count__{database}']):,} "
                f"({float(row[f'compound_pct__{database}']):.2f}%)"
            )
            for database
            in db_order
        ])

    output.insert(
        1,
        "legend",
        output.apply(
            build_legend,
            axis=1,
        ),
    )

    primary_count = (
        f"compound_count__"
        f"{db_order[0]}"
    )

    pct_columns = [
        f"compound_pct__{database}"
        for database
        in db_order
    ]

    output[
        "_max_pct"
    ] = (
        output[
            pct_columns
        ]
        .max(
            axis=1
        )
    )

    output = (
        output.sort_values(
            [
                primary_count,
                "_max_pct",
                "substructure",
            ],
            ascending=[
                False,
                False,
                True,
            ],
        )
        .drop(
            columns=
                "_max_pct"
        )
        .reset_index(
            drop=True
        )
    )

    return output


def run_substructure_analysis(
    df,
    ns=(15, 20, 25, 30),
    database_col="database",
    dedup_col="sugar_removed_curated_smiles",
    bm_col="scaffold",
    generic_col="generic_scaffold",
    ring_col="Ring system SMILES",
    acyclic_label="Acyclic",
    db_order=DB_ORDER,
):
    """Run the complete substructure frequency and diversity analysis."""

    (
        prepared,
        incidence,
        dataset_metadata
        ) = prepare_substructure_data(
            df=df,
            database_col=database_col,
            dedup_col=dedup_col,
            bm_col=bm_col,
            generic_col=generic_col,
            ring_col=ring_col,
            acyclic_label=acyclic_label,
            db_order=db_order
            )

    frequencies = (
        build_frequency_tables(
            prepared,
            incidence,
            database_col,
            db_order,
        )
    )

    (
        diversity_metrics,
        singleton_metrics,
    ) = build_diversity_metrics(
        frequencies,
        incidence,
        ns,
        database_col,
        db_order,
        acyclic_label,
    )

    cumulative_coverage = (
        build_cumulative_coverage(
            frequencies,
            incidence,
            database_col,
            db_order,
        )
    )

    (
        coverage_auc,
        wasserstein,
    ) = coverage_profile_metrics(
        cumulative_coverage,
        db_order,
    )

    consolidated = {
        substructure_type:
            build_consolidated_frequency_table(
                frequency,
                ns,
                database_col,
                db_order,
            )

        for (
            substructure_type,
            frequency,
        )
        in frequencies.items()
    }

    return {
        "prepared":
            prepared,

        "incidence":
            incidence,

        "dataset_metadata":
            dataset_metadata,

        "frequencies":
            frequencies,

        "consolidated":
            consolidated,

        "diversity_metrics":
            diversity_metrics,

        "singleton_metrics":
            singleton_metrics,

        "cumulative_coverage":
            cumulative_coverage,

        "coverage_auc":
            coverage_auc,

        "wasserstein":
            wasserstein,
    }


def _frequency_lookup(
    frequency,
):
    """Create a database/substructure frequency lookup."""
    lookup = {}

    for row in (
        frequency.itertuples(
            index=False
        )
    ):
        lookup[
            (
                str(
                    row.database
                ),
                str(
                    row.substructure
                ),
            )
        ] = (
            int(
                row.compound_count
            ),
            float(
                row.compound_pct
            ),
        )

    return lookup


def _figure_legend(
    substructure,
    lookup,
    db_order=DB_ORDER,
):
    """Build the four-database legend shown under a structure."""
    lines = []

    for database in db_order:
        (
            count,
            percentage,
        ) = lookup.get(
            (
                database,
                str(
                    substructure
                ),
            ),
            (
                0,
                0.0,
            ),
        )

        lines.append(
            f"{FIGURE_DB_LABELS.get(database, database)} "
            f"= {count:,} ({percentage:.2f}%)"
        )

    return "\n".join(
        lines
    )


def _draw_substructure_axis(
    ax,
    substructure,
    legend,
    label,
    acyclic_label="Acyclic",
    legend_fontsize=8,
):
    """Render one substructure and its frequency legend."""
    ax.axis(
        "off"
    )

    if (
        str(
            substructure
        )
        == acyclic_label
    ):
        ax.text(
            0.5,
            0.55,
            "ACYCLIC",
            ha="center",
            va="center",
            fontsize=16,
            weight="bold",
        )

    else:
        mol = Chem.MolFromSmiles(
            str(
                substructure
            )
        )

        if mol is None:
            ax.text(
                0.5,
                0.55,
                str(
                    substructure
                ),
                ha="center",
                va="center",
                fontsize=8,
                wrap=True,
            )

        else:
            image = Draw.MolToImage(
                mol,
                size=(
                    700,
                    420,
                ),
                kekulize=False,
            )

            ax.imshow(
                image
            )

    ax.set_title(
        label,
        fontsize=10,
        weight="bold",
        pad=2,
    )

    ax.text(
        0.5,
        -0.04,
        legend,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=legend_fontsize,
        linespacing=1.2,
    )


def plot_cuban_top_substructures(
    analysis,
    top_bm=10,
    top_generic=5,
    top_ring=5,
    database="Cuban-NPDB",
    figsize=(20, 20),
    out_path=None,
    dpi=600,
    show=True,
):
    """
    Main structure figure containing:

    - 10 most frequent BM scaffolds,
    - 5 most frequent generic scaffolds,
    - 5 most frequent ring systems,

    ranked according to Cuban-NPDB compound coverage.
    """
    selections = [
        (
            "BM scaffold",
            top_bm,
            "BM",
        ),
        (
            "Generic scaffold",
            top_generic,
            "G",
        ),
        (
            "Ring system",
            top_ring,
            "R",
        ),
    ]

    rows = (
        int(
            math.ceil(
                top_bm / 5
            )
        )
        + int(
            math.ceil(
                top_generic / 5
            )
        )
        + int(
            math.ceil(
                top_ring / 5
            )
        )
    )

    fig, axes = (
        plt.subplots(
            rows,
            5,
            figsize=figsize,
        )
    )

    axes = np.atleast_2d(
        axes
    )

    for ax in (
        axes.flat
    ):
        ax.axis(
            "off"
        )

    row_cursor = 0

    for (
        substructure_type,
        n,
        prefix,
    ) in selections:

        frequency = (
            analysis[
                "frequencies"
            ][
                substructure_type
            ]
        )

        database_frequency = (
            frequency.loc[
                frequency[
                    "database"
                ].eq(
                    database
                )
            ]
            .sort_values(
                [
                    "compound_count",
                    "substructure",
                ],
                ascending=[
                    False,
                    True,
                ],
            )
            .head(
                n
            )
        )

        lookup = (
            _frequency_lookup(
                frequency
            )
        )

        n_rows = int(
            math.ceil(
                n / 5
            )
        )

        for (
            index,
            substructure,
        ) in enumerate(
            database_frequency[
                "substructure"
            ]
        ):
            row = (
                row_cursor
                + index // 5
            )

            column = (
                index % 5
            )

            _draw_substructure_axis(
                axes[
                    row,
                    column,
                ],
                substructure,
                _figure_legend(
                    substructure,
                    lookup,
                ),
                f"{prefix}{index + 1}",
            )

        row_cursor += (
            n_rows
        )

    fig.subplots_adjust(
        hspace=0.62,
        wspace=0.10,
        left=0.02,
        right=0.98,
        top=0.98,
        bottom=0.03,
    )

    if out_path is not None:
        out_path = Path(
            out_path
        )

        out_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig.savefig(
            out_path,
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0.05,
        )

        print(
            f"Saved: {out_path}"
        )

    if show:
        plt.show()

    else:
        plt.close(
            fig
        )

    return fig


def plot_top_substructures_by_database(
    analysis,
    substructure_type,
    database,
    top_n=20,
    figsize=(20, 18),
    out_path=None,
    dpi=600,
    show=True,
):
    """
    Supplementary figure containing the top-N substructures for one
    database and one substructure type.
    """
    if (
        substructure_type
        not in SUBSTRUCTURE_TYPES
    ):
        raise ValueError(
            f"Unknown substructure type: "
            f"{substructure_type}"
        )

    frequency = (
        analysis[
            "frequencies"
        ][
            substructure_type
        ]
    )

    database_frequency = (
        frequency.loc[
            frequency[
                "database"
            ].eq(
                database
            )
        ]
        .sort_values(
            [
                "compound_count",
                "substructure",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .head(
            top_n
        )
    )

    lookup = (
        _frequency_lookup(
            frequency
        )
    )

    rows = int(
        math.ceil(
            top_n / 5
        )
    )

    fig, axes = (
        plt.subplots(
            rows,
            5,
            figsize=figsize,
        )
    )

    axes = np.atleast_2d(
        axes
    )

    for ax in (
        axes.flat
    ):
        ax.axis(
            "off"
        )

    for (
        index,
        substructure,
    ) in enumerate(
        database_frequency[
            "substructure"
        ]
    ):
        _draw_substructure_axis(
            axes[
                index // 5,
                index % 5,
            ],
            substructure,
            _figure_legend(
                substructure,
                lookup,
            ),
            f"{index + 1}",
        )

    fig.subplots_adjust(
        hspace=0.62,
        wspace=0.10,
        left=0.02,
        right=0.98,
        top=0.98,
        bottom=0.03,
    )

    if out_path is not None:
        out_path = Path(
            out_path
        )

        out_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig.savefig(
            out_path,
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0.05,
        )

        print(
            f"Saved: {out_path}"
        )

    if show:
        plt.show()

    else:
        plt.close(
            fig
        )

    return fig


def plot_cumulative_coverage(
    analysis,
    figsize=(18, 5.5),
    linewidth=2.2,
    out_path=None,
    dpi=600,
    show=True,
):
    """
    Plot the cumulative database coverage curves for BM scaffolds,
    generic scaffolds, and ring systems.
    """
    curves = (
        analysis[
            "cumulative_coverage"
        ]
    )

    fig, axes = (
        plt.subplots(
            1,
            3,
            figsize=figsize,
            sharex=True,
            sharey=True,
        )
    )

    for (
        ax,
        substructure_type,
    ) in zip(
        axes,
        SUBSTRUCTURE_TYPES,
    ):
        for database in (
            DB_ORDER
        ):
            sub = (
                curves.loc[
                    curves[
                        "substructure_type"
                    ].eq(
                        substructure_type
                    )
                    & curves[
                        "database"
                    ].eq(
                        database
                    )
                ]
                .sort_values(
                    "substructure_fraction"
                )
            )

            if sub.empty:
                continue

            ax.plot(
                sub[
                    "substructure_fraction"
                ],
                sub[
                    "cumulative_coverage_fraction"
                ],
                label=database,
                color=DB_COLORS[
                    database
                ],
                linewidth=linewidth,
            )

        ax.set_title(
            substructure_type
        )

        ax.set_xlim(
            0,
            1,
        )

        ax.set_ylim(
            0,
            1.01,
        )

        ax.xaxis.set_major_formatter(
            PercentFormatter(
                1.0
            )
        )

        ax.yaxis.set_major_formatter(
            PercentFormatter(
                1.0
            )
        )

        ax.spines[
            "top"
        ].set_visible(
            False
        )

        ax.spines[
            "right"
        ].set_visible(
            False
        )

        ax.set_xlabel(
            "Fraction of unique substructures"
        )

    axes[0].set_ylabel(
        "Cumulative fraction of database covered"
    )

    (
        handles,
        labels,
    ) = (
        axes[0]
        .get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(
            0.5,
            1.03,
        ),
    )

    fig.tight_layout()

    if out_path is not None:
        out_path = Path(
            out_path
        )

        out_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig.savefig(
            out_path,
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0.05,
        )

        print(
            f"Saved: {out_path}"
        )

    if show:
        plt.show()

    else:
        plt.close(
            fig
        )

    return fig


def write_analysis_log(
    analysis,
    out_path,
    ns=(15, 20, 25, 30),
    db_order=DB_ORDER,
):
    """
    Write a complete human-readable report of database sizes, entropy
    metrics, singleton statistics, acyclic coverage, cumulative-coverage
    AUC, and pairwise Wasserstein distances.
    """
    out_path = Path(
        out_path
    )

    out_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset_metadata = (
        analysis[
            "dataset_metadata"
        ]
        .set_index(
            "database"
        )
    )

    metrics = (
        analysis[
            "diversity_metrics"
        ]
    )

    singletons = (
        analysis[
            "singleton_metrics"
        ]
    )

    coverage_auc = (
        analysis[
            "coverage_auc"
        ]
    )

    wasserstein = (
        analysis[
            "wasserstein"
        ]
    )

    lines = []

    lines.append(
        "Substructure Diversity and Coverage Report"
    )

    lines.append(
        "Order: "
        + ", ".join(
            db_order
        )
    )

    lines.append(
        "Deduplication: exact sugar_removed_curated_smiles "
        "within each database"
    )

    lines.append(
        "Counting: compound coverage; each molecule contributes "
        "at most once to a given substructure"
    )

    lines.append(
        "Acyclic: included as an explicit substructure; ringless "
        "molecules are assigned Acyclic"
    )

    lines.append(
        ""
    )

    for substructure_type in (
        SUBSTRUCTURE_TYPES
    ):
        lines.append(
            f"Entropy Report for "
            f"'{substructure_type}'"
        )

        lines.append(
            "Metrics per database and N (top-N slice):"
        )

        for database in (
            db_order
        ):
            if (
                database
                not in
                dataset_metadata.index
            ):
                continue

            singleton_row = (
                singletons.loc[
                    singletons[
                        "substructure_type"
                    ].eq(
                        substructure_type
                    )
                    & singletons[
                        "database"
                    ].eq(
                        database
                    )
                ]
            )

            if singleton_row.empty:
                continue

            singleton_row = (
                singleton_row.iloc[0]
            )

            metadata_row = (
                dataset_metadata.loc[
                    database
                ]
            )

            auc_row = (
                coverage_auc.loc[
                    coverage_auc[
                        "substructure_type"
                    ].eq(
                        substructure_type
                    )
                    & coverage_auc[
                        "database"
                    ].eq(
                        database
                    ),
                    "coverage_AUC",
                ]
            )

            auc_value = (
                float(
                    auc_row.iloc[0]
                )
                if not auc_row.empty
                else np.nan
            )

            lines.append(
                f"[{database}] "
                f"raw_records="
                f"{int(metadata_row['raw_records'])}  "
                f"total_molecules="
                f"{int(singleton_row['total_molecules'])}  "
                f"duplicates_removed="
                f"{int(metadata_row['duplicates_removed'])}  "
                f"unique_substructures="
                f"{int(singleton_row['unique_substructures'])}  "
                f"acyclic_included=True  "
                f"acyclic="
                f"{int(singleton_row['acyclic_compound_count'])} "
                f"({singleton_row['acyclic_compound_pct']:.2f}%)  "
                f"coverage_AUC="
                f"{auc_value:.6f}"
            )

            for n in ns:
                metric_row = (
                    metrics.loc[
                        metrics[
                            "substructure_type"
                        ].eq(
                            substructure_type
                        )
                        & metrics[
                            "database"
                        ].eq(
                            database
                        )
                        & metrics[
                            "N"
                        ].eq(
                            n
                        )
                    ]
                )

                if metric_row.empty:
                    continue

                metric_row = (
                    metric_row.iloc[0]
                )

                lines.append(
                    f"[{database}] "
                    f"N={n}  "
                    f"unique_substructures="
                    f"{int(metric_row['n_effective'])}  "
                    f"H="
                    f"{metric_row['Shannon_entropy_H']:.6f}  "
                    f"log2(n)="
                    f"{metric_row['log2_n']:.6f}  "
                    f"SSE="
                    f"{metric_row['SSE']:.6f}  "
                    f"M="
                    f"{metric_row['M_topN_compound_coverage_sum']:.0f}"
                )

            lines.append(
                f"[{database}] "
                f"singleton_substructures="
                f"{int(singleton_row['singleton_substructures'])}  "
                f"/ unique_substructures="
                f"{int(singleton_row['unique_substructures'])}  "
                f"({singleton_row['singleton_substructure_pct']:.2f}% "
                f"of substructures),  "
                f"molecules_with_singletons="
                f"{int(singleton_row['molecules_with_singletons'])}  "
                f"/ total_molecules="
                f"{int(singleton_row['total_molecules'])}  "
                f"({singleton_row['molecules_with_singletons_pct']:.2f}% "
                f"of molecules)"
            )

        lines.append(
            "Pairwise Wasserstein-1 distances between "
            "cumulative coverage profiles:"
        )

        wasserstein_type = (
            wasserstein.loc[
                wasserstein[
                    "substructure_type"
                ].eq(
                    substructure_type
                )
            ]
        )

        for row in (
            wasserstein_type
            .itertuples(
                index=False
            )
        ):
            lines.append(
                f"[{row.database_1} "
                f"vs {row.database_2}] "
                f"W1="
                f"{row.coverage_Wasserstein_1:.6f}"
            )

        lines.append(
            ""
        )

    out_path.write_text(
        "\n".join(
            lines
        ),
        encoding="utf-8",
    )

    print(
        f"Saved: {out_path}"
    )

    return out_path

def export_analysis_excel(
    analysis,
    out_path,
):
    """
    Export consolidated substructure frequencies and diversity metrics
    to an Excel workbook.

    Sheets
    ------
    BM_scaffolds
        Consolidated absolute and relative frequencies, ranks, Pi, SE,
        and Shannon entropy for BM scaffolds.

    Generic_scaffolds
        Equivalent information for generic scaffolds.

    Ring_systems
        Equivalent information for ring systems.

    Diversity_metrics
        Shannon entropy, maximum entropy, SSE, and top-N coverage
        statistics for N = 15, 20, 25, and 30.

    Singleton_metrics
        Number and percentage of singleton substructures, molecules
        containing singleton substructures, and acyclic coverage.

    Coverage_AUC
        Area under the rank-normalized cumulative coverage curves.

    Coverage_W1
        Pairwise Wasserstein-1 distances between cumulative coverage
        profiles.

    Metadata
        Dataset sizes, deduplication information, and counting rules.
    """

    out_path = Path(out_path)
    out_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    sheets = {
        "BM_scaffolds":
            analysis["consolidated"]["BM scaffold"],

        "Generic_scaffolds":
            analysis["consolidated"]["Generic scaffold"],

        "Ring_systems":
            analysis["consolidated"]["Ring system"],

        "Diversity_metrics":
            analysis["diversity_metrics"],

        "Singleton_metrics":
            analysis["singleton_metrics"],

        "Coverage_AUC":
            analysis["coverage_auc"],

        "Coverage_W1":
            analysis["wasserstein"],

        "Metadata":
            analysis["dataset_metadata"],
    }

    with pd.ExcelWriter(
        out_path,
        engine="openpyxl",
    ) as writer:

        for sheet_name, dataframe in sheets.items():

            dataframe.to_excel(
                writer,
                sheet_name=sheet_name,
                index=False,
            )

            worksheet = writer.sheets[
                sheet_name
            ]

            # Freeze header row.
            worksheet.freeze_panes = "A2"

            # Enable Excel filtering.
            worksheet.auto_filter.ref = (
                worksheet.dimensions
            )

            # Header formatting.
            for cell in worksheet[1]:
                cell.font = Font(
                    bold=True,
                    color="FFFFFF",
                )

                cell.fill = PatternFill(
                    fill_type="solid",
                    fgColor="023743",
                )

                cell.alignment = Alignment(
                    horizontal="center",
                    vertical="center",
                    wrap_text=True,
                )

            # Adjust column widths.
            for column_cells in (
                worksheet.columns
            ):
                column_letter = (
                    column_cells[0]
                    .column_letter
                )

                column_name = (
                    column_cells[0]
                    .value
                )

                max_length = 0

                for cell in column_cells:
                    if cell.value is None:
                        continue

                    cell_length = max(
                        len(line)
                        for line in str(
                            cell.value
                        ).split("\n")
                    )

                    max_length = max(
                        max_length,
                        cell_length,
                    )

                if column_name in {
                    "substructure",
                    "legend",
                    "ring_counting_rule",
                }:
                    width = min(
                        max(
                            max_length + 2,
                            18,
                        ),
                        45,
                    )

                else:
                    width = min(
                        max(
                            max_length + 2,
                            10,
                        ),
                        25,
                    )

                worksheet.column_dimensions[
                    column_letter
                ].width = width

            # Wrap long-text columns.
            header_map = {
                cell.value: cell.column
                for cell
                in worksheet[1]
            }

            for column_name in {
                "substructure",
                "legend",
                "ring_counting_rule",
            }:
                if column_name not in header_map:
                    continue

                column_index = header_map[
                    column_name
                ]

                for row in range(
                    2,
                    worksheet.max_row + 1,
                ):
                    worksheet.cell(
                        row=row,
                        column=column_index,
                    ).alignment = Alignment(
                        vertical="top",
                        wrap_text=True,
                    )

            # Percentage formatting.
            for column_name, column_index in (
                header_map.items()
            ):
                if (
                    isinstance(
                        column_name,
                        str,
                    )
                    and (
                        "compound_pct"
                        in column_name
                        or column_name.endswith(
                            "_pct"
                        )
                    )
                ):
                    for row in range(
                        2,
                        worksheet.max_row + 1,
                    ):
                        worksheet.cell(
                            row=row,
                            column=column_index,
                        ).number_format = "0.00"

            # Six decimals for diversity metrics.
            for column_name in {
                "Shannon_entropy_H",
                "log2_n",
                "SSE",
                "coverage_AUC",
                "coverage_Wasserstein_1",
            }:
                if column_name not in header_map:
                    continue

                column_index = (
                    header_map[
                        column_name
                    ]
                )

                for row in range(
                    2,
                    worksheet.max_row + 1,
                ):
                    worksheet.cell(
                        row=row,
                        column=column_index,
                    ).number_format = "0.000000"

    print(
        f"Saved: {out_path}"
    )

    return out_path