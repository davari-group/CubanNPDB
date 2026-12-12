"""
NPClassifier classification and analysis utilities for Cuban-NPDB.

Includes robust web-service requests, checkpointing, result parsing, frequency
analysis, ontology-aware Sankey construction, plotting, and metadata export.

Author: Juan F. Avellaneda-Tamayo
PhD Student, UNAM, IPB-Halle.
"""

# Library imports
from __future__ import annotations

import ast
import hashlib
import json
import re
import warnings

from datetime import datetime, timezone
from json import JSONDecodeError
from pathlib import Path
from time import sleep
from typing import Any
from urllib.parse import quote_plus
from joblib import Parallel, delayed

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests

DEFAULT_SERVER_URL = "https://npclassifier.gnps2.org/classify"
DEFAULT_USER_AGENT = (
    "Cuban_NPDB-NPClassifier/1.0 "
    "(research workflow; contact: jufe.avellaneda@gmail.com)"
    )
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

# NPClassifier analysis configuration

NPCLASSIFIER_LEVELS = ["pathway", "superclass", "class"]

NPCLASSIFIER_ONTOLOGY_URL = "https://raw.githubusercontent.com/mwang87/NP-Classifier/master/Classifier/dict/index_v1.json"

NPCLASSIFIER_ANALYSIS_ROOT = Path("../results/natural_product_classification")

NPCLASSIFIER_OUTPUT_DIRS = {
    "figures": NPCLASSIFIER_ANALYSIS_ROOT / "figures",
    "sankey": NPCLASSIFIER_ANALYSIS_ROOT / "sankey",
    "statistics": NPCLASSIFIER_ANALYSIS_ROOT / "statistics",
}

# Cuban-NPDB accent used in ranked plots.
CUBAN_NPDB_COLOR = "#ffbd3a"

# Consistent pathway colors for donut and Sankey diagrams.
NPCLASSIFIER_PATHWAY_COLORS = {
    "Terpenoids": "#D94141",
    "Shikimates and Phenylpropanoids": "#5B84B1",
    "Alkaloids": "#FCAB14",
    "Fatty acids": "#67A78A",
    "Polyketides": "#B981A8",
    "Amino acids and Peptides": "#74A9CF",
    "Carbohydrates": "#C7C958",
    "Unclassified": "#B8B8B8",
}

# Parse list fields
def _parse_list_field(data: dict[str, Any], field: str) -> Any:
    """Parse an NPClassifier list field from JSON or Python-list text."""
    value = data.get(field, "NA")
    if isinstance(value, list):
        return value
    
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return parsed
        except JSONDecodeError:
            pass
        try:
            parsed = ast.literal_eval(stripped)
            if isinstance(parsed, list):
                return parsed
        except (ValueError, SyntaxError):
            pass
    return value

def _normalise_glycoside(value: Any) -> Any:
    """Normalize common boolean encodings returned by NPClassifier."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        value = value.strip().lower()
        if value == "true":
            return True
        if value == "false":
            return False
    return value

def npclassification(
    row,
    smiles_column = "sugar_removed_curated_smiles",
    timeout: int = 20,
    server_url: str = DEFAULT_SERVER_URL,
    max_retries: int = 3,
    retry_delay: float = 1.0,
    backoff_factor: float = 2.0,
    user_agent: str = DEFAULT_USER_AGENT,
    ) -> dict[str, Any]:
    """Classify one molecule with bounded retries and return predictions plus request metadata."""
    result = row.to_dict()
    result.update({
        "pathway": None,
        "superclass": None,
        "class": None,
        "is_glycoside": None,
        "npclassifier_status": None,
        "npclassifier_http_status": pd.NA,
        "npclassifier_error": None,
        "npclassifier_attempts": 0,
    })
    
    smiles = row[smiles_column]
    if pd.isna(smiles) or str(smiles).strip() == "":
        result.update({
            "npclassifier_status": "invalid_smiles",
            "npclassifier_error": "Empty or missing SMILES",
            "npclassifier_attempts": 0,
        })
        return result
    
    url = f"{server_url}?smiles={quote_plus(str(smiles))}"
    headers = {"User-Agent": user_agent, "Accept": "application/json"}
    
    for attempt in range(1, max_retries + 2):
        result["npclassifier_attempts"] = attempt
        try:
            response = requests.get(url, headers=headers, timeout=timeout)
            result["npclassifier_http_status"] = response.status_code
            
            if response.status_code == 200:
                if not response.text.strip():
                    if attempt <= max_retries:
                        sleep(retry_delay * backoff_factor ** (attempt - 1))
                        continue
                    result.update({
                        "npclassifier_status": "empty_response",
                        "npclassifier_error": "HTTP 200 body is empty",
                    })
                    return result
                try:
                    data = response.json()
                except (JSONDecodeError, ValueError) as exc:
                    if attempt <= max_retries:
                        sleep(retry_delay * backoff_factor ** (attempt - 1))
                        continue
                    result.update({
                        "npclassifier_status": "invalid_json",
                        "npclassifier_error": str(exc),
                    })
                    return result
                
                result.update({
                    "pathway": _parse_list_field(data, "pathway_results"),
                    "superclass": _parse_list_field(data, "superclass_results"),
                    "class": _parse_list_field(data, "class_results"),
                    "is_glycoside": _normalise_glycoside(data.get("isglycoside", "NA")),
                    "npclassifier_status": "success",
                    "npclassifier_error": pd.NA,
                })
                return result
            
            if response.status_code in RETRYABLE_STATUS_CODES:
                if attempt <= max_retries:
                    retry_after = response.headers.get("Retry-After")
                    try:
                        delay = float(retry_after)
                    except (TypeError, ValueError):
                        delay = retry_delay * backoff_factor ** (attempt - 1)
                    sleep(delay)
                    continue
                result.update({
                    "npclassifier_status": "retryable_http_error",
                    "npclassifier_error": (f"HTTP {response.status_code} after {attempt} attempts"),
                })
                return result
            
            result.update({
                "npclassifier_status": "http_error",
                "npclassifier_error": (f"HTTP {response.status_code}: {response.text[:500]}"),
            })
            return result
        
        except requests.Timeout as exc:
            if attempt <= max_retries:
                sleep(retry_delay * backoff_factor ** (attempt -1))
                continue
            result.update({
                "npclassifier_status": "timeout",
                "npclassifier_error": str(exc),
            })
            return result
        except requests.RequestException as exc:
            if attempt <= max_retries:
                sleep(retry_delay * backoff_factor ** (attempt -1))
                continue
            result.update({
                "npclassifier_status": "request_error",
                "npclassifier_error": str(exc),
            })
            return result
        except Exception as exc:
            result.update({
                "npclassifier_status": "error",
                "npclassifier_error": str(exc),
            })
            return result
        
    result.update({
        "npclassifier_status": "error",
        "npclassifier_error": "Unexpected classification state",
    })
    return result

def _load_checkpoint(checkpoint_path: str | Path) -> pd.DataFrame | None:
    """Load and validate an existing classification checkpoint."""
    
    path = Path(checkpoint_path)
    
    if not path.exists():
        return None

    try:
        checkpoint = pd.read_csv(path)
    except Exception as exc:
        raise RuntimeError(f'Could not load checkpoint: {path}') from exc

    if "npclassifier_status" not in checkpoint.columns:
        raise ValueError(
            "Checkpoint does not contain the required "
            "'npclassifier_status' column. "
            "The checkpoint may be corrupted or incompatible "
            "with the current classification workflow."
        )

    checkpoint["npclassifier_status"] = (
        checkpoint["npclassifier_status"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    return checkpoint

def npclassifier_dataframe(
    df: pd.DataFrame,
    smiles_column: str = "sugar_removed_curated_smiles",
    n_jobs: int = 4,
    batch_size: int = 50,
    sleep_time: float = 2.0,
    timeout: int = 30,
    server_url: str = DEFAULT_SERVER_URL,
    max_retries: int = 3,
    retry_delay: float = 2.0,
    backoff_factor: float = 2.0,
    checkpoint_path: str | Path | None = None,
    resume: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Classify unique standardized molecules in bounded batches with checkpoint/resume."""
    if smiles_column not in df.columns:
        raise ValueError(f"SMILES column '{smiles_column}' was not found.")

    work_df = df.copy().reset_index(drop=True)
    duplicate_count = work_df[smiles_column].duplicated().sum()
    if duplicate_count:
        raise ValueError(
            f"Input contains {duplicate_count} duplicated values in "
            f"'{smiles_column}'. Remove duplicate standardized molecules first."
        )

    checkpoint = _load_checkpoint(checkpoint_path) if (
        checkpoint_path is not None and resume
    ) else None

    if checkpoint is not None and len(checkpoint):
        if smiles_column not in checkpoint.columns:
            raise ValueError(f"Checkpoint lacks the required SMILES column '{smiles_column}'.")

        # Keep only successful records belonging to the current input dataset.
        successful_checkpoint = checkpoint[
            (checkpoint["npclassifier_status"] == "success")
            & checkpoint[smiles_column].isin(work_df[smiles_column])
        ].copy()
        completed = set(successful_checkpoint[smiles_column].dropna())
        pending_df = work_df[~work_df[smiles_column].isin(completed)].copy()
        if verbose:
            print(
                f"Loaded checkpoint: {len(checkpoint):,} records; "
                f"{len(completed):,} successful classifications."
            )
            print(f"Remaining records: {len(pending_df):,}.")
    else:
        successful_checkpoint = pd.DataFrame()
        pending_df = work_df.copy()

    records = pending_df.to_dict("records")
    new_results: list[dict[str, Any]] = []

    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        batch_results = Parallel(n_jobs=n_jobs, backend="threading")(
            delayed(npclassification)(
                pd.Series(record),
                smiles_column=smiles_column,
                timeout=timeout,
                server_url=server_url,
                max_retries=max_retries,
                retry_delay=retry_delay,
                backoff_factor=backoff_factor,
            )
            for record in batch
        )
        new_results.extend(batch_results)

        if verbose:
            successful_batch = sum((x['npclassifier_status'] == 'success' for x in batch_results))
            processed = min(start + batch_size, len(records))
            print(
                f"Processed {processed:,}/{len(records):,} pending; "
                f"{successful_batch}/{len(batch_results)} successful in batch."
            )

        if checkpoint_path is not None:
            current = pd.DataFrame(new_results)
            checkpoint_out = pd.concat([successful_checkpoint, current], ignore_index=True)
            checkpoint_out.to_csv(checkpoint_path, index=False)

        if start + batch_size < len(records):
            sleep(sleep_time)

    current = pd.DataFrame(new_results)
    final_df = pd.concat([successful_checkpoint, current], ignore_index=True)

    order_map = {smiles: i for i, smiles in enumerate(work_df[smiles_column])}
    final_df["_classification_order"] = final_df[smiles_column].map(order_map)
    final_df = (
        final_df.sort_values("_classification_order")
        .drop(columns="_classification_order")
        .reset_index(drop=True)
    )
    return final_df

def npclassifier_qc(
    classified_df: pd.DataFrame,
    smiles_column: str = "sugar_removed_curated_smiles",
) -> pd.Series:
    """Summarize request status and SMILES coverage for a classification dataframe."""
    if "npclassifier_status" not in classified_df.columns:
        raise ValueError("DataFrame lacks npclassifier_status.")
    counts = classified_df["npclassifier_status"].value_counts()
    summary = {
        "total_records": len(classified_df),
        "unique_smiles": classified_df[smiles_column].nunique(),
        "successful": int(counts.get("success", 0)),
        "failed": int(len(classified_df) - counts.get("success", 0)),
    }
    for status, count in counts.items():
        summary[f"status_{status}"] = int(count)
    return pd.Series(summary)

# NPClassifier result parsing

def parse_npclassifier_list(value):
    """Parse a CSV classification field into a clean, de-duplicated Python list."""

    if isinstance(value, list):
        parsed = value

    elif isinstance(value, (tuple, set)):
        parsed = list(value)

    elif value is None:
        return []

    elif isinstance(value, float) and pd.isna(value):
        return []

    elif isinstance(value, str):

        value = value.strip()

        if value.lower() in {
            "",
            "nan",
            "none",
            "null",
        }:
            return []

        try:
            parsed = ast.literal_eval(value)

        except (ValueError, SyntaxError) as exc:
            raise ValueError(
                "Could not parse NPClassifier classification value: "
                f"{value!r}"
            ) from exc

        if isinstance(parsed, str):
            parsed = [parsed]

        elif not isinstance(
            parsed,
            (list, tuple, set),
        ):
            raise ValueError(f'Parsed NPClassifier value is not list-like: {value!r}')

        parsed = list(parsed)

    else:
        raise TypeError(f'Unsupported NPClassifier classification value: {value!r}')

    # Clean and de-duplicate while preserving order.
    cleaned = []
    seen = set()

    for label in parsed:

        if label is None:
            continue

        label = str(label).strip()

        if not label:
            continue

        if label not in seen:
            cleaned.append(label)
            seen.add(label)

    return cleaned


def parse_npclassifier_columns(
    df,
    columns=NPCLASSIFIER_LEVELS,
    inplace=False,
):
    """Convert selected NPClassifier classification columns to Python lists."""

    data = df if inplace else df.copy()

    missing = [column for column in columns if column not in data.columns]

    if missing:
        raise KeyError(f'NPClassifier columns not found: {missing}')

    for column in columns:
        data[column] = data[column].map(parse_npclassifier_list)

    return data


def load_npclassifier_results(
    file_path,
    classification_columns=NPCLASSIFIER_LEVELS,
):
    """Load NPClassifier CSV results and parse classification fields as Python lists."""

    converters = {column: parse_npclassifier_list for column in classification_columns}

    df = pd.read_csv(file_path, converters=converters)

    missing = [column for column in classification_columns if column not in df.columns]

    if missing:
        raise KeyError(f'Classification columns not found: {missing}')

    # Explicit validation.
    for column in classification_columns:

        invalid = ~df[column].map(lambda value: isinstance(value, list))

        if invalid.any():
            raise TypeError(f"Column '{column}' contains {invalid.sum()} non-list values.")

    return df

# Frequency and coverage analysis

def build_npclassifier_frequency_table(
    df,
    level,
    include_unclassified=True,
    unclassified_label="Unclassified",
):
    """Build label-level counts, compound coverage, fractional counts, and summary statistics."""

    if level not in df.columns:
        raise KeyError(f"Column '{level}' not found.")

    if not df[level].map(
        lambda value: isinstance(value, list)
    ).all():
        raise TypeError(
            f"Column '{level}' must contain Python lists. "
            "Parse the NPClassifier columns first."
        )

    n_records = len(df)

    if n_records == 0:
        raise ValueError('The input dataframe contains no records.')

    lengths = df[level].map(len)

    classified_mask = lengths > 0
    multi_mask = lengths > 1

    total_assignments = int(lengths.sum())

    records = []

    for record_key, labels in enumerate(df[level]):

        if labels:

            fractional_weight = 1.0 / len(labels)

            for label in labels:

                records.append({
                    "record_key": record_key,
                    "label": label,
                    "fractional_weight":
                        fractional_weight,
                    "is_unclassified": False,
                })

        elif include_unclassified:

            records.append({
                "record_key": record_key,
                "label": unclassified_label,
                "fractional_weight": 1.0,
                "is_unclassified": True,
            })

    exploded = pd.DataFrame(records)

    if exploded.empty:
        raise ValueError(f"No classification observations found for '{level}'.")

    frequency = (
        exploded
        .groupby(
            [
                "label",
                "is_unclassified",
            ],
            as_index=False,
        )
        .agg(
            compound_count=(
                "record_key",
                "nunique",
            ),
            fractional_count=(
                "fractional_weight",
                "sum",
            ),
        )
    )

    frequency['compound_pct'] = frequency['compound_count'] / n_records * 100

    frequency["assignment_count"] = np.where(
        frequency["is_unclassified"],
        0,
        frequency["compound_count"],
    )

    if total_assignments > 0:

        frequency["assignment_pct"] = np.where(
            frequency["is_unclassified"],
            np.nan,
            (
                frequency["assignment_count"]
                / total_assignments
                * 100
            ),
        )

    else:
        frequency["assignment_pct"] = np.nan

    frequency['fractional_pct'] = frequency['fractional_count'] / n_records * 100

    # Rank only actual labels.
    classified_frequency = (frequency.loc[~frequency["is_unclassified"]]
                            .sort_values(["compound_count", "label"], ascending=[False, True])
                            .reset_index(drop=True))

    classified_frequency.insert(
        0,
        "rank",
        np.arange(
            1,
            len(classified_frequency) + 1,
        ),
    )

    unclassified_frequency = frequency.loc[frequency['is_unclassified']].copy()

    if not unclassified_frequency.empty:
        unclassified_frequency.insert(
            0,
            "rank",
            pd.NA,
        )

    frequency = pd.concat([classified_frequency, unclassified_frequency], ignore_index=True)

    frequency.insert(
        0,
        "level",
        level,
    )

    frequency['rank'] = frequency['rank'].astype('Int64')

    n_classified = int(classified_mask.sum())

    n_unclassified = n_records - n_classified

    n_multi = int(multi_mask.sum())

    n_single = int((lengths == 1).sum())

    summary = {
        "level": level,
        "total_records": n_records,
        "classified_records": n_classified,
        "classified_pct":
            n_classified / n_records * 100,
        "unclassified_records":
            n_unclassified,
        "unclassified_pct":
            n_unclassified / n_records * 100,
        "single_label_records":
            n_single,
        "multi_label_records":
            n_multi,
        "multi_label_pct":
            n_multi / n_records * 100,
        "unique_labels_observed":
            int(
                classified_frequency[
                    "label"
                ].nunique()
            ),
        "total_label_assignments":
            total_assignments,
        "mean_labels_per_record":
            total_assignments / n_records,
        "mean_labels_per_classified_record":
            (
                total_assignments
                / n_classified
                if n_classified
                else np.nan
            ),
    }

    return frequency, summary

def build_npclassifier_frequency_tables(
    df,
    levels=NPCLASSIFIER_LEVELS,
    include_unclassified=True,
):
    """Build frequency tables and summaries for all requested classification levels."""

    frequency_tables = {}
    summaries = []

    for level in levels:

        frequency, summary = (
            build_npclassifier_frequency_table(
                df,
                level=level,
                include_unclassified=
                    include_unclassified,
            )
        )

        frequency_tables[level] = frequency
        summaries.append(summary)

    summary_table = pd.DataFrame(summaries)

    return frequency_tables, summary_table

# NPClassifier ontology

def _sha256_file(file_path):
    """Return the SHA-256 checksum of a file."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            sha256.update(block)

    return sha256.hexdigest()


def load_npclassifier_ontology(
    ontology_path,
    ontology_url=NPCLASSIFIER_ONTOLOGY_URL,
    download_if_missing=True,
    timeout=60,
):
    """Load the NPClassifier ontology and return provenance metadata."""

    ontology_path = Path(ontology_path)

    downloaded = False
    retrieved_at = None

    if not ontology_path.exists():

        if not download_if_missing:

            raise FileNotFoundError(f'Ontology file not found: {ontology_path}')

        ontology_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        response = requests.get(ontology_url, timeout=timeout)

        response.raise_for_status()

        ontology_path.write_bytes(
            response.content
        )

        downloaded = True

        retrieved_at = datetime.now(timezone.utc).isoformat()

    with open(
        ontology_path,
        "r",
        encoding="utf-8",
    ) as handle:

        ontology = json.load(handle)

    required_keys = {'Pathway', 'Superclass', 'Class', 'Super_hierarchy', 'Class_hierarchy'}

    missing = required_keys - set(ontology)

    if missing:
        raise KeyError(f'NPClassifier ontology is missing required keys: {sorted(missing)}')

    provenance = {
        "ontology_file":
            str(ontology_path),
        "ontology_source":
            ontology_url,
        "ontology_sha256":
            _sha256_file(
                ontology_path
            ),
        "downloaded_this_run":
            downloaded,
        "retrieved_at_utc":
            retrieved_at,
    }

    return ontology, provenance

def _normalize_index_list(value):
    """Normalize an ontology index field to a list."""

    if value is None:
        return []

    if isinstance(
        value,
        (list, tuple, set),
    ):
        return list(value)

    return [value]


def build_npclassifier_ontology_tables(
    ontology,
):
    """Convert NPClassifier ontology indices into relational hierarchy tables."""

    pathway_names = list(ontology['Pathway'].keys())

    superclass_names = list(ontology['Superclass'].keys())

    class_names = list(ontology['Class'].keys())

    level_rows = []

    for level, names in [
        ("pathway", pathway_names),
        ("superclass", superclass_names),
        ("class", class_names),
    ]:

        for index, label in enumerate(names):

            level_rows.append({
                "level": level,
                "ontology_index": index,
                "label": label,
            })

    levels = pd.DataFrame(level_rows)

    # Pathway -> Superclass
    pathway_superclass_rows = []

    for superclass_index, metadata in (
        ontology[
            "Super_hierarchy"
        ].items()
    ):

        superclass_index = int(superclass_index)

        superclass = superclass_names[superclass_index]

        for pathway_index in (
            _normalize_index_list(
                metadata.get(
                    "Pathway",
                    [],
                )
            )
        ):

            pathway = pathway_names[int(pathway_index)]

            pathway_superclass_rows.append({
                "pathway": pathway,
                "superclass":
                    superclass,
            })

    pathway_superclass = (
        pd.DataFrame(
            pathway_superclass_rows
        )
        .drop_duplicates()
        .reset_index(drop=True)
    )

    # Superclass -> Class
    superclass_class_rows = []

    # Direct Class -> Pathway relationships are also retained
    # for hierarchy validation.
    class_pathway_rows = []

    for class_index, metadata in (
        ontology[
            "Class_hierarchy"
        ].items()
    ):

        class_index = int(class_index)

        class_label = class_names[class_index]

        for superclass_index in (
            _normalize_index_list(
                metadata.get(
                    "Superclass",
                    [],
                )
            )
        ):

            superclass = superclass_names[int(superclass_index)]

            superclass_class_rows.append({
                "superclass":
                    superclass,
                "class":
                    class_label,
            })

        for pathway_index in (
            _normalize_index_list(
                metadata.get(
                    "Pathway",
                    [],
                )
            )
        ):

            pathway = pathway_names[int(pathway_index)]

            class_pathway_rows.append({
                "class":
                    class_label,
                "pathway":
                    pathway,
            })

    superclass_class = pd.DataFrame(superclass_class_rows).drop_duplicates().reset_index(drop=True)

    class_pathway = pd.DataFrame(class_pathway_rows).drop_duplicates().reset_index(drop=True)

    return {
        "levels": levels,
        "pathway_superclass":
            pathway_superclass,
        "superclass_class":
            superclass_class,
        "class_pathway":
            class_pathway,
    }
    
def validate_npclassifier_ontology(
    df,
    ontology_tables,
    strict=True,
):
    """Check that every observed NPClassifier label exists in the loaded ontology."""

    ontology_levels = ontology_tables['levels']

    rows = []

    for level in NPCLASSIFIER_LEVELS:

        observed = set(df[level].explode().dropna())

        expected = set(ontology_levels.loc[ontology_levels['level'].eq(level), 'label'])

        unknown = sorted(observed - expected)

        rows.append({
            "level": level,
            "observed_labels":
                len(observed),
            "ontology_labels":
                len(expected),
            "unknown_labels":
                len(unknown),
            "unknown_label_names":
                "; ".join(unknown),
        })

    validation = pd.DataFrame(rows)

    if strict:

        problematic = validation['unknown_labels'] > 0

        if problematic.any():

            raise ValueError(
                "Observed classification labels "
                "were not found in the "
                "NPClassifier ontology:\n"
                f"{validation.loc[problematic]}"
            )

    return validation

# Sankey table construction

def build_pathway_sankey_links(
    df,
    pathway,
    ontology_tables,
    pathway_col="pathway",
    superclass_col="superclass",
    class_col="class",
    fractional_pathways=True,
):
    """Build ontology-valid, mass-conserving hierarchy links for one pathway."""

    pathway_superclass = ontology_tables['pathway_superclass']

    superclass_class = ontology_tables['superclass_class']

    class_pathway = ontology_tables['class_pathway']

    valid_path_super = set(zip(pathway_superclass['pathway'], pathway_superclass['superclass']))

    valid_super_class = set(zip(superclass_class['superclass'], superclass_class['class']))

    valid_class_path = set(zip(class_pathway['class'], class_pathway['pathway']))

    ontology_pathways = set(pathway_superclass['pathway'])

    if pathway not in ontology_pathways:
        raise ValueError(f'Unknown NPClassifier pathway: {pathway!r}')

    rows = []

    pathway_record_count = 0
    pathway_fractional_mass = 0.0

    invalid_superclass_assignments = 0
    orphan_class_assignments = 0

    for record_key, row in df[
        [
            pathway_col,
            superclass_col,
            class_col,
        ]
    ].iterrows():

        pathways = row[pathway_col]

        if pathway not in pathways:
            continue

        pathway_record_count += 1

        if fractional_pathways:
            pathway_weight = 1.0 / len(pathways)
        else:
            pathway_weight = 1.0

        pathway_fractional_mass += pathway_weight

        predicted_superclasses = row[superclass_col]

        predicted_classes = row[class_col]

        valid_superclasses = [
            superclass
            for superclass
            in predicted_superclasses
            if (
                pathway,
                superclass,
            )
            in valid_path_super
        ]

        invalid_superclass_assignments += len(predicted_superclasses) - len(valid_superclasses)

        valid_path_classes = {
            class_label
            for class_label
            in predicted_classes
            if (
                class_label,
                pathway,
            )
            in valid_class_path
        }

        # No valid superclass prediction.
        if not valid_superclasses:

            rows.append({
                "record_key":
                    record_key,
                "pathway":
                    pathway,
                "source_level":
                    "pathway",
                "source":
                    pathway,
                "target_level":
                    "superclass",
                "target":
                    "Unresolved superclass",
                "weight":
                    pathway_weight,
            })

            rows.append({
                "record_key":
                    record_key,
                "pathway":
                    pathway,
                "source_level":
                    "superclass",
                "source":
                    "Unresolved superclass",
                "target_level":
                    "class",
                "target":
                    "Unresolved class",
                "weight":
                    pathway_weight,
            })

            orphan_class_assignments += len(valid_path_classes)

            continue

        superclass_weight = pathway_weight / len(valid_superclasses)

        represented_classes = set()

        for superclass in valid_superclasses:

            rows.append({
                "record_key":
                    record_key,
                "pathway":
                    pathway,
                "source_level":
                    "pathway",
                "source":
                    pathway,
                "target_level":
                    "superclass",
                "target":
                    superclass,
                "weight":
                    superclass_weight,
            })

            valid_classes = [
                class_label
                for class_label
                in predicted_classes
                if (
                    superclass,
                    class_label,
                )
                in valid_super_class
                and (
                    class_label,
                    pathway,
                )
                in valid_class_path
            ]

            represented_classes.update(
                valid_classes
            )

            if valid_classes:

                class_weight = superclass_weight / len(valid_classes)

                for class_label in (
                    valid_classes
                ):

                    rows.append({
                        "record_key":
                            record_key,
                        "pathway":
                            pathway,
                        "source_level":
                            "superclass",
                        "source":
                            superclass,
                        "target_level":
                            "class",
                        "target":
                            class_label,
                        "weight":
                            class_weight,
                    })

            else:

                rows.append({
                    "record_key":
                        record_key,
                    "pathway":
                        pathway,
                    "source_level":
                        "superclass",
                    "source":
                        superclass,
                    "target_level":
                        "class",
                    "target":
                        "Unresolved class",
                    "weight":
                        superclass_weight,
                })

        orphan_class_assignments += len(valid_path_classes - represented_classes)

    raw_links = pd.DataFrame(rows)

    if raw_links.empty:
        raise ValueError(f'No records were assigned to pathway {pathway!r}.')

    links = (
        raw_links
        .groupby(
            [
                "pathway",
                "source_level",
                "source",
                "target_level",
                "target",
            ],
            as_index=False,
        )
        .agg(
            raw_compound_count=(
                "record_key",
                "nunique",
            ),
            weighted_flow=(
                "weight",
                "sum",
            ),
        )
    )

    first_level_flow = links.loc[links['source_level'].eq('pathway'), 'weighted_flow'].sum()

    second_level_flow = links.loc[links['source_level'].eq('superclass'), 'weighted_flow'].sum()

    qc = pd.DataFrame([
        {
            "pathway":
                pathway,
            "compound_count":
                pathway_record_count,
            "fractional_pathway_mass":
                pathway_fractional_mass,
            "pathway_to_superclass_flow":
                first_level_flow,
            "superclass_to_class_flow":
                second_level_flow,
            "mass_balance_error":
                abs(
                    first_level_flow
                    - second_level_flow
                ),
            "invalid_superclass_assignments":
                invalid_superclass_assignments,
            "orphan_class_assignments":
                orphan_class_assignments,
        }
    ])

    return links, qc

def prepare_pathway_sankey_display(
    links,
    min_super_fraction=0.01,
    min_class_fraction=0.01,
    max_superclasses=12,
    max_classes_per_superclass=8,
):
    """Aggregate low-flow Sankey nodes and express links as percentages of pathway flow."""
    # Validate input
    if links.empty:
        raise ValueError('Sankey link table is empty.')

    required_columns = {
        "pathway",
        "source_level",
        "source",
        "target_level",
        "target",
        "weighted_flow",
    }

    missing_columns = required_columns - set(links.columns)

    if missing_columns:
        raise KeyError(f'Missing required Sankey columns: {sorted(missing_columns)}')

    if not 0 <= min_super_fraction <= 1:
        raise ValueError('min_super_fraction must be between 0 and 1.')

    if not 0 <= min_class_fraction <= 1:
        raise ValueError('min_class_fraction must be between 0 and 1.')

    if (
        max_superclasses is not None
        and max_superclasses < 1
    ):
        raise ValueError('max_superclasses must be >= 1 or None.')

    if (
        max_classes_per_superclass is not None
        and max_classes_per_superclass < 1
    ):
        raise ValueError('max_classes_per_superclass must be >= 1 or None.')

    pathways = links['pathway'].dropna().unique()

    if len(pathways) != 1:
        raise ValueError('links must contain exactly one pathway.')

    pathway = pathways[0]
    # Separate hierarchy levels
    first = links.loc[links['source_level'].eq('pathway')].copy()

    second = links.loc[links['source_level'].eq('superclass')].copy()

    if first.empty:
        raise ValueError('No Pathway -> Superclass links were found.')

    pathway_total = first['weighted_flow'].sum()

    if pathway_total <= 0:
        raise ValueError('Pathway flow is zero.')
    # Determine which superclasses remain explicit
    ranked_superclasses = (
        first.loc[
            ~first["target"].eq(
                "Unresolved superclass"
            )
        ]
        .sort_values(
            "weighted_flow",
            ascending=False,
        )
        .copy()
    )

    ranked_superclasses['_pathway_fraction'] = ranked_superclasses['weighted_flow'] / pathway_total

    eligible_superclasses = (
        ranked_superclasses.loc[
            ranked_superclasses[
                "_pathway_fraction"
            ]
            >= min_super_fraction
        ]
        .copy()
    )

    if max_superclasses is not None:
        eligible_superclasses = eligible_superclasses.head(max_superclasses)

    keep_superclasses = set(eligible_superclasses['target'])

    if (
        first["target"]
        .eq(
            "Unresolved superclass"
        )
        .any()
    ):
        keep_superclasses.add(
            "Unresolved superclass"
        )

    # Map omitted superclasses to a common "Other superclasses" node.
    super_map = {}

    for superclass in (
        first["target"]
        .unique()
    ):

        if superclass in keep_superclasses:
            super_map[superclass] = superclass

        else:
            super_map[superclass] = 'Other superclasses'
    # Build display rows
    display_rows = []
    # First hierarchy level:
    # Pathway -> Superclass
    for row in first.itertuples(
        index=False
    ):

        display_rows.append({
            "pathway":
                pathway,

            "source_level":
                "pathway",

            "source":
                pathway,

            "target_level":
                "superclass",

            "target":
                super_map[
                    row.target
                ],

            "weighted_flow":
                row.weighted_flow,
        })
    # Second hierarchy level:
    # Superclass -> Class
    for superclass in (
        first["target"]
        .unique()
    ):

        superclass_links = second.loc[second['source'].eq(superclass)].copy()

        if superclass_links.empty:
            continue

        mapped_superclass = super_map[superclass]
        # Omitted superclasses:
        # collapse all descendant classes into "Other classes".
        if (
            mapped_superclass
            == "Other superclasses"
        ):

            total_flow = superclass_links['weighted_flow'].sum()

            display_rows.append({
                "pathway":
                    pathway,

                "source_level":
                    "superclass",

                "source":
                    "Other superclasses",

                "target_level":
                    "class",

                "target":
                    "Other classes",

                "weighted_flow":
                    total_flow,
            })

            continue
        # Explicit superclass:
        # decide which classes remain explicit.
        regular_classes = (
            superclass_links.loc[
                ~superclass_links[
                    "target"
                ].eq(
                    "Unresolved class"
                )
            ]
            .sort_values(
                "weighted_flow",
                ascending=False,
            )
            .copy()
        )

        regular_classes['_pathway_fraction'] = regular_classes['weighted_flow'] / pathway_total

        eligible_classes = (
            regular_classes.loc[
                regular_classes[
                    "_pathway_fraction"
                ]
                >= min_class_fraction
            ]
            .copy()
        )

        if (
            max_classes_per_superclass
            is not None
        ):
            eligible_classes = eligible_classes.head(max_classes_per_superclass)

        keep_classes = set(eligible_classes['target'])

        if (
            superclass_links[
                "target"
            ]
            .eq(
                "Unresolved class"
            )
            .any()
        ):
            keep_classes.add(
                "Unresolved class"
            )
        # Add superclass -> class links
        for row in (
            superclass_links
            .itertuples(
                index=False
            )
        ):

            if row.target in keep_classes:
                target = row.target

            else:
                target = "Other classes"

            display_rows.append({
                "pathway":
                    pathway,

                "source_level":
                    "superclass",

                "source":
                    mapped_superclass,

                "target_level":
                    "class",

                "target":
                    target,

                "weighted_flow":
                    row.weighted_flow,
            })
    # Convert rows to DataFrame and aggregate duplicated display links
    display = pd.DataFrame(display_rows)

    if display.empty:
        raise ValueError('No Sankey display links could be generated.')

    display = (
        display
        .groupby(
            [
                "pathway",
                "source_level",
                "source",
                "target_level",
                "target",
            ],
            as_index=False,
            sort=False,
        )
        .agg(
            weighted_flow=(
                "weighted_flow",
                "sum",
            )
        )
    )
    # Express flow as percentage of pathway composition
    display_pathway_total = (
        display.loc[
            display[
                "source_level"
            ].eq("pathway"),
            "weighted_flow",
        ]
        .sum()
    )

    if display_pathway_total <= 0:
        raise ValueError('Total displayed pathway flow must be greater than zero.')

    display['pathway_flow_pct'] = display['weighted_flow'] / display_pathway_total * 100
    # Generate unique node identifiers
    def source_key(row):

        return f"{row['source_level']}::{row['source']}"

    def target_key(row):

        # "Other classes" and "Unresolved class" must remain distinct
        # for each parent superclass. Otherwise Plotly would merge
        # them into one shared class node.
        if (
            row["target_level"] == "class"
            and row["target"]
            in {
                "Other classes",
                "Unresolved class",
            }
        ):

            return f"class::{row['target']}::{row['source']}"

        return f"{row['target_level']}::{row['target']}"

    display['source_key'] = display.apply(source_key, axis=1)

    display['target_key'] = display.apply(target_key, axis=1)
    # Final mass-balance validation
    first_level_total = display.loc[display['source_level'].eq('pathway'), 'weighted_flow'].sum()

    second_level_total = (
        display.loc[
            display[
                "source_level"
            ].eq("superclass"),
            "weighted_flow",
        ]
        .sum()
    )

    if not np.isclose(
        first_level_total,
        second_level_total,
        rtol=1e-9,
        atol=1e-9,
    ):
        raise ValueError(
            "Sankey mass conservation failed after display aggregation: "
            f"Pathway -> Superclass = {first_level_total}, "
            f"Superclass -> Class = {second_level_total}."
        )

    return display

# Visualization
def _sanitize_npclassifier_filename(
    value,
):
    """Convert a label into a filesystem-safe filename."""

    value = str(value).strip().lower()

    value = re.sub('[^a-z0-9]+', '_', value)

    return value.strip("_")

def plot_pathway_donut(
    frequency_table,
    value_col="fractional_count",
    figsize=(12, 9),
    colors=None,
    center_text=None,
    donut_width_pct=45,
    pie_radius=1.0,
    edge_linewidth=1.2,
    legend_fontsize=11,
    legend_gap=0.12,
    save=True,
    out_path=None,
    dpi=600,
    show=True,
):
    """Plot fractional pathway composition as a donut chart with a right-side legend."""
    if not 0 < donut_width_pct <= 100:
        raise ValueError("donut_width_pct must be > 0 and <= 100.")
    if pie_radius <= 0:
        raise ValueError("pie_radius must be greater than 0.")
    if edge_linewidth < 0:
        raise ValueError("edge_linewidth must be >= 0.")
    if legend_gap < 0:
        raise ValueError("legend_gap must be >= 0.")
    if value_col not in frequency_table.columns:
        raise KeyError(f"Column '{value_col}' not found.")

    table = (
        frequency_table.loc[frequency_table[value_col] > 0]
        .sort_values(value_col, ascending=False)
        .copy()
    )

    if table.empty:
        raise ValueError("No positive pathway values are available for plotting.")

    if colors is None:
        plot_colors = [
            NPCLASSIFIER_PATHWAY_COLORS.get(label, "#B8B8B8")
            for label in table["label"]
        ]
    else:
        if len(colors) != len(table):
            raise ValueError("Length of colors must match the number of plotted pathways.")
        plot_colors = colors

    plot_total = table[value_col].sum()
    table["plot_pct"] = table[value_col] / plot_total * 100

    fig, ax = plt.subplots(figsize=figsize)

    wedges, _ = ax.pie(
        table[value_col],
        labels=None,
        colors=plot_colors,
        radius=pie_radius,
        startangle=90,
        counterclock=False,
        wedgeprops={
            "width": pie_radius * (donut_width_pct / 100),
            "edgecolor": "white",
            "linewidth": edge_linewidth,
        },
    )

    if center_text is None:
        if "fractional_count" in table.columns:
            total = int(round(table["fractional_count"].sum()))
            center_text = f"{total:,}\nmolecules"
        else:
            center_text = "Cuban-NPDB\nmolecules"

    ax.text(
        0,
        0,
        center_text,
        ha="center",
        va="center",
        fontsize=18,
        weight="bold",
    )

    legend_labels = [
        f"{row.label} ({row.plot_pct:.1f}%)"
        for row in table.itertuples()
    ]

    ax.legend(
        wedges,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(1.0 + legend_gap, 0.5),
        ncol=1,
        frameon=False,
        fontsize=legend_fontsize,
        borderaxespad=0.0,
        handlelength=1.2,
        handletextpad=0.6,
        columnspacing=1.0,
        labelspacing=0.8,
    )

    ax.set_aspect("equal")
    fig.tight_layout()

    if save:
        if out_path is None:
            out_path = NPCLASSIFIER_OUTPUT_DIRS["figures"] / "pathway_distribution.png"

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            out_path,
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0.05,
        )

        print(f"Saved: {out_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return ax

def plot_top_npclassifier_labels(
    frequency_table,
    level,
    top_n=10,
    value_col="compound_pct",
    figsize=(9, 8),
    color=CUBAN_NPDB_COLOR,
    bar_height=0.75,
    fontsize=15,
    label_fontsize=12,
    xlabel_x=0.5,
    xlabel_y=0.02,
    print_other=True,
    save=True,
    out_path=None,
    dpi=600,
    show=True,
):
    """Plot the most frequent labels and report the aggregate of omitted labels."""
    required_columns = {"label", "is_unclassified", "compound_count", value_col}
    missing = required_columns - set(frequency_table.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")
    if top_n < 1:
        raise ValueError("top_n must be >= 1.")

    ranked = (frequency_table.loc[~frequency_table["is_unclassified"]]
              .sort_values("compound_count", ascending=False).copy())
    shown = ranked.head(top_n).copy()
    omitted = ranked.iloc[top_n:].copy()

    if shown.empty:
        raise ValueError("No classified labels are available for plotting.")

    table = shown.iloc[::-1]
    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.barh(
        table["label"],
        table[value_col],
        height=bar_height,
        color=color,
        edgecolor="black",
        linewidth=0.7,
    )

    if value_col.endswith("_pct"):
        xlabel = "Percentage of Cuban-NPDB molecules (%)"
    else:
        xlabel = "Number of Cuban-NPDB molecules"

    ax.set_ylabel("")
    ax.tick_params(axis="both", labelsize=fontsize)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.5)
    ax.spines["bottom"].set_linewidth(1.5)

    x_max = table[value_col].max()
    ax.set_xlim(0, x_max * 1.16 if x_max > 0 else 1)

    for bar, value in zip(bars, table[value_col]):
        text = f"{value:.1f}%" if value_col.endswith("_pct") else f"{value:,.0f}"
        ax.text(
            value + x_max * 0.015,
            bar.get_y() + bar.get_height() / 2,
            text,
            va="center",
            fontsize=label_fontsize,
        )

    fig.tight_layout()

    ax.set_xlabel(xlabel, fontsize=20)
    ax.xaxis.set_label_coords(
        xlabel_x,
        xlabel_y,
        transform=fig.transFigure,
    )

    if save:
        if out_path is None:
            filename = f"top_{top_n}_{_sanitize_npclassifier_filename(level)}.png"
            out_path = NPCLASSIFIER_OUTPUT_DIRS["figures"] / filename
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.05)
        print(f"Saved: {out_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    if print_other:
        level_key = str(level).strip().lower()
        other_label = {
            "class": "Other classes",
            "classes": "Other classes",
            "superclass": "Other superclasses",
            "superclasses": "Other superclasses",
        }.get(level_key, f"Other {level_key}")

        other_total = omitted[value_col].sum()
        metric_label = {
            "compound_pct": "compound coverage",
            "compound_count": "compound count",
            "assignment_pct": "assignment share",
            "assignment_count": "assignment count",
            "fractional_pct": "fractional share",
            "fractional_count": "fractional count",
        }.get(value_col, value_col)

        if value_col.endswith("_pct"):
            total_text = f"{other_total:.2f}%"
        elif value_col.endswith("_count") and value_col != "fractional_count":
            total_text = f"{other_total:,.0f}"
        else:
            total_text = f"{other_total:,.2f}"

        print(
            f"{other_label}: {len(omitted):,} labels not shown; "
            f"summed {metric_label} = {total_text}."
        )

    return ax


def _hex_to_rgba(
    hex_color,
    alpha=1.0,
):
    """Convert a hexadecimal color to a Plotly rgba string."""

    hex_color = (
        hex_color.lstrip("#")
    )

    red = int(hex_color[0:2], 16)

    green = int(hex_color[2:4], 16)

    blue = int(hex_color[4:6], 16)

    return f'rgba({red},{green},{blue},{alpha})'

def _interleave_sankey_nodes(keys, flow_map):
    """Alternate high- and low-flow Sankey nodes."""
    ranked = sorted(keys, key=lambda key: flow_map.get(key, 0.0), reverse=True)

    ordered = []
    left = 0
    right = len(ranked) - 1

    while left <= right:
        ordered.append(ranked[left])
        left += 1

        if left <= right:
            ordered.append(ranked[right])
            right -= 1

    return ordered

def _sankey_y_positions(keys, flow_map, gap_fraction=0.008, margin=0.01):
    """Return flow-aware normalized y positions for an ordered node level."""
    if not keys:
        return {}

    if len(keys) == 1:
        return {keys[0]: 0.5}

    weights = np.array(
        [max(float(flow_map.get(key, 0.0)), 0.0) for key in keys],
        dtype=float,
    )

    if weights.sum() == 0:
        weights = np.ones(len(keys), dtype=float)

    total_gap = gap_fraction * (len(keys) - 1)
    available = 1.0 - (2 * margin) - total_gap

    if available <= 0:
        raise ValueError(
            "Too many nodes for the selected gap_fraction and margin."
        )

    heights = weights / weights.sum() * available

    positions = {}
    cursor = margin

    for key, node_height in zip(keys, heights):
        # Position each node at the center of its allocated vertical region.
        positions[key] = cursor + node_height / 2
        cursor += node_height + gap_fraction

    return positions

def plot_pathway_sankey(
    display_links,
    pathway,
    value_col="pathway_flow_pct",
    width=2000,
    height=None,
    aspect_ratio=0.30,
    font_size=14,
    pathway_font_size=None,
    superclass_font_size=None,
    class_font_size=None,
    min_class_label_pct=0.0,
    node_order="interleave",
    node_gap_fraction=0.008,
    node_vertical_margin=0.01,
    pathway_x=0.03,
    superclass_x=0.50,
    class_x=0.90,
    node_pad=15,
    node_thickness=22,
    export_scale=1.0,
    save=True,
    out_path=None,
    save_html=True,
    show=True,
):
    """
    Plot a pathway-specific Sankey with explicit hierarchy-aware node positions.

    `node_order="interleave"` alternates high- and low-flow nodes within
    superclass and class levels. Vertical positions are weighted by node flow
    to reduce clustering of small nodes and improve label separation.
    """

    if width <= 0:
        raise ValueError("width must be greater than 0.")

    if aspect_ratio is not None and aspect_ratio <= 0:
        raise ValueError("aspect_ratio must be greater than 0 or None.")

    if export_scale <= 0:
        raise ValueError("export_scale must be greater than 0.")

    if not 0 <= min_class_label_pct <= 100:
        raise ValueError("min_class_label_pct must be between 0 and 100.")

    if node_gap_fraction < 0:
        raise ValueError("node_gap_fraction must be >= 0.")

    if not 0 <= node_vertical_margin < 0.5:
        raise ValueError("node_vertical_margin must be >= 0 and < 0.5.")

    if not (0 <= pathway_x <= 1):
        raise ValueError("pathway_x must be between 0 and 1.")

    if not (0 <= superclass_x <= 1):
        raise ValueError("superclass_x must be between 0 and 1.")

    if not (0 <= class_x <= 1):
        raise ValueError("class_x must be between 0 and 1.")

    links = display_links.loc[
        display_links["pathway"].eq(pathway)
    ].copy()

    if links.empty:
        raise ValueError(f"No Sankey links found for {pathway!r}.")

    if value_col not in links.columns:
        raise KeyError(
            f"Column '{value_col}' not found in Sankey display table."
        )

    # Resolve hierarchy-specific font sizes.
    pathway_font_size = pathway_font_size or font_size
    superclass_font_size = superclass_font_size or font_size
    class_font_size = class_font_size or font_size

    level_font_sizes = {
        "pathway": pathway_font_size,
        "superclass": superclass_font_size,
        "class": class_font_size,
    }

    # Build node metadata.
    node_info = {}

    for row in links.itertuples(index=False):
        node_info[row.source_key] = {
            "label": row.source,
            "level": row.source_level,
        }

        node_info[row.target_key] = {
            "label": row.target,
            "level": row.target_level,
        }

    level_keys = {
        level: [
            key
            for key, info in node_info.items()
            if info["level"] == level
        ]
        for level in ["pathway", "superclass", "class"]
    }

    # Calculate node flow.
    incoming_flow = (
        links.groupby("target_key")[value_col]
        .sum()
        .to_dict()
    )

    outgoing_flow = (
        links.groupby("source_key")[value_col]
        .sum()
        .to_dict()
    )

    all_node_keys = (
        level_keys["pathway"]
        + level_keys["superclass"]
        + level_keys["class"]
    )

    node_flow_pct = {
        key: max(
            float(incoming_flow.get(key, 0.0)),
            float(outgoing_flow.get(key, 0.0)),
        )
        for key in all_node_keys
    }

    # Determine vertical ordering independently for each hierarchy level.
    if node_order == "interleave":
        superclass_keys = _interleave_sankey_nodes(
            level_keys["superclass"],
            node_flow_pct,
        )

        class_keys = _interleave_sankey_nodes(
            level_keys["class"],
            node_flow_pct,
        )

    elif node_order == "frequency":
        superclass_keys = sorted(
            level_keys["superclass"],
            key=lambda key: node_flow_pct.get(key, 0.0),
            reverse=True,
        )

        class_keys = sorted(
            level_keys["class"],
            key=lambda key: node_flow_pct.get(key, 0.0),
            reverse=True,
        )

    elif node_order == "input":
        superclass_keys = level_keys["superclass"]
        class_keys = level_keys["class"]

    else:
        raise ValueError(
            "node_order must be 'input', 'frequency', or 'interleave'."
        )

    pathway_keys = level_keys["pathway"]

    node_keys = (
        pathway_keys
        + superclass_keys
        + class_keys
    )

    node_index = {
        key: index
        for index, key in enumerate(node_keys)
    }

    # Calculate explicit flow-aware vertical positions.
    pathway_y = _sankey_y_positions(
        pathway_keys,
        node_flow_pct,
        gap_fraction=node_gap_fraction,
        margin=node_vertical_margin,
    )

    superclass_y = _sankey_y_positions(
        superclass_keys,
        node_flow_pct,
        gap_fraction=node_gap_fraction,
        margin=node_vertical_margin,
    )

    class_y = _sankey_y_positions(
        class_keys,
        node_flow_pct,
        gap_fraction=node_gap_fraction,
        margin=node_vertical_margin,
    )

    node_y_map = {
        **pathway_y,
        **superclass_y,
        **class_y,
    }

    node_x_map = {}

    for key in pathway_keys:
        node_x_map[key] = pathway_x

    for key in superclass_keys:
        node_x_map[key] = superclass_x

    for key in class_keys:
        node_x_map[key] = class_x

    node_x = [node_x_map[key] for key in node_keys]
    node_y = [node_y_map[key] for key in node_keys]

    # Prepare labels.
    raw_labels = [
        node_info[key]["label"]
        for key in node_keys
    ]

    labels = []

    for key in node_keys:
        label = node_info[key]["label"]
        level = node_info[key]["level"]
        flow_pct = node_flow_pct[key]

        hide_class_label = (
            level == "class"
            and flow_pct < min_class_label_pct
            and not label.startswith("Other")
            and not label.startswith("Unresolved")
        )

        if hide_class_label:
            labels.append("")
            continue

        size = level_font_sizes[level]

        labels.append(
            f"<span style='font-size:{size}px'>{label}</span>"
        )

    # Colors.
    base_color = NPCLASSIFIER_PATHWAY_COLORS.get(
        pathway,
        CUBAN_NPDB_COLOR,
    )

    node_colors = []

    for key in node_keys:
        label = node_info[key]["label"]
        level = node_info[key]["level"]

        if label.startswith("Other") or label.startswith("Unresolved"):
            node_colors.append("rgba(170,170,170,0.75)")

        elif level == "pathway":
            node_colors.append(
                _hex_to_rgba(base_color, 1.0)
            )

        elif level == "superclass":
            node_colors.append(
                _hex_to_rgba(base_color, 0.78)
            )

        else:
            node_colors.append(
                _hex_to_rgba(base_color, 0.55)
            )

    # Links.
    sources = [
        node_index[key]
        for key in links["source_key"]
    ]

    targets = [
        node_index[key]
        for key in links["target_key"]
    ]

    values = (
        links[value_col]
        .astype(float)
        .tolist()
    )

    link_customdata = (
        links[["source", "target"]]
        .to_numpy()
    )

    # Figure dimensions.
    if aspect_ratio is not None:
        height = int(round(width * aspect_ratio))

    elif height is None:
        height = max(
            700,
            min(1600, 32 * len(node_keys)),
        )

    if height <= 0:
        raise ValueError("height must be greater than 0.")

    # Figure.
    fig = go.Figure(
        data=[
            go.Sankey(
                arrangement="fixed",
                valueformat=".1f",
                valuesuffix="%",

                textfont={
                    "size": font_size,
                    "family": "Arial",
                },

                node={
                    "pad": node_pad,
                    "thickness": node_thickness,
                    "x": node_x,
                    "y": node_y,

                    "line": {
                        "color": "rgba(50,50,50,0.45)",
                        "width": 0.7,
                    },

                    "label": labels,
                    "customdata": raw_labels,
                    "color": node_colors,

                    "hovertemplate": (
                        "%{customdata}"
                        "<br>"
                        "Share of pathway composition: "
                        "%{value:.1f}%"
                        "<extra></extra>"
                    ),
                },

                link={
                    "source": sources,
                    "target": targets,
                    "value": values,
                    "customdata": link_customdata,
                    "color": _hex_to_rgba(base_color, 0.23),

                    "hovertemplate": (
                        "%{customdata[0]}"
                        " → "
                        "%{customdata[1]}"
                        "<br>"
                        "Share of pathway composition: "
                        "%{value:.1f}%"
                        "<extra></extra>"
                    ),
                },
            )
        ]
    )

    fig.update_layout(
        autosize=False,
        width=int(width),
        height=int(height),

        font={
            "size": font_size,
            "family": "Arial",
        },

        margin={
            "l": 0,
            "r": 0,
            "t": 8,
            "b": 8,
        },

        paper_bgcolor="white",
        plot_bgcolor="white",
    )

    # Save.
    if save:
        if out_path is None:
            filename = (
                f"{_sanitize_npclassifier_filename(pathway)}"
                "_sankey.png"
            )

            out_path = (
                NPCLASSIFIER_OUTPUT_DIRS["sankey"]
                / filename
            )

        out_path = Path(out_path)
        out_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if save_html:
            html_path = out_path.with_suffix(".html")

            fig.write_html(
                html_path,
                auto_open=False,
            )

            print(
                f"Saved interactive Sankey: {html_path}"
            )

        try:
            fig.write_image(
                str(out_path),
                format="png",
                width=int(width),
                height=int(height),
                scale=export_scale,
            )

            png_width = int(round(width * export_scale))
            png_height = int(round(height * export_scale))

            print(
                f"Saved Sankey: {out_path}\n"
                f"Layout: {width} × {height} px "
                f"(1:{height / width:.2f})\n"
                f"PNG: {png_width} × {png_height} px "
                f"(scale={export_scale:g})"
            )

        except Exception as exc:
            warnings.warn(
                "Static Sankey export failed. "
                "The interactive HTML was still saved. "
                "Plotly static export requires Kaleido. "
                f"Original error: {exc}",
                RuntimeWarning,
            )

    if show:
        fig.show()

    return fig

# Excel export

def export_npclassifier_analysis(
    summary_table,
    frequency_tables,
    ontology_tables,
    ontology_validation,
    ontology_provenance,
    sankey_links,
    sankey_display_links,
    sankey_qc,
    visualization_metadata=None,
    output_path=None,
):
    """Export classification, ontology, Sankey, and visualization metadata to Excel."""

    if output_path is None:

        output_path = NPCLASSIFIER_OUTPUT_DIRS['statistics'] / 'npclassifier_analysis_metadata.xlsx'

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    provenance = pd.DataFrame({
        "Parameter":
            list(
                ontology_provenance.keys()
            ),
        "Value":
            list(
                ontology_provenance.values()
            ),
    })

    all_sankey_links = pd.concat(sankey_links.values(), ignore_index=True)

    all_display_links = pd.concat(sankey_display_links.values(), ignore_index=True)

    all_qc = pd.concat(sankey_qc.values(), ignore_index=True)

    sheets = {
        "Dataset summary":
            summary_table,

        "Pathway frequencies":
            frequency_tables[
                "pathway"
            ],

        "Superclass frequencies":
            frequency_tables[
                "superclass"
            ],

        "Class frequencies":
            frequency_tables[
                "class"
            ],

        "Ontology labels":
            ontology_tables[
                "levels"
            ],

        "Ontology P-S":
            ontology_tables[
                "pathway_superclass"
            ],

        "Ontology S-C":
            ontology_tables[
                "superclass_class"
            ],

        "Ontology C-P":
            ontology_tables[
                "class_pathway"
            ],

        "Ontology validation":
            ontology_validation,

        "Sankey links":
            all_sankey_links,

        "Sankey display":
            all_display_links,

        "Sankey QC":
            all_qc,

        "Ontology provenance":
            provenance,
    }

    if visualization_metadata is not None:

        sheets['Visualization metadata'] = visualization_metadata

    with pd.ExcelWriter(
        output_path,
        engine="openpyxl",
    ) as writer:

        for sheet_name, table in (
            sheets.items()
        ):

            table.to_excel(
                writer,
                sheet_name=sheet_name,
                index=False,
            )

            worksheet = writer.sheets[sheet_name]

            worksheet.freeze_panes = 'A2'

            worksheet.auto_filter.ref = worksheet.dimensions

            for column_cells in (
                worksheet.columns
            ):

                width = max(
                    len(str(cell.value))
                    if cell.value
                    is not None
                    else 0
                    for cell
                    in column_cells
                )

                worksheet.column_dimensions[
                    column_cells[
                        0
                    ].column_letter
                ].width = min(
                    max(
                        width + 2,
                        12,
                    ),
                    45,
                )

    print(
        "Saved NPClassifier analysis "
        f"metadata to: {output_path}"
    )

    return output_path