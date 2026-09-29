"""
natural_product_classification.py

NPClassifier web-service workflow for natural-product structural classification.

The module validates and URL-encodes SMILES, performs bounded batch requests,
retries transient failures, records explicit request status, and supports
checkpoint/resume processing.

Author: Juan F. Avellaneda-Tamayo
PhD Student, UNAM, IPB-Halle.
"""

### Library imports
from __future__ import annotations

import ast
import json
from json import JSONDecodeError
from pathlib import Path
from time import sleep
from typing import Any
from urllib.parse import quote_plus

import pandas as pd
import requests
from joblib import Parallel, delayed

DEFAULT_SERVER_URL = "https://npclassifier.gnps2.org/classify"
DEFAULT_USER_AGENT = (
    "Cuban_NPDB-NPClassifier/1.0 "
    "(research workflow; contact: jufe.avellaneda@gmail.com)"
    )
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

### Parse list fields
def _parse_list_field(data: dict[str, Any], field: str) -> Any:
    """Parse an NPClassifier list field, accepting list or string-list formats."""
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
    """Normalize common boolean representations returned by NPClassifier."""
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
    """Classify one molecule and return predictions plus request metadata."""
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
    """Load and validate an existing checkpoint."""
    
    path = Path(checkpoint_path)
    
    if not path.exists():
        return None

    try:
        checkpoint = pd.read_csv(path)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load checkpoint: {path}"
        ) from exc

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
    """Classify unique aglycones in bounded batches with checkpoint/resume."""
    if smiles_column not in df.columns:
        raise ValueError(f"SMILES column '{smiles_column}' was not found.")

    work_df = df.copy().reset_index(drop=True)
    duplicate_count = work_df[smiles_column].duplicated().sum()
    if duplicate_count:
        raise ValueError(
            f"Input contains {duplicate_count} duplicated values in "
            f"'{smiles_column}'. Remove duplicate aglycones first."
        )

    checkpoint = _load_checkpoint(checkpoint_path) if (
        checkpoint_path is not None and resume
    ) else None

    if checkpoint is not None and len(checkpoint):
        if smiles_column not in checkpoint.columns:
            raise ValueError(
                f"Checkpoint lacks the required SMILES column '{smiles_column}'."
            )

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
            successful_batch = sum(
                x["npclassifier_status"] == "success" for x in batch_results
            )
            processed = min(start + batch_size, len(records))
            print(
                f"Processed {processed:,}/{len(records):,} pending; "
                f"{successful_batch}/{len(batch_results)} successful in batch."
            )

        if checkpoint_path is not None:
            current = pd.DataFrame(new_results)
            checkpoint_out = pd.concat(
                [successful_checkpoint, current], ignore_index=True
            )
            checkpoint_out.to_csv(checkpoint_path, index=False)

        if start + batch_size < len(records):
            sleep(sleep_time)

    current = pd.DataFrame(new_results)
    final_df = pd.concat(
        [successful_checkpoint, current], ignore_index=True
    )

    order_map = {
        smiles: i for i, smiles in enumerate(work_df[smiles_column])
    }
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
    """Return a compact quality-control summary."""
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