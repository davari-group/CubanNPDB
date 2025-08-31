"""
natural_product_classification.py

This module defines the functions used for natural product classification of molecules
using the NPClassifier web interface. Molecules are classified into biosynthetic pathways,
superclasses, and classes based on their SMILES representations.

Author: Juan F. Avellaneda-Tamayo
PhD Student, IPB-Halle, UNAM.
"""

### Library imports
import requests
import json
import ast
from json import JSONDecodeError
from joblib import Parallel, delayed
import pandas as pd
from time import sleep
from urllib.parse import quote_plus

### Parse list fields
def _parse_list_field(data: dict, field: str):
    val = data.get(field, "NA")
    if isinstance(val, str):
        try:
            parsed = ast.literal_eval(val)
            if isinstance(parsed, list):
                return parsed
        except (ValueError, SyntaxError):
            pass
    return val

### NPClassifier function
def npclassification(row, smiles_column = "sugar_removed_curated_smiles", timeout: int = 20):
    """
    Classify a single molecule using NPClassifier based on its SMILES representation.

    Parameters:
        row (pd.Series): A row from a pandas DataFrame containing molecule information.
        smiles_column (str): Column name where the SMILES string is stored.

    Returns:
        dict: A dictionary containing the original data plus NPClassifier results.
    """
    smiles = row[smiles_column]
    result = row.to_dict()

    try:
        # Check if the SMILES is not empty or NaN
        if pd.isna(smiles) or str(smiles).strip() == "":
            raise ValueError("Invalid SMILES")
        
        # URL encode the SMILES string to avoid issues with special characters
        encoded_smiles = quote_plus(str(smiles))

        response = requests.get(f"https://npclassifier.ucsd.edu/classify?smiles={encoded_smiles}", timeout = timeout)

        # Check if response is valid JSON and successful
        if response.status_code == 200 and response.text.strip():
            try:
                data = response.json()
                result.update({
                    "pathway": _parse_list_field(data, "pathway_results"),
                    "superclass": _parse_list_field(data, "superclass_results"),
                    "class": _parse_list_field(data, "class_results"),
                    "is_glycoside": data.get("isglycoside", "NA")
                })
            except JSONDecodeError:
                result.update({
                    "pathway": "Invalid JSON",
                    "superclass": "Invalid JSON",
                    "class": "Invalid JSON",
                    "is_glycoside": "Invalid JSON"
                })
        else:
            result.update({
                "pathway": f"HTTP Error {response.status_code}",
                "superclass": "Error",
                "class": "Error",
                "is_glycoside": "Error"
            })

    except Exception as e:
        result.update({
            "pathway": f"Error: {str(e)}",
            "superclass": "Error",
            "class": "Error",
            "is_glycoside": "Error"
        })

    return result


### Classify the dataframe parallelly
def npclassifier_dataframe(
    df: pd.DataFrame,
    smiles_column = "sugar_removed_curated_smiles",
    n_jobs: int = -1,
    batch_size: int = 500,
    sleep_time: float = 0.5,
    # total_retries: int = 3
    ):

    records = df.to_dict("records")
    results = []
    
    for i in range(0, len(records), batch_size):
        batch = records[i:i + batch_size]
        batch_out = Parallel(n_jobs=n_jobs, backend = "threading")(
            delayed(npclassification)(pd.Series(rec), smiles_column = smiles_column)
            for rec in batch
        )
        results.extend(batch_out)
        
        if i + batch_size < len(records):
            sleep(sleep_time)  # Sleep between batches to avoid rate limiting
        
    return pd.DataFrame(results)

### Parse list columns in dataframe when reading from CSV
def parse_list_columns(df, cols=('pathway','superclass','class')):
    """
    Convert stringified lists in CSV back to Python lists
    for the specified columns.
    """
    for c in cols:
        if c in df.columns:
            df[c] = df[c].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) and x.startswith('[') else x
            )
    return df