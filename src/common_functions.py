"""
common_functions.py

This module defines the functions used for common tasks across different scripts and notebooks into the project.

Author: Juan F. Avellaneda-Tamayo
PhD Student, IPB-Halle, UNAM.
"""

import ast
import pandas as pd
import numpy as np

### Parse list columns in dataframe when reading from CSV
def parse_list_columns(df, cols=('pathway','superclass','class')):
    """
    Convert stringified lists in CSV back to Python lists
    for the specified columns.

    Robust handling:
    - "NA", "Error", or NaN -> []
    - stringified list -> parsed to real list
    - already a list -> unchanged
    - any other scalar -> wrapped in a list
    """
    def safe_parse(x):
        # Case 1: missing or error
        if x in ("NA", "Error") or pd.isna(x):
            return []
        # Case 2: already a list
        if isinstance(x, list):
            return x
        # Case 3: string that looks like a list
        if isinstance(x, str) and x.startswith("[") and x.endswith("]"):
            try:
                parsed = ast.literal_eval(x)
                if isinstance(parsed, list):
                    return parsed
            except (ValueError, SyntaxError):
                return []
        # Case 4: any other scalar -> wrap in list
        return [x]

    for c in cols:
        if c in df.columns:
            df[c] = df[c].apply(safe_parse)

    return df