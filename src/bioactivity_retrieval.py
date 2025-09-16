"""
bioactivity_retrieval.py

This module defines functions for the bioactivity retrieval using
the ChEMBL API.

Author: Juan F. Avellaneda-Tamayo
PhD Student, IPB-Halle, UNAM.
"""

### Library imports
import pandas as pd
from joblib import Parallel, delayed
from rdkit import Chem