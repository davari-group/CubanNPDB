"""
bioactivity_retrieval.py
========================

Utilities to augment a molecular DataFrame with bioactivity metadata from
the ChEMBL API. Given a SMILES column, the workflow:

1) Converts SMILES -> InChIKey (RDKit)
2) Queries ChEMBL "molecule" endpoint to retrieve:
    - molecule_chembl_id
    - indication_class (collapsed & split into columns)
3) Queries ChEMBL "activity" endpoint (only 'Active' records) to retrieve:
    - target_chembl_id, target_organism, target_pref_name (as aligned lists)
    - promiscuity (count of unique target triplets)
    - promiscuity_index (min-max normalization in [0, 1] across the result)

The merge strategy preserves the original row count: each input row returns
exactly one output row.

Author: Juan F. Avellaneda-Tamayo
PhD Student, IPB-Halle, UNAM.
"""

### Library imports
from chembl_webresource_client.new_client import new_client
from chembl_webresource_client.utils import utils
from joblib import Parallel, delayed
import requests
import urllib.parse
import time
import pandas as pd
import numpy as np
from typing import Optional
from rdkit import Chem
from rdkit.Chem import inchi

### Initialize ChEMBL clients once
molecule_client = new_client.molecule
activity_client = new_client.activity

def _smiles_to_inchikey(smiles):
    
    """
    Convert a SMILES string to a standard InChIKey using RDKit.

    Parameters
    ----------
    smiles : str
        Input SMILES string.

    Returns
    -------
    Optional[str]
        The standard InChIKey if conversion succeeds; otherwise None.

    Notes
    -----
    - Rows yielding None are dropped before querying ChEMBL.
    - This function is parallel-safe and used within joblib.Parallel.
    """
    
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return inchi.MolToInchiKey(mol)

def query_bioactivity_table(
    df: pd.DataFrame,
    smiles_col: str = "sugar_removed_curated_smiles",
    n_jobs: int = -1,
    batch_size: int = 200
    ) -> pd.DataFrame:
    
    """
    Enrich a DataFrame of molecules with ChEMBL molecule and activity metadata.

    The pipeline:
    1) SMILES -> InChIKey (RDKit, parallel).
    2) Query ChEMBL 'molecule' endpoint by InChIKey to collect:
        - molecule_chembl_id
        - indication_class (strings collapsed across server rows)
    3) Split 'indication_class' into multiple columns: indication_class_1..N.
    4) Query ChEMBL 'activity' endpoint for 'Active' records of retrieved
        molecule_chembl_id values to collect per-molecule aligned lists of:
        - target_chembl_id, target_organism, target_pref_name
        Also compute:
        - promiscuity (count of unique target triplets)
        - promiscuity_index (normalized in [0, 1] across the output)

    Merge logic preserves the original number of rows.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing at least the SMILES column.
    smiles_col : str, default "sugar_removed_curated_smiles"
        Column name with SMILES strings.
    n_jobs : int, default -1
        Joblib parallelism for SMILES -> InChIKey (threads).
        -1 uses all available cores.
    batch_size : int, default 200
        Batch size for ChEMBL API queries using the "__in" operator.

    Returns
    -------
    pd.DataFrame
        Original DataFrame plus:
        - standard_inchi_key
        - molecule_chembl_id (if found)
        - indication_class_1..k (split columns)
        - promiscuity (int)
        - promiscuity_index (float in [0, 1])
        - target_chembl_id (list[str])
        - target_organism (list[str])
        - target_pref_name (list[str])

    Notes
    -----
    - Uses stable "mergesort" where ordering matters for reproducibility.
    - Drops rows with invalid SMILES before querying (they remain in output
        but with NaNs for fetched fields).
    - This function is I/O-bound (web requests). Consider modest batch_size
        to balance throughput and server load.
    """
    
    ### Prepare and convert SMILES to InChIKey
    tmp = df[[smiles_col]].copy()
    tmp["__row_ix__"] = np.arange(len(tmp))
    tmp["standard_inchi_key"] = Parallel(n_jobs = n_jobs, backend = "threading")(
        delayed(_smiles_to_inchikey)(s) for s in tmp[smiles_col].astype(str).tolist()
    )
    tmp = tmp.dropna(subset=["standard_inchi_key"])

    ### Molecule endpoint lookups by InChIKey
    records = []
    inchis = tmp["standard_inchi_key"].tolist()
    for i in range(0, len(inchis), batch_size):
        chunk = inchis[i:i + batch_size]
        joined = ",".join(chunk)
        queries = molecule_client.filter(
            molecule_structures__standard_inchi_key__in = joined
        ).only(
            "indication_class",
            "molecule_chembl_id",
            "molecule_structures",
        )
        records.extend(list(queries))

    chembl_df = pd.DataFrame.from_records(records)
    if chembl_df.empty:
        chembl_df = pd.DataFrame(columns=["indication_class", "molecule_chembl_id", "standard_inchi_key"])
        
    else:
        for c in ["indication_class", "molecule_chembl_id", "molecule_structures"]:
            if c not in chembl_df.columns:
                chembl_df[c] = np.nan
        
        chembl_df["standard_inchi_key"] = chembl_df["molecule_structures"].apply(
            lambda d: (d or {}).get("standard_inchi_key") if isinstance(d, dict) else None
        )
        
        chembl_df = chembl_df.dropna(subset = ["standard_inchi_key"])
        chembl_df = chembl_df[["standard_inchi_key", "molecule_chembl_id", "indication_class"]]
        
        def _collapse_classes(s: pd.Series) -> str:
            tokens = []
            for part in s.fillna("").astype(str):
                if not part:
                    continue
                tokens.extend([t.strip() for t in part.split(";") if t.strip()])
            return ";".join(sorted(set(tokens)))
        
        agg_rules = {
            "molecule_chembl_id": lambda x: next((v for v in x if pd.notna(v)), np.nan),
            "indication_class": _collapse_classes,
        }
        chembl_df = chembl_df.groupby("standard_inchi_key", as_index = False).agg(agg_rules)
    
    ### Merge molecule info back to original rows
    out = df.copy()
    out = out.merge(
        tmp[["__row_ix__", "standard_inchi_key"]],
        left_index = True, right_on = "__row_ix__", how = "left"
    ).drop(columns = ["__row_ix__"])

    out = out.merge(chembl_df, on = "standard_inchi_key", how = "left")
    
    if "indication_class" not in out.columns:
        out["indication_class"] = ""

    split = out["indication_class"].fillna("").astype(str).str.split(";", expand = True)
    max_cols = split.shape[1]
    split.columns = [f"indication_class_{i + 1}" for i in range(max_cols)]
    out = pd.concat([out.drop(columns = ["indication_class"]), split.replace("", np.nan)], axis = 1)
    
    ### Activity endpoint lookups for Active reported molecules
    mol_ids = out["molecule_chembl_id"].dropna().astype(str).unique().tolist()
    act_records = []
    
    for i in range(0, len(mol_ids), batch_size):
        chunk = mol_ids[i:i + batch_size]
        joined = ",".join(chunk)
        queries = activity_client.filter(
            molecule_chembl_id__in = joined
        ).filter(
            activity_comment__iexact = "Active"
        ).only(
            "molecule_chembl_id", "target_chembl_id", "target_organism", "target_pref_name"
        )
        act_records.extend(list(queries))
        
    if act_records:
        act_df = pd.DataFrame.from_records(act_records)
        act_df["molecule_chembl_id"] = act_df["molecule_chembl_id"].astype(str)
        act_df = act_df.dropna(subset = ["molecule_chembl_id"])
        
        ### Unique triplets per molecule
        act_df = act_df.drop_duplicates(
            subset = ["molecule_chembl_id","target_chembl_id","target_organism","target_pref_name"]
        ).sort_values(
            by = ["molecule_chembl_id","target_chembl_id","target_organism","target_pref_name"],
            kind = "mergesort"
        )

        agg = (
            act_df.groupby("molecule_chembl_id", as_index = False)
                .apply(lambda g: pd.Series({
                    "promiscuity": len(g),
                    "target_chembl_id": g["target_chembl_id"].tolist(),
                    "target_organism": g["target_organism"].tolist(),
                    "target_pref_name": g["target_pref_name"].tolist()
                }))
                .reset_index(drop = True)
        )
        
        ### Merge to keep the original row count
        out = out.merge(agg, on = "molecule_chembl_id", how = "left")
    
    else:
        out["promiscuity"] = 0
        out["target_chembl_id"] = [[] for _ in range(len(out))]
        out["target_organism"] = [[] for _ in range(len(out))]
        out["target_pref_name"] = [[] for _ in range(len(out))]
    
    ### Cleaning the final DataFrame
    out["promiscuity"] = out["promiscuity"].fillna(0).astype(int)
    max_p = out["promiscuity"].max()
    out["promiscuity_index"] = (out["promiscuity"] / max_p) if max_p > 0 else 0.0
        
    for col in ["target_chembl_id", "target_organism", "target_pref_name"]:
        out[col] = out[col].apply(lambda v: v if isinstance(v, list) else ([] if pd.isna(v) else [v]))
        
    return out
    
def query_dataframe(
    df: pd.DataFrame,
    smiles_col: str = "sugar_removed_curated_smiles",
    n_jobs: int = -1,
    batch_size: int = 200
    ) -> pd.DataFrame:
    
    """
    Convenience wrapper around `query_bioactivity_table`.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing at least the SMILES column.
    smiles_col : str, default "sugar_removed_curated_smiles"
        Column name with SMILES strings.
    n_jobs : int, default -1
        Joblib parallelism for SMILES -> InChIKey.
    batch_size : int, default 200
        Batch size for ChEMBL API "__in" queries.

    Returns
    -------
    pd.DataFrame
        Output DataFrame with the fields described in `query_bioactivity_table`.
    """
    
    return query_bioactivity_table(df, smiles_col=smiles_col, n_jobs=n_jobs, batch_size=batch_size)

def get_cid(smiles):
    try:
        smiles_encoded = urllib.parse.quote(smiles)
        url_cid = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{smiles_encoded}/cids/JSON"
        r = requests.get(url_cid)
        r.raise_for_status()
        data = r.json()
        cids = data.get("IdentifierList", {}).get("CID", [])
        if cids:
            return cids[0]
        else:
            print(f"No CID found for SMILES: {smiles}")
            return None
    except requests.exceptions.RequestException as e:
        print(f"Error getting CID for SMILES {smiles}: {e}")
        return None
    
def get_activity_for_cid(cid):
    url_summary = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/assaysummary/JSON"
    try:
        r = requests.get(url_summary)
        r.raise_for_status()
        data = r.json()

        rows = data.get("Table", {}).get("Row", [])
        if not rows:
            print(f"No assay summary found for CID: {cid}")
            return pd.DataFrame()

        results = []
        for row in rows:
            cells = row.get("Cell", [])
            if len(cells) >= 11:
                results.append({
                    "CID": cid,
                    "AID": cells[0],
                    "Assay_Name": cells[9],
                    "Assay_Type": cells[10],
                    "Activity_Outcome": cells[4],
                    "Description": cells[2]
                })
        return pd.DataFrame(results)

    except requests.exceptions.RequestException as e:
        print(f"Error getting assay summary for CID {cid}: {e}")
        return pd.DataFrame()


def get_activity_from_list(smiles_list):
    all_results = []
    for i, smi in enumerate(smiles_list):
        print(f"Processing SMILES {i + 1}/{len(smiles_list)}: {smi}")

        cid = get_cid(smi)

        if cid:
            df = get_activity_for_cid(cid)
            if not df.empty:
                df['SMILES'] = smi
                all_results.append(df)
        time.sleep(0.5)


    if all_results:
        final = pd.concat(all_results, ignore_index=True)
        final.to_csv("Activity.csv", index = False)
        print(final)
        return final
    else:
        return pd.DataFrame()

get_activity_from_list(smiles)