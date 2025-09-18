"""
bioactivity_retrieval.py

This module defines functions for the bioactivity retrieval using
the ChEMBL API.

Author: Juan F. Avellaneda-Tamayo
PhD Student, IPB-Halle, UNAM.
"""

### Library imports
from chembl_webresource_client.new_client import new_client
from chembl_webresource_client.utils import utils
from joblib import Parallel, delayed
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display, SVG, HTML
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem import inchi
import json

molecule_client = new_client.molecule
activity_client = new_client.activity

def _smiles_to_inchikey(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return inchi.MolToInchiKey(mol)

def query_bioactivity_table(df, smiles_col = "sugar_removed_curated_smiles", n_jobs = -1, batch_size = 200):
    tmp = df[[smiles_col]].copy()
    tmp["__row_ix__"] = np.arange(len(tmp))
    tmp["standard_inchi_key"] = Parallel(n_jobs = n_jobs, backend = "threading")(
        delayed(_smiles_to_inchikey)(s) for s in tmp[smiles_col].astype(str).tolist()
    )
    tmp = tmp.dropna(subset=["standard_inchi_key"])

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
        chembl_df["standard_inchi_key"] = chembl_df["molecule_structures"].apply(
            lambda d: (d or {}).get("standard_inchi_key") if isinstance(d, dict) else None
        )
        
        chembl_df = chembl_df[["standard_inchi_key", "molecule_chembl_id", "indication_class"]]
        chembl_df = chembl_df.dropna(subset = ["standard_inchi_key"])
        

    out = df.copy()
    out = out.merge(
        tmp[["__row_ix__", "standard_inchi_key"]],
        left_index = True, right_on = "__row_ix__", how = "left"
    ).drop(columns = ["__row_ix__"])

    out = out.merge(chembl_df, on = "standard_inchi_key", how = "left")

    split = out["indication_class"].fillna("").astype(str).str.split(";", expand = True)
    max_cols = split.shape[1]
    split.columns = [f"indication_class_{i + 1}" for i in range(max_cols)]
    out = pd.concat([out.drop(columns = ["indication_class"]), split.replace("", np.nan)], axis = 1)
    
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
            
            act_df = act_df.drop_duplicates(
                subset = ["molecule_chembl_id","target_chembl_id","target_organism","target_pref_name"]
            )
            
            act_df = act_df.sort_values(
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
                        
            out = out.merge(agg, on = "molecule_chembl_id", how = "left")
        
        else:
            out["promiscuity"] = 0
            out["target_chembl_id"] = [[] for _ in range(len(out))]
            out["target_organism"] = [[] for _ in range(len(out))]
            out["target_pref_name"] = [[] for _ in range(len(out))]
            
        out["promiscuity"] = out["promiscuity"].fillna(0).astype(int)
        
        if out["promiscuity"].max() > 0:
            out["promiscuity_index"] = out["promiscuity"] / out["promiscuity"].max()
        
        else:
            out["promiscuity_index"] = 0.0
        
        for col in ["target_chembl_id", "target_organism", "target_pref_name"]:
            out[col] = out[col].apply(lambda v: v if isinstance(v, list) else ([] if pd.isna(v) else [v]))
            
        return out
    
def query_dataframe(df, smiles_col="sugar_removed_curated_smiles", n_jobs=-1, batch_size=200):
    return query_bioactivity_table(df, smiles_col=smiles_col, n_jobs=n_jobs, batch_size=batch_size)