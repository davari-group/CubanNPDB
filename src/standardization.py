"""
standardization.py

This module defines functions for the molecular standardization pipeline used 
in preprocessing chemical structures for downstream tasks.

Author: Juan F. Avellaneda-Tamayo
PhD Student, IPB-Halle, UNAM.
"""

### Library imports
import pandas as pd
from joblib import Parallel, delayed
from rdkit import Chem
from rdkit.Chem import (
    AllChem, Descriptors, MACCSkeys, MolStandardize, rdFingerprintGenerator, 
    rdmolops, Recap, PandasTools
    )
from rdkit.Chem.Draw import IPythonConsole
from rdkit.Chem.rdmolops import GetFormalCharge, RemoveStereochemistry
from rdkit.Chem.Scaffolds import MurckoScaffold

from molvs.charge import Reionizer, Uncharger
from molvs.fragment import LargestFragmentChooser
from molvs.standardize import Standardizer
from molvs.tautomer import TautomerCanonicalizer
from molecular_rectifier import Rectifier

### Standardization and cleaning tools initialization
STD = Standardizer()  # Standardized SMILES notation
LFC = LargestFragmentChooser()  # Select largest fragment in case of salts
UC = Uncharger()  # Neutralize molecule by adding/removing hydrogens
RI = Reionizer()  # Ionize the strongest acid first
TC = TautomerCanonicalizer()  # Generate canonical tautomer

### Verify organic character
def _verify_organic_and_elements(mol):
    """
    Checks if the molecule has only allowed elements and at least one carbon atom.
    """
    allowed_elements = {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Se", "Br", "I"}
    atom_symbols = {atom.GetSymbol() for atom in mol.GetAtoms()}
    if not atom_symbols <= allowed_elements:
        return "DisallowedElements"
    if sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() == "C") < 1:
        return "NotOrganic"
    return None

def preprocess_molecule_row(row, smiles_col = "smiles"):
    """
    Standardizes and cleans a molecular entry from a DataFrame row.
    
    Parameters:
    row (pd.Series): Row from a DataFrame containing a SMILES string.
    smiles_col (str): Column name containing SMILES.

    Returns:
    dict: Row dictionary with curated SMILES and error status.
    """
    
    smiles = row[smiles_col]
    result = row.to_dict()
    
    try:
        mol = Chem.MolFromSmiles(smiles, sanitize = True)
        if mol is None:
            result.update({"error": "ParsingError"})
            return result
        
        # Rectify valence issues and sanitize
        rectified = Rectifier(mol, valence_correction = "charge")
        rectified.fix_issues()
        mol = rectified.mol
        
        Chem.SanitizeMol(mol, sanitizeOps = Chem.SanitizeFlags.SANITIZE_ALL)
        mol = Chem.RemoveHs(mol)
        mol = Chem.MolStandardize.rdMolStandardize.DisconnectOrganometallics(mol)
        mol = Chem.MolStandardize.rdMolStandardize.Normalize(mol)
        
        mol = LFC(mol)
        mol = UC(mol)
        mol = RI(mol)
        
        # Validate elements and organic character
        validation_error = _verify_organic_and_elements(mol)
        if validation_error:
            result.update({"error": validation_error})
            return result
        
        curated_smiles = Chem.MolToSmiles(mol, canonical = True)
        Chem.RemoveStereochemistry(mol)
        nochiral_curated_smiles = Chem.MolToSmiles(mol, canonical = True)
        
        result.update({
            "curated_smiles": curated_smiles,
            "nochiral_curated_smiles": nochiral_curated_smiles,
            "error": None,
        })
        
    except Exception as e:
        result.update({"error": str(e)})
        
    return result

### Preprocessing function parallelization
def preprocess_dataframe(df, n_jobs = -1):
    """
    Applies molecular preprocessing to an entire DataFrame in parallel.

    Parameters:
    df (pd.DataFrame): DataFrame with molecules.
    n_jobs (int): Number of parallel jobs.

    Returns:
    pd.DataFrame: Processed DataFrame.
    """
    
    results = Parallel(n_jobs = n_jobs)(
        delayed(preprocess_molecule_row)(row) for _, row in df.iterrows()
        )
    
    return pd.DataFrame(results)

### SMILES processing function definition
def process_molecule_row(row, smiles_col = "deglycosylatedmoleculesmiles"):
    """
    Processes a molecular entry, calculates descriptors and scaffolds.

    Parameters:
    row (pd.Series): Row from a DataFrame with a SMILES column.
    smiles_col (str): Column name for SMILES input.

    Returns:
    dict: Molecular descriptors, scaffolds, and standardized SMILES.
    """
    
    smiles = row[smiles_col]
    result = row.to_dict() # Start with the original row data
    
    try:
        mol = Chem.MolFromSmiles(smiles, sanitize = True)
        if mol is None:
            result.update({"error": "ParsingError"}) # RDKit could not parse SMILES
            return result
        
        rectified = Rectifier(mol, valence_correction = "charge")
        rectified.fix_issues()
        mol = rectified.mol
        
        Chem.SanitizeMol(mol, sanitizeOps = Chem.SanitizeFlags.SANITIZE_ALL)
        mol = Chem.RemoveHs(mol)
        mol = Chem.MolStandardize.rdMolStandardize.DisconnectOrganometallics(mol)
        mol = Chem.MolStandardize.rdMolStandardize.Normalize(mol)
        
        mol = LFC(mol)
        mol = UC(mol)
        mol = RI(mol)
        
        validation_error = _verify_organic_and_elements(mol)
        if validation_error:
            result.update({"error": validation_error})
            return result
        
        
        # Molecular descriptors calculation
        descriptors = {
            "HBA": Descriptors.NumHAcceptors(mol),
            "HBD": Descriptors.NumHDonors(mol),
            "LOGP": Descriptors.MolLogP(mol),
            "TPSA": Descriptors.TPSA(mol),
            "MW": Descriptors.MolWt(mol),
            "CSP3": Descriptors.FractionCSP3(mol),
            "ROTBONDS": Descriptors.NumRotatableBonds(mol),
            "HEAVY": Descriptors.HeavyAtomCount(mol),
            "CARBON": sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() == "C"),
            "HETATOMS": Descriptors.NumHeteroatoms(mol),
            "RING": Descriptors.RingCount(mol),
            "CARBOALICYCLIC": Descriptors.NumAliphaticCarbocycles(mol),
            "HETEROALICYCLIC": Descriptors.NumAliphaticHeterocycles(mol),
            "CARBOAROMATIC": Descriptors.NumAromaticCarbocycles(mol),
            "HETEROAROMATIC": Descriptors.NumAromaticHeterocycles(mol),
            "ALIPHATIC": Descriptors.NumAliphaticRings(mol),
            "AROMATIC": Descriptors.NumAromaticRings(mol)
        }
        
        curated_smiles = Chem.MolToSmiles(mol, canonical = True)
        Chem.RemoveStereochemistry(mol)
        nochiral_curated_smiles = Chem.MolToSmiles(mol, canonical = True)
        scaffold = MurckoScaffold.GetScaffoldForMol(mol = mol)
        generic_scaffold = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold), canonical = True)
        scaffold = Chem.MolToSmiles(scaffold, canonical = True)
        
        result.update({
            "sugar_removed_curated_smiles": curated_smiles,
            "sugar_removed_nochiral_curated_smiles": nochiral_curated_smiles,
            "error": None,
            "scaffold": scaffold,
            "generic_scaffold": generic_scaffold,
            **descriptors
        })
        
    except Exception as e:
        result.update({"error": str(e)})
        
    return result

### Processing function parallelization
def process_dataframe(df, n_jobs = -1):
    """
    Applies molecular processing (descriptors, scaffolds) in parallel.

    Parameters:
    df (pd.DataFrame): DataFrame with SMILES.
    n_jobs (int): Number of parallel jobs.

    Returns:
    pd.DataFrame: DataFrame with descriptors and scaffold info.
    """
    results = Parallel(n_jobs = n_jobs)(
        delayed(process_molecule_row)(row) for _, row in df.iterrows()
        )
    
    return pd.DataFrame(results)