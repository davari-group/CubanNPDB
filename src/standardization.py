"""
standardization.py

This module defines functions for the molecular standardization pipeline used 
in preprocessing chemical structures for downstream tasks.

Author: Juan F. Avellaneda-Tamayo
PhD Student, UNAM, IPB-Halle.
"""

### Library imports
import pandas as pd
from joblib import Parallel, delayed
from rdkit import Chem
from rdkit.Chem import (
    AllChem, Descriptors, MACCSkeys, MolStandardize, rdFingerprintGenerator, 
    rdmolops, Recap, PandasTools, rdMolDescriptors, Lipinski
    )
from rdkit.Chem.Draw import IPythonConsole
from rdkit.Chem.rdmolops import GetFormalCharge, RemoveStereochemistry
from rdkit.Chem.Scaffolds import MurckoScaffold

from molvs.charge import Reionizer, Uncharger
from molvs.fragment import LargestFragmentChooser
from molvs.standardize import Standardizer
from molvs.tautomer import TautomerCanonicalizer
from molecular_rectifier import Rectifier

import subprocess
import shutil
import platform
from pathlib import Path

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

### Sugar Removal Utility (SRU) parameters and function

# Type of sugar moieties to remove:
# 1 = circular
# 2 = linear
# 3 = circular AND linear
SRU_TYPE = 3

# Detect circular sugars only when connected through an O-glycosidic bond
DETECT_CIRC_SUG_ONLY_WITH_GLY_BOND = False

# Remove only terminal sugars
REMOVE_ONLY_TERMINAL_SUGARS = True

# Preservation mode:
# 0 = preserve all disconnected structures
# 1 = judge by heavy atoms
# 2 = judge by molecular weight
PRESERVATION_MODE = 1

# Minimum number of heavy atoms required to preserve a disconnected fragment
PRESERVATION_THRESHOLD = 5

# Require a sufficient number of exocyclic oxygen atoms for circular sugars
DETECT_CIRC_SUG_WITH_ENOUGH_EXOCYCLIC_OXYGEN = True

# Minimum exocyclic-O / ring-atom ratio
EXOCYCLIC_OXYGEN_RATIO = 0.4

# Do not detect linear sugars embedded in rings
DETECT_LINEAR_SUGARS_IN_RINGS = False

# Linear sugar candidate size: 4–7 carbon atoms
LINEAR_SUGAR_MIN_SIZE = 4
LINEAR_SUGAR_MAX_SIZE = 7

# Do not detect acidic linear sugars
DETECT_LINEAR_ACIDIC_SUGARS = False

# Do not detect spiro rings as circular sugars
DETECT_SPIRO_RINGS_AS_CIRCULAR_SUGARS = False

# Do not detect circular sugar-like structures containing keto groups
DETECT_CIRCULAR_SUGARS_WITH_KETO_GROUPS = False

def deglycosilate(input_file, sru_jar):
    """
    Remove sugar submoieties from a molecular dataset using the
    Sugar Removal Utility (SRU).

    Parameters
    ----------
    input_file : str or pathlib.Path
        Path to the input CSV file. The filename should follow the
        convention '<databasename>_tosru.csv'.

    sru_jar : str or pathlib.Path
        Path to the SugarRemovalUtility JAR file.

    Returns
    -------
    tuple[pathlib.Path, pathlib.Path]
        Paths to the renamed deglycosylation results file and SRU log file.

    Notes
    -----
    SRU generates generic output files named:
        - deglycosylation_results.txt
        - Log.txt

    These files are automatically renamed using the database name
    extracted from the input filename.
    """

    # Convert paths to Path objects
    input_file = Path(input_file)
    sru_jar = Path(sru_jar)

    # Check input files
    if not input_file.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_file}"
        )

    if not sru_jar.exists():
        raise FileNotFoundError(
            f"SRU JAR file not found: {sru_jar}"
        )

    # Determine database name

    database_name = input_file.stem

    if database_name.endswith("_tosru"):
        database_name = database_name[:-6]
    else:
        raise ValueError(
            f"Input filename '{input_file.name}' does not follow "
            "the expected '<databasename>_tosru.csv' convention."
        )

    # Define SRU output files

    output_directory = input_file.parent

    generic_results = output_directory / "deglycosylation_results.txt"
    generic_log = output_directory / "Log.txt"

    final_results = (
        output_directory /
        f"{database_name}_deglycosylation_results.txt"
    )

    final_log = (
        output_directory /
        f"{database_name}_Log.txt"
    )

    # Remove previous generic output files if they exist.
    # This prevents old results from being mistaken for the current run.
    if generic_results.exists():
        generic_results.unlink()

    if generic_log.exists():
        generic_log.unlink()

    # Remove previous database-specific output files if they exist.
    if final_results.exists():
        final_results.unlink()

    if final_log.exists():
        final_log.unlink()

    # Construct SRU command

    command = [
        "java",
        "-jar",
        str(sru_jar),

        "-i",
        str(input_file),

        "-t",
        str(SRU_TYPE),

        "-glyBond",
        str(DETECT_CIRC_SUG_ONLY_WITH_GLY_BOND).lower(),

        "-remTerm",
        str(REMOVE_ONLY_TERMINAL_SUGARS).lower(),

        "-presMode",
        str(PRESERVATION_MODE),

        "-presThres",
        str(PRESERVATION_THRESHOLD),

        "-oxyAtoms",
        str(DETECT_CIRC_SUG_WITH_ENOUGH_EXOCYCLIC_OXYGEN).lower(),

        "-oxyAtomsThres",
        str(EXOCYCLIC_OXYGEN_RATIO),

        "-linSugInRings",
        str(DETECT_LINEAR_SUGARS_IN_RINGS).lower(),

        "-linSugMinSize",
        str(LINEAR_SUGAR_MIN_SIZE),

        "-linSugMaxSize",
        str(LINEAR_SUGAR_MAX_SIZE),

        "-linAcSug",
        str(DETECT_LINEAR_ACIDIC_SUGARS).lower(),

        "-circSugSpiro",
        str(DETECT_SPIRO_RINGS_AS_CIRCULAR_SUGARS).lower(),

        "-circSugKetoGroups",
        str(DETECT_CIRCULAR_SUGARS_WITH_KETO_GROUPS).lower(),
    ]

    # Execute SRU

    print(f"Processing: {input_file.name}")

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False
    )

    # Print SRU output for traceability
    if result.stdout:
        print(result.stdout)

    if result.stderr:
        print(result.stderr)

    # Check whether SRU executed successfully
    if result.returncode != 0:
        raise RuntimeError(
            f"SRU failed for {input_file.name} "
            f"(return code {result.returncode})"
        )

    # Check that SRU generated the expected files

    if not generic_results.exists():
        raise FileNotFoundError(
            f"SRU completed but the expected results file was not found: "
            f"{generic_results}"
        )

    if not generic_log.exists():
        raise FileNotFoundError(
            f"SRU completed but the expected log file was not found: "
            f"{generic_log}"
        )

    # Rename SRU output files

    generic_results.rename(final_results)
    generic_log.rename(final_log)

    print(f"Results: {final_results.name}")
    print(f"Log:     {final_log.name}")
    print(f"Finished: {input_file.name}\n")

    return final_results, final_log

### Compounds Processing Function Definition

# Acidic and basic atom definitions

# These rules are intended to provide a medicinal-chemistry-oriented
# classification of atoms that can participate in proton donation
# (acidic atoms) or proton acceptance (basic atoms).
#
# The implementation counts the chemically relevant atom itself rather
# than all atoms participating in the SMARTS match.

ACIDIC_ATOM_SMARTS = [
    # Carboxylic acids
    "[O;H1][C;X3](=O)", # [CX3](=O)[OX1H0-,OX2H1]

    # Phenols
    "[O;H1][c]",
    
    # Enols
    "[O;H1][C;X3]=[C]",

    # Sulfonic acids
    "[O;H1][S;X4](=O)(=O)",
    
    # Sulfinic acids
    "[O;H1][S;X3](=O)",

    # Phosphoric / phosphonic acid-like groups
    "[O;H1]P(=O)",
]

BASIC_ATOM_SMARTS = [
    # Amines
    "[N;H0,H1,H2,H3;!$(N-C=O);!$(N-S=O)]", 


    # Pyridine-like aromatic nitrogens
    "[n;+0]",

    # Imine-like nitrogen
    "[N;H0;+0]=[*]",

    # Amidines / guanidines
    "[N;H0,H1;+0]C(=[N;H0,H1;+0])",

    # Basic heteroatoms in common heterocycles
    "[nH0;+0]",
]

ACIDIC_PATTERNS = [
    Chem.MolFromSmarts(pattern)
    for pattern in ACIDIC_ATOM_SMARTS
]

BASIC_PATTERNS = [
    Chem.MolFromSmarts(pattern)
    for pattern in BASIC_ATOM_SMARTS
]

def count_acidic_atoms(mol):
    """
    Count atoms classified as acidic using the project-defined
    medicinal-chemistry SMARTS rules.
    """

    acidic_count = 0

    for pattern in ACIDIC_PATTERNS:
        acidic_count += len(mol.GetSubstructMatch(pattern))

    return acidic_count

def count_basic_atoms(mol):
    """
    Count atoms classified as basic using the project-defined
    medicinal-chemistry SMARTS rules.
    """

    basic_count = 0

    for pattern in BASIC_PATTERNS:
        basic_count += len(mol.GetSubstructMatch(pattern))

    return basic_count

def count_rotatable_bonds(mol):
    """
    Count rotatable bonds according to the following criteria:

    - single bond
    - not in a ring
    - both atoms have at least two heavy-atom neighbors

    Returns
    -------
    int
        Number of rotatable bonds.
    """

    rotatable_bonds = 0

    for bond in mol.GetBonds():

        # Single bonds only
        if bond.GetBondType() != Chem.BondType.SINGLE:
            continue

        # Exclude ring bonds
        if bond.IsInRing():
            continue

        atom1 = bond.GetBeginAtom()
        atom2 = bond.GetEndAtom()

        # Count heavy-atom neighbors
        heavy_neighbors_1 = sum(
            1 for neighbor in atom1.GetNeighbors()
            if neighbor.GetAtomicNum() > 1
        )

        heavy_neighbors_2 = sum(
            1 for neighbor in atom2.GetNeighbors()
            if neighbor.GetAtomicNum() > 1
        )

        # Both atoms must have at least two heavy-atom neighbors
        if heavy_neighbors_1 >= 2 and heavy_neighbors_2 >= 2:
            rotatable_bonds += 1

    return rotatable_bonds

def fraction_rotatable_bonds(mol, count_rotatable_bonds=None):
    """
    Calculate the fraction of rotatable bonds according to the
    MOE b_rotR definition:

        rotatable bonds / heavy-heavy bonds
    """

    if count_rotatable_bonds is None:
        count_rotatable_bonds = count_rotatable_bonds(mol)

    heavy_heavy_bonds = sum(
        1 for bond in mol.GetBonds()
        if (
            bond.GetBeginAtom().GetAtomicNum() > 1
            and bond.GetEndAtom().GetAtomicNum() > 1
        )
    )

    if heavy_heavy_bonds == 0:
        return 0.0

    return count_rotatable_bonds / heavy_heavy_bonds

def count_chiral_centers(mol):
    """
    Count tetrahedral stereogenic centers, including centers whose
    stereochemistry is not explicitly assigned.
    """

    centers = Chem.FindMolChiralCenters(
        mol,
        includeUnassigned=True,
        includeCIP=False
    )

    return len(centers)

def process_molecule_row(row, smiles_col = "deglycosylatedmoleculesmiles"):
    """
    Process a molecular entry by performing structure standardization,
    calculating molecular descriptors, and generating molecular
    scaffolds.
    
    Parameters:
    
    row : pd.Series
        DataFrame row containing a SMILES representation.

    smiles_col : str, default="deglycosylatedmoleculesmiles"
        Column containing the input SMILES.

    Returns:
    
    dict
        Original row information together with standardized SMILES,
        molecular descriptors, scaffolds, and processing status.
    """
    
    smiles = row[smiles_col]
    result = row.to_dict() # Start with the original row data
    
    try:
        # SMILES parsing and initial sanitization
        mol = Chem.MolFromSmiles(smiles, sanitize = True)
        
        if mol is None:
            result.update({"error": "ParsingError"})
            return result
        
        # Structure rectification and sanitization        
        rectified = Rectifier(
            mol,
            valence_correction = "charge"
            )
        
        rectified.fix_issues()
        mol = rectified.mol
        
        Chem.SanitizeMol(
            mol,
            sanitizeOps = Chem.SanitizeFlags.SANITIZE_ALL
            )
        
        mol = Chem.RemoveHs(mol)
        mol = Chem.MolStandardize.rdMolStandardize.DisconnectOrganometallics(mol)
        mol = Chem.MolStandardize.rdMolStandardize.Normalize(mol)
        
        mol = LFC(mol)
        mol = UC(mol)
        mol = RI(mol)
        
        # Chemical composition validation
        validation_error = _verify_organic_and_elements(mol)
        
        if validation_error:
            result.update({"error": validation_error})
            return result
        
        # Molecular descriptor calculation
        rotatable_bonds = count_rotatable_bonds(mol)
        
        descriptors = {
            # Hydrogen bonding
            "Hydrogen bond acceptors": Descriptors.NumHAcceptors(mol),
            "Hydrogen bond donors": Descriptors.NumHDonors(mol),
            
            # Physicochemical properties
            "Log P_O/W": Descriptors.MolLogP(mol),
            "TPSA (Å^2)": Descriptors.TPSA(mol),
            "Molecular weight (g/mol)": Descriptors.MolWt(mol),
            
            # Composition counts
            "Fraction of sp3 carbon atoms": Descriptors.FractionCSP3(mol),
            "Rotatable bonds": rotatable_bonds,
            "Fraction of rotatable bonds": fraction_rotatable_bonds(mol, rotatable_bonds),
            "Heavy atoms": Descriptors.HeavyAtomCount(mol),
            "Carbon atoms": sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 6),
            "Nitrogen atoms": sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 7),
            "Oxygen atoms": sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 8),
            "Fluorine atoms": sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 9),
            "Chlorine atoms": sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 17),
            "Bromine atoms": sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 35),
            "Iodine atoms": sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 53),
            "Halogen atoms": sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() in {9, 17, 35, 53}),

            "Heteroatoms": Descriptors.NumHeteroatoms(mol),
            "Acidic atoms": count_acidic_atoms(mol),
            "Basic atoms": count_basic_atoms(mol),
            "Chiral centers": count_chiral_centers(mol),
            "Aromatic atoms": sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic()),
            
            # Cyclic substructure counts
            "Ring structures": Descriptors.RingCount(mol),
            "Alicyclic carbon rings": Descriptors.NumAliphaticCarbocycles(mol),
            "Aliphatic heterocycles": Descriptors.NumAliphaticHeterocycles(mol),
            "Aromatic carbon rings": Descriptors.NumAromaticCarbocycles(mol),
            "Aromatic heterocycles": Descriptors.NumAromaticHeterocycles(mol),
            "Aliphatic rings": Descriptors.NumAliphaticRings(mol),
            "Aromatic rings": Descriptors.NumAromaticRings(mol)
        }
        
        # Standardized SMILES, stereochemistry, and scaffold generation
        curated_smiles = Chem.MolToSmiles(mol, canonical = True)
        Chem.RemoveStereochemistry(mol)
        nochiral_curated_smiles = Chem.MolToSmiles(mol, canonical = True)
        
        # Scaffold calculation
        scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol = mol)
        generic_scaffold = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold_mol), canonical = True)
        scaffold = Chem.MolToSmiles(scaffold_mol, canonical = True)
        
        # Update result dictionary with processed information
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
    Apply molecular processing in parallel.

    Parameters

    df : pd.DataFrame
        Input molecular dataset.

    n_jobs : int, default=-1
        Number of parallel jobs. -1 uses all available CPU cores.

    Returns

    pd.DataFrame
        Processed molecular dataset.
    """
    results = Parallel(n_jobs = n_jobs)(
        delayed(process_molecule_row)(row) for _, row in df.iterrows()
        )
    
    return pd.DataFrame(results)