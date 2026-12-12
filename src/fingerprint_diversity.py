"""Fingerprint-based intradatabase diversity of Cuban-NPDB and reference collections.

Distinct sugar-processed molecules are represented by MACCS (167 bits),
chirality-aware ECFP4/ECFP6 (2048 bits), and MAP4C (2048 MinHash values).
Uniform sampling of unordered molecule pairs estimates within-collection
similarity distributions. MAP4C CIP failures are recorded and excluded
consistently across representations. Distributional comparisons are descriptive.

Intermediate structures, fingerprints, pairs and provenance: processed_data/.
Final statistics, Supporting Information and figures: results/diversity_analysis/.
"""
from __future__ import annotations

import base64
from contextlib import nullcontext
from datetime import datetime, timezone
from functools import lru_cache
from itertools import combinations
from importlib.metadata import version as installed_version, PackageNotFoundError
import hashlib
import json
from pathlib import Path
import platform
import warnings

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from joblib import Parallel, delayed
from scipy.stats import rankdata, wasserstein_distance
from rdkit import Chem, rdBase
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

# Fingerprint encoders and similarity metrics

FP_ORDER = ("MACCS", "ECFP4", "ECFP6", "MAP4C")
FP_BITS = {"MACCS": 167, "ECFP4": 2048, "ECFP6": 2048}

@lru_cache(maxsize=8)
def morgan_generator(radius: int, n_bits: int = 2048):
    """Reuse RDKit generators rather than constructing them for every molecule."""
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits, includeChirality=True)

def map4c_encode(mol, n_permutations: int = 2048) -> np.ndarray:
    """Return an integer MAP4C signature from the original `mapchiral` implementation.

    MAP4C integer hashes are not interchangeable with binary fingerprints.
    """
    try:
        from mapchiral.mapchiral import encode
    except ImportError as exc:
        raise ImportError("MAP4C requires the 'mapchiral' package. Install it with 'pip install mapchiral'.") from exc
    raw = np.asarray(encode(mol, max_radius=2, n_permutations=n_permutations, mapping=False))
    if raw.ndim != 1 or raw.size != n_permutations:
        raise ValueError(f"Unexpected MAP4C signature shape {raw.shape}; expected ({n_permutations},)")
    if not np.issubdtype(raw.dtype, np.integer):
        raise TypeError(f"MAP4C signature must contain integer MinHash values; found {raw.dtype}")
    if np.any(raw < 0) or np.any(raw.astype(np.uint64) > np.iinfo(np.uint32).max):
        raise ValueError("MAP4C contains hashes outside uint32 range. Review mapchiral version before proceeding.")
    return raw.astype('<u4', copy=False)

def binary_bits(mol, fingerprint: str) -> str:
    """Encode one molecule as a reproducible RDKit ASCII bit string."""
    if fingerprint == "MACCS":
        return MACCSkeys.GenMACCSKeys(mol).ToBitString()
    if fingerprint == "ECFP4":
        return morgan_generator(2).GetFingerprint(mol).ToBitString()
    if fingerprint == "ECFP6":
        return morgan_generator(3).GetFingerprint(mol).ToBitString()
    raise ValueError(f"Unknown binary fingerprint: {fingerprint}")

def pack_bitstring(bits: str) -> np.ndarray:
    """Pack a 0/1 ASCII bitstring into uint8 bytes (left-pad is not applied)."""
    arr = np.frombuffer(bits.encode('ascii'), dtype=np.uint8) - np.uint8(48)
    if not np.isin(arr, (0, 1)).all():
        raise ValueError('Binary fingerprint contains characters other than 0 and 1')
    return np.packbits(arr, bitorder='big')

def unpack_bitstring(packed, n_bits: int) -> str:
    """Restore a fixed-length bitstring from its packed representation."""
    bits = np.unpackbits(np.asarray(packed, dtype=np.uint8), bitorder='big')[:n_bits]
    return ''.join(bits.astype(str))

def signature_to_base64(signature) -> str:
    """CSV-safe, lossless representation of little-endian uint32 MAP4C hashes."""
    return base64.b64encode(np.asarray(signature, dtype='<u4').tobytes(order='C')).decode('ascii')

def signature_from_base64(value: str, n_permutations: int = 2048) -> np.ndarray:
    """Restore the MAP4C signature saved in the compressed CSV."""
    raw = base64.b64decode(value, validate=True)
    arr = np.frombuffer(raw, dtype='<u4')
    if len(arr) != n_permutations:
        raise ValueError(f"Encoded MAP4C length {len(arr)} does not match {n_permutations}")
    return arr

def is_cip_complexity_error(exc: BaseException) -> bool:
    """Recognize RDKit CIP digraph overflow without suppressing other bugs.

    The recorded error `Digraph generation failed: more than 100000nodes
    found` originates from rdCIPLabeler.AssignCIPLabels(mol) inside mapchiral.
    This exception reflects the stereochemical graph-complexity limit.
    """
    msg = str(exc).lower()
    return (('digraph generation failed' in msg and 'nodes' in msg) or
            'max iterations exceeded in cip label' in msg)

def fingerprint_record(smiles: str, n_permutations: int = 2048) -> tuple[dict, dict]:
    """Compute all four representations for one canonical, sugar-removed SMILES.

    Return serialized fields and packed arrays for a single structure.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse sugar-removed SMILES: {smiles!r}")
    strings = {fp: binary_bits(mol, fp) for fp in ('MACCS', 'ECFP4', 'ECFP6')}
    # Some unusually symmetric/complex structures trigger RDKit's CIP digraph
    # safety limit inside mapchiral. Only that recognized failure is recoverable.
    # All other MAP4C errors are raised for investigation, never masked.
    signature, failure = None, ''
    try:
        signature = map4c_encode(mol, n_permutations)
    except RuntimeError as exc:
        msg = str(exc)
        if is_cip_complexity_error(exc):
            failure = f'{type(exc).__name__}: {msg}'
        else:
            raise
    fields = {'maccs': strings['MACCS'], 'ecfp4': strings['ECFP4'], 'ecfp6': strings['ECFP6'],
              'map4c_b64_u32': signature_to_base64(signature) if signature is not None else '',
              'map4c_status': 'ok' if signature is not None else 'cip_complexity_failure',
              'map4c_error': failure}
    arrays = {fp: pack_bitstring(strings[fp]) for fp in ('MACCS', 'ECFP4', 'ECFP6')}
    arrays['MAP4C'] = signature
    return fields, arrays

def tanimoto_from_packed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorized exact binary Tanimoto for equally shaped uint8 packed rows.

    For two zero-only bitvectors, follow RDKit's conventional similarity of 1.
    """
    x, y = np.asarray(a, dtype=np.uint8), np.asarray(b, dtype=np.uint8)
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError(f"Both inputs must be equal-size 2D matrices: {x.shape}, {y.shape}")
    common = POPCOUNT[np.bitwise_and(x, y)].sum(axis=1, dtype=np.int32)
    union = POPCOUNT[np.bitwise_or(x, y)].sum(axis=1, dtype=np.int32)
    return np.divide(common, union, out=np.ones(len(common), dtype=np.float64), where=union != 0)

def map4c_jaccard_estimate(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """MinHash estimate of Jaccard = fraction of corresponding equal signature hashes."""
    x, y = np.asarray(a), np.asarray(b)
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError(f"Both inputs must be equal-size 2D matrices: {x.shape}, {y.shape}")
    return np.mean(x == y, axis=1)

POPCOUNT = np.array([int(i).bit_count() for i in range(256)], dtype=np.uint8)

DB_ORDER = ('Cuban-NPDB', 'FDA-approved drugs', 'LANaPDB', 'COCONUT')
DB_SLUGS = {'Cuban-NPDB': 'cubannpdb', 'FDA-approved drugs': 'fda', 'LANaPDB': 'lanapdb', 'COCONUT': 'coconut'}
INPUT_FILES = {database: f'{DB_SLUGS[database]}_curated.csv' for database in DB_ORDER}
SMILES_COL = 'sugar_removed_curated_smiles'
try:
    from descriptor_analysis import PALETTE_DB
except ImportError:
    PALETTE_DB = {'Cuban-NPDB': '#ffbd3a', 'FDA-approved drugs': '#023743FF',
                  'LANaPDB': '#72874EFF', 'COCONUT': '#476F84FF'}

def json_write(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False, default=json_convert)

def json_convert(obj):
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, (np.floating,)): return float(obj)
    if isinstance(obj, Path): return str(obj)
    raise TypeError(f'{type(obj).__name__} cannot be serialized')

def sha256(path: Path) -> str:
    """Hash source bytes to uniquely identify the input snapshot (streamed)."""
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''): digest.update(chunk)
    return digest.hexdigest()

def prepare_inputs(input_file: Path, audit_dir: Path, database: str) -> tuple[pd.DataFrame, dict]:
    """Keep exactly one row per VALID sugar-removed SMILES, preserving first order.

    Blank values are audited; invalid nonblank SMILES raise on parsing.
    """
    if not input_file.exists(): raise FileNotFoundError(f'Missing input for {database}: {input_file}')
    tab = pd.read_csv(input_file, usecols=[SMILES_COL], dtype={SMILES_COL: 'string'}, low_memory=False)
    n_input = len(tab)
    blank = tab[SMILES_COL].isna() | tab[SMILES_COL].str.strip().eq('').fillna(True)
    n_missing = int(blank.sum())
    tab = tab.loc[~blank].copy()
    tab[SMILES_COL] = tab[SMILES_COL].str.strip()
    n_pre_unique = len(tab)
    tab = tab.drop_duplicates(subset=[SMILES_COL], keep='first').reset_index(drop=True)
    tab.insert(0, 'molecule_id', np.arange(len(tab), dtype=np.int64))
    audit = {'database': database, 'input_file': str(input_file.resolve()), 'input_sha256': sha256(input_file),
             'input_rows': n_input, 'missing_or_blank_smiles': n_missing,
             'duplicate_sugar_removed_smiles': n_pre_unique - len(tab), 'unique_molecules': len(tab),
             'deduplication': f'first occurrence by literal canonical {SMILES_COL}; preserve chirality',
             'smiles_column': SMILES_COL}
    if len(tab) < 2: raise ValueError(f'{database}: at least 2 distinct molecules are needed for similarity')
    audit_dir.mkdir(parents=True, exist_ok=True)
    json_write(audit_dir / f'{DB_SLUGS[database]}_input_audit.json', audit)
    return tab, audit

def ensure_output_dirs(root: Path, fig_root: Path) -> dict:
    """Separate retained intermediate data from publication outputs."""
    dirs = {
        'fingerprints': root / 'fingerprints',
        'cache': root / 'cache',
        'pairs': root / 'pairs',
        'audit': root / 'audit',
        'statistics': fig_root / 'statistics',
        'supporting_information': fig_root / 'supporting_information',
        'individual': fig_root / 'individual',
        'final_figures': fig_root / 'final_figures',
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs

def build_fingerprints(database: str, frame: pd.DataFrame, audit: dict, dirs: dict,
                       n_permutations: int = 2048, batch_size: int = 128, n_jobs: int = 1,
                       overwrite: bool = False, allow_cached: bool = True,
                       map4c_failure_policy: str = 'exclude_molecule') -> dict:
    """Write all fingerprints and audit any MAP4C CIP complexity failures.

    Every input molecule receives MACCS/ECFP4/ECFP6. MAP4C is not fabricated
    for molecules where the CIP graph exceeds RDKit's built-in node limit.
    Failed molecules retain blank MAP4C CSV values and a False validity mask.
    Comparisons share the MAP4C-valid population; failed SMILES remain audited.
    Output files are finalized only after complete batch processing.
    """
    if map4c_failure_policy not in ('exclude_molecule', 'raise'):
        raise ValueError("map4c_failure_policy must be 'exclude_molecule' or 'raise'")
    if batch_size <= 0 or n_permutations <= 0 or n_jobs == 0:
        raise ValueError('batch_size/n_permutations must be positive; n_jobs cannot be zero')
    try:
        from mapchiral.mapchiral import encode  # noqa: F401
    except ImportError as exc:
        raise ImportError('Install genuine mapchiral: pip install mapchiral') from exc
    slug, n = DB_SLUGS[database], len(frame)
    csv_path = dirs['fingerprints'] / f'{slug}_fingerprints.csv.gz'
    cache_paths = {fp: dirs['cache'] / f'{slug}_{fp.lower()}.npy' for fp in FP_ORDER}
    valid_path = dirs['cache'] / f'{slug}_map4c_valid.npy'
    failure_path = dirs['audit'] / f'{slug}_map4c_failures.csv'
    manifest_path = dirs['audit'] / f'{slug}_fingerprint_manifest.json'
    try:
        mapchiral_version = installed_version('mapchiral')
    except PackageNotFoundError:
        mapchiral_version = 'installed-unknown-version'
    parameters = {'input_sha256': audit['input_sha256'], 'molecules': n,
                  'implementation_sha256': sha256(Path(__file__)),
                  'mapchiral_version': mapchiral_version,
                  'n_permutations': n_permutations, 'ecfp_bits': 2048,
                  'ecfp_include_chirality': True, 'map4c_max_radius': 2,
                  'map4c_failure_policy': map4c_failure_policy,
                  'rdkit': rdBase.rdkitVersion}
    required = [csv_path, valid_path, failure_path, *cache_paths.values()]
    if allow_cached and not overwrite and manifest_path.exists() and all(p.exists() for p in required):
        old = json.loads(manifest_path.read_text(encoding='utf-8'))
        # Presentation-only source changes do not change fingerprint definitions.
        # Preserve the original implementation hash in the source manifest.
        scientific = ('input_sha256', 'molecules', 'mapchiral_version',
                      'n_permutations', 'ecfp_bits', 'ecfp_include_chirality',
                      'map4c_max_radius', 'map4c_failure_policy', 'rdkit')
        old_parameters = old.get('parameters', {})
        if all(old_parameters.get(k) == parameters.get(k) for k in scientific):
            mask = np.load(valid_path, mmap_mode='r')
            expected_shapes = {
                'MACCS': (n, (FP_BITS['MACCS'] + 7) // 8),
                'ECFP4': (n, (FP_BITS['ECFP4'] + 7) // 8),
                'ECFP6': (n, (FP_BITS['ECFP6'] + 7) // 8),
                'MAP4C': (n, n_permutations),
            }
            if (mask.shape == (n,)
                and int(mask.sum()) == old.get('map4c_valid_molecules')
                and all(np.load(cache_paths[fp], mmap_mode='r').shape == shape
                        for fp, shape in expected_shapes.items())):
                print(f'[{database}] fingerprint cache reused ({n:,} structures).')
                return old
    tmp_csv = csv_path.with_name(csv_path.name + '.partial')
    tmp_cache = {fp: p.with_name(p.stem + '.partial.npy') for fp, p in cache_paths.items()}
    tmp_valid = valid_path.with_name(valid_path.stem + '.partial.npy')
    tmp_fail = failure_path.with_name(failure_path.name + '.partial')
    temporary = [tmp_csv, tmp_valid, tmp_fail, *tmp_cache.values()]
    for p in temporary:
        if p.exists(): p.unlink()
    mmap = {fp: np.lib.format.open_memmap(tmp_cache[fp], mode='w+', dtype=np.uint8,
            shape=(n, (FP_BITS[fp] + 7) // 8)) for fp in ('MACCS', 'ECFP4', 'ECFP6')}
    mmap['MAP4C'] = np.lib.format.open_memmap(tmp_cache['MAP4C'], mode='w+', dtype='<u4', shape=(n, n_permutations))
    valid = np.lib.format.open_memmap(tmp_valid, mode='w+', dtype=np.bool_, shape=(n,))
    valid[:] = False
    smiles = frame[SMILES_COL].tolist()
    errors = []
    try:
        # Keep the same worker pool alive across all batches (critical for COCONUT).
        with (Parallel(n_jobs=n_jobs, backend='loky') if n_jobs != 1 else nullcontext()) as parallel:
            for start in range(0, n, batch_size):
                stop = min(n, start + batch_size)
                if parallel is None:
                    encoded = [fingerprint_record(smiles[i], n_permutations=n_permutations) for i in range(start, stop)]
                else:
                    encoded = parallel(delayed(fingerprint_record)(smiles[i], n_permutations=n_permutations)
                                       for i in range(start, stop))
                rows = []
                for i, (fields, arrays) in zip(range(start, stop), encoded):
                    for fp in ('MACCS', 'ECFP4', 'ECFP6'):
                        mmap[fp][i, :] = arrays[fp]
                    if arrays['MAP4C'] is None:
                        if map4c_failure_policy == 'raise':
                            raise RuntimeError(f'{database} molecule_id={i}: {fields["map4c_error"]}')
                        valid[i] = False
                        mmap['MAP4C'][i, :] = 0  # Invalid sentinel; never used for similarity.
                        errors.append({'molecule_id': i, SMILES_COL: smiles[i],
                                       'error_class': 'cip_complexity_failure', 'message': fields['map4c_error']})
                    else:
                        valid[i] = True
                        mmap['MAP4C'][i, :] = arrays['MAP4C']
                    rows.append({'molecule_id': i, SMILES_COL: smiles[i], **fields})
                pd.DataFrame(rows).to_csv(tmp_csv, mode='wt' if start == 0 else 'at', header=start == 0,
                                          index=False, compression='gzip')
                if stop == n or stop % (batch_size * 25) == 0:
                    print(f'[{database}] fingerprinted {stop:,}/{n:,}; MAP4C CIP failures={len(errors):,}', flush=True)
        for fp in FP_ORDER:
            mmap[fp].flush()
        valid.flush()
        n_valid = int(valid.sum())
        if n_valid < 2:
            raise ValueError(f'{database}: only {n_valid} MAP4C-valid molecules; cannot sample pairs')
        del valid
        mmap.clear()
        pd.DataFrame(errors, columns=['molecule_id', SMILES_COL, 'error_class', 'message']).to_csv(tmp_fail, index=False)
        tmp_csv.replace(csv_path)
        for fp in FP_ORDER:
            tmp_cache[fp].replace(cache_paths[fp])
        tmp_valid.replace(valid_path)
        tmp_fail.replace(failure_path)
    except BaseException:
        # Do not shadow an original IO error if `valid` was already released.
        if 'valid' in locals():
            del valid
        mmap.clear()
        for p in temporary:
            if p.exists(): p.unlink()
        raise
    if errors:
        warnings.warn(f'{database}: excluded {len(errors):,}/{n:,} MAP4C CIP-failing molecules '
                      'from ALL four similarity pair populations. See audit CSV.', RuntimeWarning)
    manifest = {'database': database, 'parameters': parameters,
                'total_fingerprinted_molecules': n, 'map4c_valid_molecules': n_valid,
                'map4c_failed_molecules': len(errors),
                'map4c_failure_fraction': len(errors) / n,
                'pair_population': 'MAP4C-valid complete cases for all four representations',
                'files': {'csv': str(csv_path), 'map4c_valid': str(valid_path),
                          'map4c_failures': str(failure_path),
                          **{fp: str(path) for fp, path in cache_paths.items()}},
                'csv_encoding': 'gzip CSV; MACCS/ECFP bitstrings and optional MAP4C little-endian uint32 base64',
                'signature_metric': 'MAP4C MinHash positional agreement (estimated Jaccard/Tanimoto)',
                'timestamp_utc': datetime.now(timezone.utc).isoformat()}
    json_write(manifest_path, manifest)
    return manifest

def pair_indices(n: int, target: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Sample unique unordered indices from the n(n-1)/2 combinations.

    Convert a rank k to (i,j) using row starts for lexicographically ordered
    0 <= i < j < n. Sampling without replacement avoids repeated pairs.
    """
    if n < 2: raise ValueError('At least two molecules required')
    if target < 1: raise ValueError('Pair sample target must be >=1')
    total = int(n) * (n - 1) // 2
    rng = np.random.default_rng(seed)
    ids = np.arange(total, dtype=np.int64) if total <= target else rng.choice(total, size=target, replace=False)
    starts = np.arange(n - 1, dtype=np.int64)
    starts = starts * (2 * n - starts - 1) // 2
    i = np.searchsorted(starts, ids, side='right') - 1
    j = i + 1 + (ids - starts[i])
    if not (np.all(i < j) and np.all(j < n)): raise AssertionError('Invalid pair-index inversion')
    return ids, i.astype(np.int64), j.astype(np.int64), bool(total <= target)

def compute_similarity_pairs(database: str, manifest: dict, dirs: dict, sample_size: int = 100000,
                             seed: int = 42, pair_batch: int = 2048, overwrite: bool = False) -> pd.DataFrame:
    """Sample exact same unordered molecular pairs from MAP4C-valid IDs.

    Pair IDs refer to the original structure table; all four representations
    share the same unordered molecule pairs.
    """
    if sample_size < 1 or pair_batch < 1:
        raise ValueError('sample_size and pair_batch must be positive')
    slug = DB_SLUGS[database]
    valid_mask = np.load(manifest['files']['map4c_valid'], mmap_mode='r')
    valid_ids = np.flatnonzero(valid_mask)
    n, total_input = len(valid_ids), manifest['total_fingerprinted_molecules']
    if n != manifest['map4c_valid_molecules']:
        raise ValueError('MAP4C validity mask disagrees with fingerprint manifest')
    ids, i_subset, j_subset, exhaustive = pair_indices(n, sample_size, seed)
    i_all, j_all = valid_ids[i_subset], valid_ids[j_subset]
    total = n * (n - 1) // 2
    cache = {fp: np.load(manifest['files'][fp], mmap_mode='r') for fp in FP_ORDER}
    summaries = []
    for fp in FP_ORDER:
        outfile = dirs['pairs'] / f'{slug}_{fp.lower()}_pairs.csv.gz'
        mpath = dirs['audit'] / f'{slug}_{fp.lower()}_pairs_manifest.json'
        params = {'input_sha256': manifest['parameters']['input_sha256'],
                  'implementation_sha256': manifest['parameters']['implementation_sha256'],
                  'mapchiral_version': manifest['parameters']['mapchiral_version'],
                  'ecfp_bits': manifest['parameters']['ecfp_bits'],
                  'map4c_failure_policy': manifest['parameters']['map4c_failure_policy'],
                  'total_input_molecules': total_input, 'n_molecules': n,
                  'n_permutations': manifest['parameters']['n_permutations'],
                  'sample_size': sample_size, 'seed': seed, 'pair_batch': pair_batch, 'fingerprint': fp}
        if not overwrite and outfile.exists() and mpath.exists():
            old = json.loads(mpath.read_text(encoding='utf-8'))
            old_params = old.get('parameters', {})
            scientific = ('input_sha256', 'mapchiral_version', 'ecfp_bits',
                          'map4c_failure_policy', 'total_input_molecules',
                          'n_molecules', 'n_permutations', 'sample_size', 'seed', 'fingerprint')
            if all(old_params.get(k) == params.get(k) for k in scientific):
                print(f'[{database}, {fp}] sampled pair scores reused.')
                summaries.append({**old['summary'], 'file': str(outfile)})
                continue
        tmp = outfile.with_name(outfile.name + '.partial')
        if tmp.exists(): tmp.unlink()
        try:
            for a in range(0, len(ids), pair_batch):
                b = min(len(ids), a + pair_batch)
                left, right = cache[fp][i_all[a:b]], cache[fp][j_all[a:b]]
                scores = map4c_jaccard_estimate(left, right) if fp == 'MAP4C' else tanimoto_from_packed(left, right)
                pd.DataFrame({'pair_rank': ids[a:b], 'molecule_i': i_all[a:b],
                              'molecule_j': j_all[a:b], 'similarity': scores}).to_csv(
                    tmp, mode='wt' if a == 0 else 'at', header=a == 0, index=False, compression='gzip')
            tmp.replace(outfile)
        except BaseException:
            if tmp.exists(): tmp.unlink()
            raise
        row = {'database': database, 'fingerprint': fp, 'molecules': n,
               'input_molecules': total_input, 'excluded_map4c_failed_molecules': total_input - n,
               'population_pair_count': total, 'sampled_pairs': len(ids), 'pair_fraction': len(ids)/total,
               'exhaustive': exhaustive, 'random_seed': seed, 'pair_id_reused_across_fingerprints': True,
               'pair_population': 'MAP4C-valid complete cases',
               'similarity_definition': 'MinHash Jaccard estimate' if fp == 'MAP4C' else 'binary Tanimoto',
               'file': str(outfile)}
        json_write(mpath, {'parameters': params, 'summary': row})
        summaries.append(row)
        print(f'[{database}, {fp}] saved {len(ids):,} sampled scores from {n:,} molecules.')
    return pd.DataFrame(summaries)

def _stats_one(values: np.ndarray, meta: dict) -> dict:
    """Distribution descriptors + design-based SE conditional on a fixed database.

    Mean-score uncertainty uses a finite-population sampling correction;
    intervals do not quantify variation in molecular populations.
    """
    v = np.asarray(values, dtype=np.float64)
    n, total = len(v), int(meta['population_pair_count'])
    if n == 0 or not np.isfinite(v).all() or ((v < 0) | (v > 1)).any():
        raise ValueError('Similarity data must be nonempty, finite, within [0,1]')
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) * np.sqrt((total - n) / total) if total > 1 else 0.0
    q = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {**meta, 'mean': float(v.mean()), 'std': sd, 'min': float(v.min()), 'P05': q[0],
            'Q1': q[1], 'median': q[2], 'Q3': q[3], 'P95': q[4], 'max': float(v.max()),
            'mean_mc_se_conditional': se, 'mean_mc_95_low': max(0.0, float(v.mean())-1.96*se),
            'mean_mc_95_high': min(1.0, float(v.mean())+1.96*se),
            'fraction_ge_0_5': float(np.mean(v >= .5)), 'fraction_ge_0_7': float(np.mean(v >= .7)),
            'fraction_ge_0_8': float(np.mean(v >= .8)), 'fraction_ge_0_9': float(np.mean(v >= .9)),
            'fraction_ge_0_95': float(np.mean(v >= .95)), 'fraction_eq_1': float(np.mean(v == 1.0)),
            'fraction_eq_0': float(np.mean(v == 0.0))}

def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff delta = P(X>Y) - P(X<Y), using tie-adjusted pooled ranks."""
    n, m = len(x), len(y)
    pool = np.concatenate((x, y))
    ranks = rankdata(pool, method='average')
    u = ranks[:n].sum() - n*(n+1)/2
    return float(2*u/(n*m) - 1)

def empirical_ks_d(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sample KS D as a descriptive ECDF distance; no p-value."""
    from scipy.stats import ks_2samp
    return float(ks_2samp(x, y, method='asymp').statistic)

def compute_statistics(pair_meta: pd.DataFrame, dirs: dict) -> dict:
    """Export SI-ready tables, full machine-readable statistics, and audit metadata.

    Comparisons are descriptive because pair scores can share molecules.
    """
    arrays, descriptive = {}, []
    for row in pair_meta.to_dict('records'):
        values = pd.read_csv(row['file'], usecols=['similarity'])['similarity'].to_numpy(dtype=np.float64)
        arrays[(row['fingerprint'], row['database'])] = values
        descriptive.append(_stats_one(values, row))
    desc = pd.DataFrame(descriptive)
    pairwise = []
    for fp in FP_ORDER:
        for db1, db2 in combinations(DB_ORDER, 2):
            x, y = arrays[(fp, db1)], arrays[(fp, db2)]
            pairwise.append({'fingerprint': fp, 'database_1': db1, 'database_2': db2,
                             'n_pairs_1': len(x), 'n_pairs_2': len(y),
                             'Wasserstein_1_similarity': float(wasserstein_distance(x, y)),
                             'KS_D_descriptive': empirical_ks_d(x, y),
                             'Cliffs_delta_1_vs_2': cliffs_delta(x, y),
                             'mean_similarity_difference_1_minus_2': float(x.mean() - y.mean()),
                             'median_similarity_difference_1_minus_2': float(np.median(x)-np.median(y))})
    pairs = pd.DataFrame(pairwise)
    # Main result narrative: nearest overall distribution to Cuban-NPDB by W1,
    # while avoiding claims of chemical novelty or fingerprint-agnostic ranking.
    insights = {}
    for fp in FP_ORDER:
        d = desc.loc[desc.fingerprint.eq(fp), ['database','mean','median','std','Q1','Q3','fraction_ge_0_7','fraction_ge_0_9']]
        p = pairs.loc[pairs.fingerprint.eq(fp) & pairs.database_1.eq('Cuban-NPDB')].sort_values('Wasserstein_1_similarity')
        insights[fp] = {'descriptive_by_database': d.set_index('database').round(6).to_dict('index'),
                        'w1_ranked_cuban_comparisons': p[['database_2','Wasserstein_1_similarity','KS_D_descriptive',
                                                          'Cliffs_delta_1_vs_2']].round(6).to_dict('records')}
    metadata = {'analysis': 'Fingerprint-based intradatabase pair similarity diversity',
                'creation_utc': datetime.now(timezone.utc).isoformat(), 'python': platform.python_version(),
                'numpy': np.__version__, 'pandas': pd.__version__, 'rdkit': rdBase.rdkitVersion,
                'fingerprints': {'MACCS': '167-bit RDKit MACCS', 'ECFP4': 'Morgan radius 2, 2048 bits, chirality',
                                 'ECFP6': 'Morgan radius 3, 2048 bits, chirality',
                                 'MAP4C': '2048-hash chiral MinHash atom pair, max radius 2; estimated Jaccard'},
                'pair_sampling': 'Simple random sample without replacement from ALL unordered DISTINCT MAP4C-valid molecule pairs; exact when universe <= sample_size; same pair IDs for 4 fingerprints',
                'readme': 'Similarity distributions use only the common MAP4C-valid molecules and are of PAIRS, not molecule-level average similarity. The estimated W1 and Cliff delta describe PAIR-SCORE distributions only. Do not compare raw similarity scales across fingerprints.',
                'statistics': 'Full pair-sample descriptive summaries, W1, KS D (no p), Cliff delta, mean/median differences',
                'uncertainty': 'Finite-population Monte Carlo standard error of mean pair score conditional on fixed MAP4C-valid molecules; not inferential biological confidence',
                 'map4c_exclusions': 'CIP digraph complexity failures are not approximated; their molecules are excluded from all pairwise comparisons; see per-database audit files',
                'notes': ['Reference comparisons are for matching representations only.',
                          'A higher within-db mean pair similarity suggests lower pairwise dispersion conditional on that fingerprint, not inherently lower chemical value.',
                          'MAP4C similarity is MinHash estimated Jaccard, not bitwise Tanimoto.',
                          'Identical fingerprints may occur for distinct molecules due to hashing/collisions or stereochemical insensitivity.',
                          'Cliff delta sign: database_1 minus database_2; positive means higher typical similarity in database_1.']}
    out = dirs['statistics']
    desc.to_csv(out / 'fingerprint_similarity_descriptive.csv', index=False)
    pairs.to_csv(out / 'fingerprint_similarity_pairwise.csv', index=False)
    pair_meta.to_csv(out / 'fingerprint_pair_sampling_audit.csv', index=False)
    json_write(out / 'fingerprint_similarity_summary.json', {'metadata': metadata,
               'descriptive': desc.to_dict('records'), 'pairwise': pairs.to_dict('records'), 'insights': insights})
    json_write(out / 'fingerprint_analysis_metadata.json', metadata)
    # The SI spreadsheet can be exported using export_supporting_excel().
    return {'descriptive': desc, 'pairwise': pairs, 'pair_meta': pair_meta, 'insights': insights,
            'metadata': metadata, 'arrays': arrays}

def style_axis(ax, xlabel='Pairwise similarity', ylabel='Probability density', fontsize=18):
    """Use the same restrained axes and database palette as descriptor plots."""
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.6)
    ax.spines['bottom'].set_linewidth(1.6)
    ax.set_xlim(0, 1)
    ax.set_xlabel(xlabel, fontsize=fontsize, labelpad=9)
    ax.set_ylabel(ylabel, fontsize=fontsize, labelpad=9)
    ax.tick_params(labelsize=fontsize - 2, width=1.3, length=6)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(5))


def density_line(values: np.ndarray, n_bins: int = 180, smooth_bins: float = 2.0):
    """Boundary-reflected, binned Gaussian kernel-density approximation on [0, 1]."""
    bins = np.linspace(0, 1, n_bins + 1)
    hist = np.histogram(values, bins=bins)[0].astype(float)
    hist = gaussian_filter1d(hist, sigma=smooth_bins, mode='reflect')
    if hist.sum():
        hist /= hist.sum() / n_bins
    return (bins[:-1] + bins[1:]) / 2, hist


def _plot_similarity(ax, values: np.ndarray, database: str, kind: str):
    if kind == 'kde':
        x, y = density_line(values)
        ax.plot(x, y, lw=2.7, color=PALETTE_DB[database], label=database)
    elif kind == 'ecdf':
        x = np.sort(values)
        y = np.arange(1, len(x) + 1) / len(x)
        ax.step(x, y, where='post', lw=2.7,
                color=PALETTE_DB[database], label=database)
    else:
        raise ValueError(f'Unknown visualization: {kind}')


def plot_figures(stats: dict, dirs: dict, dpi: int = 600):
    """Export individual and square-panel KDE/ECDF comparisons for four fingerprints."""
    arrays = stats['arrays']
    labels = {'MACCS': 'MACCS keys', 'ECFP4': 'ECFP4',
              'ECFP6': 'ECFP6', 'MAP4C': 'MAP4C'}
    for fp in FP_ORDER:
        for kind in ('kde', 'ecdf'):
            fig, ax = plt.subplots(figsize=(8.5, 8.5))
            for db in DB_ORDER:
                _plot_similarity(ax, arrays[(fp, db)], db, kind)
            style_axis(ax, xlabel='Pairwise similarity',
                       ylabel='Probability density' if kind == 'kde' else 'Cumulative probability',
                       fontsize=22)
            ax.set_box_aspect(1)
            ax.set_title(labels[fp], fontsize=24, pad=15)
            if kind == 'ecdf':
                ax.set_ylim(-0.08, 1.08)
            ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17),
                      frameon=False, ncol=2, fontsize=15)
            fig.subplots_adjust(left=.16, right=.96, top=.90, bottom=.25)
            out = dirs['individual'] / f'{fp.lower()}_{kind}'
            fig.savefig(out.with_suffix('.png'), dpi=dpi, bbox_inches='tight', pad_inches=.08)
            fig.savefig(out.with_suffix('.pdf'), bbox_inches='tight', pad_inches=.08)
            plt.close(fig)

    handles = [Line2D([0], [0], color=PALETTE_DB[db], lw=3.2, label=db)
               for db in DB_ORDER]
    for kind in ('kde', 'ecdf'):
        fig, axes = plt.subplots(2, 2, figsize=(17, 17), sharex=True)
        for label, fp, ax in zip('abcd', FP_ORDER, axes.flat):
            for db in DB_ORDER:
                _plot_similarity(ax, arrays[(fp, db)], db, kind)
            style_axis(ax, xlabel='Pairwise similarity',
                       ylabel='Probability density' if kind == 'kde'
                       else 'Cumulative probability', fontsize=20)
            if kind == 'ecdf':
                ax.set_ylim(-0.08, 1.08)
            ax.set_box_aspect(1)
            # Panel identifiers correspond to the fingerprint order in the caption.
            ax.text(-0.18, .99, f'{label})', transform=ax.transAxes,
                    fontsize=28, weight='bold', va='top', ha='left')
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .018),
                   frameon=False, ncol=4, fontsize=17, handlelength=2.8)
        fig.subplots_adjust(left=.10, right=.97, top=.95, bottom=.12,
                            hspace=.14, wspace=.13)
        basename = f'figure_6_fingerprint_similarity_{kind}'
        for ext in ('png', 'pdf'):
            fig.savefig(dirs['final_figures'] / f'{basename}.{ext}',
                        dpi=dpi if ext == 'png' else None,
                        bbox_inches='tight', pad_inches=.12)
        plt.close(fig)

def load_saved_pair_metadata(project_root: Path) -> pd.DataFrame:
    """Recover the 16 original pair samples from archived manifests and CSVs."""
    root = Path(project_root).resolve()
    pair_dir = root / 'processed_data' / 'fingerprint_diversity' / 'pairs'
    audit_dir = root / 'processed_data' / 'fingerprint_diversity' / 'audit'
    entries = []
    for db in DB_ORDER:
        slug = DB_SLUGS[db]
        for fp in FP_ORDER:
            score_path = pair_dir / f'{slug}_{fp.lower()}_pairs.csv.gz'
            manifest_path = audit_dir / f'{slug}_{fp.lower()}_pairs_manifest.json'
            if not score_path.is_file() or not manifest_path.is_file():
                raise FileNotFoundError(f'Missing archived pair scores or manifest: {score_path}, {manifest_path}')
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            record = dict(manifest['summary'])
            if record['database'] != db or record['fingerprint'] != fp:
                raise ValueError(f'Incorrect pair-manifest labels: {manifest_path}')
            params = manifest.get('parameters', {})
            if params.get('ecfp_bits') != 2048 or record['sampled_pairs'] < 1:
                raise ValueError(f'Incompatible archived fingerprint settings: {manifest_path}')
            record['file'] = str(score_path)
            entries.append(record)
    return pd.DataFrame(entries)


def finalize_results(project_root: Path, pair_meta: pd.DataFrame | None = None,
                     make_plots: bool = True, dpi: int = 600) -> dict:
    """Create final statistics, figure panels and SI using archived pair scores only."""
    root = Path(project_root).resolve()
    dirs = ensure_output_dirs(root / 'processed_data' / 'fingerprint_diversity',
                              root / 'results' / 'diversity_analysis')
    if pair_meta is None:
        pair_meta = load_saved_pair_metadata(root)
    stats = compute_statistics(pair_meta, dirs)
    stats['dirs'] = dirs
    si_dir = dirs['supporting_information']
    export_supporting_excel(stats, si_dir / 'fingerprint_similarity_supporting_information.xlsx')
    export_si_markdown(stats, si_dir / 'SI_fingerprint_tables_and_caption.md')
    export_narrative_summary(stats, si_dir / 'fingerprint_results_discussion_facts.md')
    if make_plots:
        plot_figures(stats, dirs, dpi=dpi)
    return stats


def run_all(project_root: Path, sample_pairs: int = 100000, seed: int = 42,
            batch_size: int = 128, n_permutations: int = 2048, n_jobs: int = 1,
            pair_batch: int = 2048, overwrite_fingerprints: bool = False,
            overwrite_pairs: bool = False, make_plots: bool = True,
            map4c_failure_policy: str = 'exclude_molecule') -> dict:
    """Calculate fingerprints/pairs and finalize analysis products."""
    root = Path(project_root).resolve()
    dirs = ensure_output_dirs(root / 'processed_data' / 'fingerprint_diversity', root / 'results' / 'diversity_analysis')
    metas = []
    for db in DB_ORDER:
        input_path = root / 'processed_data' / INPUT_FILES[db]
        frame, audit = prepare_inputs(input_path, dirs['audit'], db)
        manifest = build_fingerprints(db, frame, audit, dirs, n_permutations=n_permutations,
                                      batch_size=batch_size, n_jobs=n_jobs, overwrite=overwrite_fingerprints,
                                       map4c_failure_policy=map4c_failure_policy)
        metas.append(compute_similarity_pairs(db, manifest, dirs, sample_size=sample_pairs,
                                              seed=seed, pair_batch=pair_batch, overwrite=overwrite_pairs))
        del frame
    all_meta = pd.concat(metas, ignore_index=True)
    stats = finalize_results(root, pair_meta=all_meta, make_plots=make_plots)
    json_write(dirs['statistics'] / 'workflow_parameters.json', {'project_root': str(root),
               'sample_pairs': sample_pairs, 'seed': seed, 'batch_size': batch_size,
               'n_permutations': n_permutations, 'pair_batch': pair_batch, 'n_jobs': n_jobs,
               'overwrite_fingerprints': overwrite_fingerprints, 'overwrite_pairs': overwrite_pairs,
               'map4c_failure_policy': map4c_failure_policy,
               'files': {k: str(v) for k,v in dirs.items()}})
    stats['dirs'] = dirs
    return stats

def export_supporting_excel(stats: dict, out_file: Path) -> Path:
    """Export manuscript-oriented Supporting Information tables with openpyxl.

    Preserve full numerical precision in native cells; formatting affects display.
    Includes descriptive statistics, database comparisons and sampling metadata.
    """
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
        from openpyxl.utils import get_column_letter
    except ImportError as exc:
        raise ImportError(
            "Excel export requires 'openpyxl', available on both PyPI and conda-forge. "
            "Install it in the notebook environment using '%pip install openpyxl' "
            "or 'conda install -c conda-forge openpyxl'. "
            "There is no need to recompute fingerprints or similarity scores."
        ) from exc

    configs = [
        ('Table S5 Descriptive', stats['descriptive'], [
            'fingerprint', 'database', 'input_molecules',
            'excluded_map4c_failed_molecules', 'molecules',
            'population_pair_count', 'sampled_pairs', 'mean', 'std',
            'Q1', 'median', 'Q3', 'P05', 'P95',
            'fraction_ge_0_7', 'fraction_ge_0_9',
            'mean_mc_95_low', 'mean_mc_95_high',
        ]),
        ('Table S6 Comparisons', stats['pairwise'], [
            'fingerprint', 'database_1', 'database_2',
            'n_pairs_1', 'n_pairs_2', 'Wasserstein_1_similarity',
            'KS_D_descriptive', 'Cliffs_delta_1_vs_2',
            'mean_similarity_difference_1_minus_2',
        ]),
        ('Sampling audit', stats['pair_meta'], [
            'fingerprint', 'database', 'input_molecules',
            'excluded_map4c_failed_molecules', 'molecules',
            'population_pair_count', 'sampled_pairs',
            'pair_fraction', 'exhaustive', 'random_seed',
        ]),
    ]

    notes = [
        ('ANALYSIS', 'Fingerprint-based intradatabase similarity distributions for unique sugar-removed SMILES.'),
        ('SOURCE', 'Cuban-NPDB, FDA-approved drugs, LANaPDB and COCONUT; input SHA256 values in per-database audit JSON files.'),
        ('PAIRS', 'Uniform unordered molecular pairs sampled without replacement from MAP4C-valid molecules; identical pair IDs for all four fingerprints.'),
        ('UNITS', 'All similarities range from 0 to 1; each observation is an unordered molecular pair, not a molecule.'),
        ('MACCS', 'RDKit MACCS, 167 binary bits; exact Tanimoto similarity.'),
        ('ECFP4', 'Chirality-aware Morgan radius 2, 2048 binary bits; exact Tanimoto similarity.'),
        ('ECFP6', 'Chirality-aware Morgan radius 3, 2048 binary bits; exact Tanimoto similarity.'),
        ('MAP4C', 'Chiral MinHash atom-pair fingerprint, max_radius=2 and n_permutations=2048 (by default); fraction of matching signature positions estimates Jaccard/Tanimoto.'),
        ('W1', 'First Wasserstein distance between pair-similarity distributions (range 0–1).'),
        ('CLIFF', 'Cliff delta is signed database_1 versus database_2; positive values indicate higher similarity for the first group.'),
        ('KS', 'The Kolmogorov–Smirnov D statistic is descriptive; no conventional independent-pair p-values are reported.'),
        ('UNCERTAINTY', 'Mean-score Monte Carlo 95% interval reflects finite-universe pair sampling only; not biological uncertainty.'),
        ('THRESHOLDS', 'Threshold proportions apply within fingerprint representations; their numeric scales are not calibrated across families.'),
        ('EXCLUSIONS', 'MAP4C CIP complexity failures are omitted from all four common-population pair distributions and recorded in audit CSVs.'),
        ('INTERPRETATION', 'Distribution-level comparisons do not establish compound identity overlap, molecular novelty, or pharmacological activity.'),
    ]

    wb = Workbook()
    wb.remove(wb.active)
    dark = '023743'
    alternate = 'F2F6F8'
    border_color = 'DCE5E8'
    header_fill = PatternFill('solid', fgColor=dark)
    alternate_fill = PatternFill('solid', fgColor=alternate)
    thin_bottom = Border(bottom=Side(style='hair', color=border_color))
    integer_cols = {
        'input_molecules', 'excluded_map4c_failed_molecules', 'molecules',
        'population_pair_count', 'sampled_pairs', 'n_pairs_1', 'n_pairs_2',
        'random_seed',
    }
    percent_cols = {'pair_fraction', 'fraction_ge_0_7', 'fraction_ge_0_9'}
    name_cols = {'fingerprint', 'database', 'database_1', 'database_2'}

    for sheet_name, source, columns in configs:
        missing = sorted(set(columns) - set(source.columns))
        if missing:
            raise KeyError(
                f"Cannot export sheet '{sheet_name}': columns absent from stats: {missing}"
            )
        ws = wb.create_sheet(sheet_name)
        ws.append(columns)
        for row_values in source.loc[:, columns].itertuples(index=False, name=None):
            ws.append([excel_safe(value) for value in row_values])

        ws.freeze_panes = 'A2'
        ws.auto_filter.ref = ws.dimensions
        ws.row_dimensions[1].height = 42
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = Font(name='Aptos', size=10, bold=True, color='FFFFFF')
            cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)

        for row in ws.iter_rows(min_row=2):
            for cell in row:
                if cell.row % 2 == 0:
                    cell.fill = alternate_fill
                cell.font = Font(name='Aptos', size=10, color=dark)
                cell.border = thin_bottom
                cell.alignment = Alignment(vertical='center')
                field = columns[cell.column - 1]
                if field in integer_cols:
                    cell.number_format = '#,##0'
                elif field in percent_cols:
                    cell.number_format = '0.00%'
                elif isinstance(cell.value, (float, int)) and not isinstance(cell.value, bool):
                    cell.number_format = '0.000000'

        for col_idx, field in enumerate(columns, 1):
            if field in name_cols:
                width = 23 if field != 'fingerprint' else 16
            elif field in ('excluded_map4c_failed_molecules', 'population_pair_count'):
                width = 23
            elif field in ('mean_similarity_difference_1_minus_2',
                           'median_similarity_difference_1_minus_2'):
                width = 22
            elif field in ('Wasserstein_1_similarity', 'KS_D_descriptive',
                           'Cliffs_delta_1_vs_2'):
                width = 20
            else:
                width = max(15, min(23, len(field) + 2))
            ws.column_dimensions[get_column_letter(col_idx)].width = width
        ws.sheet_view.showGridLines = False

    ws = wb.create_sheet('Readme')
    ws.append(['Item', 'Definition / interpretation'])
    for item, explanation in notes:
        ws.append([item, explanation])
    ws.freeze_panes = 'A2'
    ws.column_dimensions['A'].width = 21
    ws.column_dimensions['B'].width = 105
    ws.row_dimensions[1].height = 26
    ws.sheet_view.showGridLines = False
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = Font(name='Aptos', bold=True, color='FFFFFF')
        cell.alignment = Alignment(vertical='center')
    for row in ws.iter_rows(min_row=2):
        ws.row_dimensions[row[0].row].height = 44
        row[0].fill = header_fill
        row[0].font = Font(name='Aptos', bold=True, color='FFFFFF', size=10)
        row[1].font = Font(name='Aptos', color=dark, size=10)
        row[1].fill = alternate_fill if row[0].row % 2 == 0 else PatternFill('solid', fgColor='FFFFFF')
        for cell in row:
            cell.alignment = Alignment(vertical='center', wrap_text=True)

    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_file)
    print(f'Saved SI Excel: {out_file}')
    return out_file

def excel_safe(value):
    """Cast pandas/NumPy scalar to spreadsheet-compatible native types."""
    if pd.isna(value): return None
    if isinstance(value, np.bool_): return bool(value)
    if isinstance(value, np.integer): return int(value)
    if isinstance(value, np.floating): return float(value)
    return value

def export_si_markdown(stats: dict, path: Path):
    """Generate SI tables ready to copy into the supplementary manuscript.

    Markdown numerical precision is restricted to four decimal places.
    """
    desc = stats['descriptive'].copy()
    pairs = stats['pairwise'].copy()
    cols1 = ['fingerprint','database','input_molecules','excluded_map4c_failed_molecules','molecules','sampled_pairs','mean','std','Q1','median','Q3','fraction_ge_0_7','fraction_ge_0_9']
    cols2 = ['fingerprint','database_1','database_2','Wasserstein_1_similarity','KS_D_descriptive','Cliffs_delta_1_vs_2']
    for table in (desc,pairs):
        for col in table.select_dtypes(include=['float']).columns: table[col] = table[col].round(4)
    text = '# Supporting Information: Fingerprint-based intradatabase molecular similarity\n\n'
    text += '**Table S5.** Descriptive statistics of pairwise intradatabase molecular similarities based on four molecular fingerprints. '
    text += 'Pairs are sampled uniformly without replacement from unique sugar-removed structures with valid MAP4C signatures; excluded molecules are documented separately. '
    text += 'Fractions at thresholds are representation-specific. The MAP4C estimate of Tanimoto/Jaccard is obtained from MinHash signature agreement.\n\n'
    text += desc[cols1].to_markdown(index=False) + '\n\n'
    text += '**Table S6.** Pairwise comparisons of intradatabase molecular similarity distributions. '
    text += 'W1 is first Wasserstein distance between pair-score distributions, KS D is a descriptive ECDF distance, '
    text += 'and Cliff delta is oriented as database 1 relative to database 2. No inferential p-values are reported.\n\n'
    text += pairs[cols2].to_markdown(index=False) + '\n\n'
    text += '**Figure 6 (density) caption.** Distribution of intradatabase pairwise molecular similarities in Cuban-NPDB, FDA-approved drugs, '
    text += 'LANaPDB, and COCONUT using (a) MACCS keys, (b) ECFP4, (c) ECFP6, and (d) MAP4C. '
    text += 'Molecular fingerprints were calculated for distinct sugar-removed curated structures, and unique unordered molecular pairs from MAP4C-valid molecules '
    text += 'were sampled uniformly within each database. Binary fingerprints were compared using the Tanimoto coefficient; '
    text += 'MAP4C similarity was estimated as Jaccard/Tanimoto similarity from matching MinHash signatures. '
    text += 'Curves show Gaussian-kernel-smoothed probability densities estimated from binned similarities with reflection at the limits; each database distribution is normalized independently. '
    text += 'Comparisons across databases should be interpreted within each fingerprint representation.\n\n'
    text += '**Alternative ECDF figure caption.** Empirical cumulative distributions of intradatabase pairwise molecular similarities for '
    text += '(a) MACCS keys, (b) ECFP4, (c) ECFP6, and (d) MAP4C, calculated from the same uniformly sampled pairs as Figure 6. '
    text += 'Curves represent the observed cumulative fraction of molecular pairs at or below each similarity value.\n\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
    return path

def export_narrative_summary(stats: dict, path: Path):
    """Export an auditable quantitative summary for downstream interpretation."""
    lines = ['# Fingerprint-based molecular diversity: data-grounded summary', '',
             'All values below are computed from sampled unordered intradatabase molecular PAIRS restricted to molecules with valid MAP4C.',
             'A lower mean within-database similarity implies higher pairwise dispersion for the SAME fingerprint.',
             'MAP4C uses estimated Jaccard/Tanimoto similarity from chiral MinHash signatures.',
             'Do not equate fingerprints with each other on a common numeric scale; do not infer medicinal novelty.', '']
    desc, pairs = stats['descriptive'], stats['pairwise']
    for fp in FP_ORDER:
        lines.append(f'## {fp}')
        part = desc.loc[desc.fingerprint.eq(fp)].set_index('database')
        for db in DB_ORDER:
            row = part.loc[db]
            lines.append(f'- {db}: {int(row.molecules):,} molecules; {int(row.sampled_pairs):,} sampled pairs; '
                         f'mean {row["mean"]:.4f}; median {row["median"]:.4f}; '
                         f'IQR [{row.Q1:.4f}, {row.Q3:.4f}]; >=0.7 {row.fraction_ge_0_7:.2%}; '
                         f'>=0.9 {row.fraction_ge_0_9:.2%}.')
        comp = pairs.loc[pairs.fingerprint.eq(fp) & pairs.database_1.eq('Cuban-NPDB')].sort_values('Wasserstein_1_similarity')
        lines.append('  Relative to Cuban-NPDB, databases ordered from smallest to largest Wasserstein-1 distance:')
        for row in comp.to_dict('records'):
            lines.append(f'  - {row["database_2"]}: W1={row["Wasserstein_1_similarity"]:.4f}; '
                         f'KS D={row["KS_D_descriptive"]:.4f}; Cliff delta={row["Cliffs_delta_1_vs_2"]:.4f}.')
        lines.append('')
    lines += ['## Methodological limits',
              '- All values depend on the selected, version-specific molecular population and fingerprint parameters.',
               '- Complex structures with failed MAP4C CIP stereochemical labeling are excluded across all four pair-similarity distributions; inspect the audit files.',
              '- Monte Carlo confidence intervals describe uncertainty from sampled PAIRS, not sample-selection uncertainty for new molecules.',
              '- Distributional similarity (e.g. small W1) does not imply overlap in compound identity.',
              '- Fingerprint collisions can yield exact fingerprint similarity for nonidentical molecules.',
              '- Only within-representation database contrasts should be interpreted.']
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return path

