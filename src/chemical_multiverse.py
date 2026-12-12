"""Chemical multiverse benchmark for Cuban-NPDB.

Uses the existing processed descriptor and fingerprint CSV exports. No chemical
standardization or fingerprint generation is performed. RDKit validates the
sampled molecular identities. See the notebook for the scientific protocol.
Python >=3.10; compatible scikit-learn >=1.5, umap-learn >=0.5.7, RDKit,
joblib >=1.4, and XlsxWriter are required for the complete benchmark.
"""
from __future__ import annotations

import base64
import hashlib
import itertools
import json
import platform
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from joblib import Parallel, delayed, parallel_config, cpu_count

# Interface marker used by the companion notebook to catch stale imports.
WORKFLOW_VERSION = 'candidate-first-publication-v3'
OUTPUT_DIR = 'results/chemical_multiverse'

DB = ('Cuban-NPDB', 'FDA-approved drugs', 'LANaPDB', 'COCONUT')
SLUG = dict(zip(DB, ('cubannpdb', 'fda', 'lanapdb', 'coconut')))
PALETTE = dict(zip(DB, ('#ffbd3a', '#023743', '#72874e', '#476f84')))
KEY = 'sugar_removed_curated_smiles'
REPS = ('Descriptors', 'MACCS', 'ECFP4', 'ECFP6', 'MAP4C')
BITS = {'MACCS': 167, 'ECFP4': 2048, 'ECFP6': 2048, 'MAP4C': 2048}
EXPECTED = dict(zip(DB, (22824, 2377, 14231, 643998)))
# Explicit numerical molecular features; identifiers and annotations are excluded.
DESC = (
    'Hydrogen bond acceptors', 'Hydrogen bond donors', 'Log P_O/W', 'TPSA (Å^2)',
    'Molecular weight (g/mol)', 'Fraction of sp3 carbon atoms', 'Rotatable bonds',
    'Fraction of rotatable bonds', 'Heavy atoms', 'Carbon atoms', 'Nitrogen atoms',
    'Oxygen atoms', 'Fluorine atoms', 'Chlorine atoms', 'Bromine atoms', 'Iodine atoms',
    'Halogen atoms', 'Heteroatoms', 'Acidic atoms', 'Basic atoms', 'Chiral centers',
    'Aromatic atoms', 'Ring structures', 'Alicyclic carbon rings', 'Aliphatic heterocycles',
    'Aromatic carbon rings', 'Aromatic heterocycles', 'Aliphatic rings', 'Aromatic rings',
    'Ring systems', 'Largest ring system', 'Natural product likeness',
    'Synthetic accessibility', 'QED',
)
ALIASES = {'Log P_O/W': ('Log P$_{O/W}$',), 'TPSA (Å^2)': ('TPSA (Å$^2$)',),
           'Fraction of sp3 carbon atoms': ('Fraction of sp$^3$ carbon atoms',)}
FP_COL = {'MACCS': 'maccs', 'ECFP4': 'ecfp4', 'ECFP6': 'ecfp6', 'MAP4C': 'map4c_b64_u32'}


@dataclass(frozen=True)
class Config:
    sample_seed: int = 42
    # One fixed seed per configuration avoids redundant stochastic fits.
    embedding_seed: int = 42
    correlation_threshold: float = .70
    descriptor_dominance_threshold: float = .99
    binary_dominance_threshold: float = .99
    ks: tuple = (10, 30, 50)
    anchors_per_split: int = 400
    n_pairs: int = 20000
    tsne_perplexities: tuple = (15, 50)
    tsne_learning_rates: tuple = ('auto', 200.0)
    tsne_iterations: int = 1000
    umap_neighbors: tuple = (15, 50)
    umap_min_dist: tuple = (.05, .5)
    umap_epochs: int = 500
    chunksize: int = 2000
    threads: int = 40  # total CPU budget, not threads per worker
    embedding_workers: int = 9  # independent candidate fits, memory dependent
    io_workers: int = 6  # independent database readers
    strict_population_counts: bool = True
    hash_inputs: bool = True


def cpu_budget(cfg):
    """Respect the requested budget, CPU affinity/cgroups and Slurm allocation."""
    limits = [cfg.threads, cpu_count()]
    slurm = os.environ.get('SLURM_CPUS_PER_TASK')
    if slurm and slurm.isdigit() and int(slurm) > 0:
        limits.append(int(slurm))
    return max(1, min(limits))


def worker_plan(cfg, n_candidates):
    workers = min(cfg.embedding_workers, cpu_budget(cfg), n_candidates)
    return workers, max(1, cpu_budget(cfg)//workers)


def validate_config(cfg):
    for seed in (cfg.sample_seed, cfg.embedding_seed):
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32-101:
            raise ValueError('Use nonnegative integer seeds below 2**32-101')
    if cfg.anchors_per_split<1 or cfg.n_pairs<1 or not 0 < cfg.correlation_threshold < 1:
        raise ValueError('Invalid sample sizes or evaluation budget')
    if not all(0.5 < t <= 1 for t in (cfg.descriptor_dominance_threshold, cfg.binary_dominance_threshold)):
        raise ValueError('Dominance thresholds must be in (0.5,1]')
    if not cfg.ks or min(cfg.ks)<1 or len(set(cfg.ks))!=len(cfg.ks):
        raise ValueError('k grid must be positive and unique')
    try: import xlsxwriter
    except ImportError as e: raise ImportError('Install XlsxWriter for consolidated workbook export') from e
    if cfg.umap_neighbors:
        try: import umap
        except ImportError as e: raise ImportError('Install a compatible umap-learn version for the full benchmark') from e
    try: from rdkit import Chem
    except ImportError as e: raise ImportError('Install RDKit for candidate SMILES validation') from e
    if any(p <= 0 for p in cfg.tsne_perplexities) or any(k < 2 for k in cfg.umap_neighbors):
        raise ValueError('Invalid perplexity or UMAP neighborhood')
    if any(m < 0 or m > 1 for m in cfg.umap_min_dist):
        raise ValueError('UMAP min_dist must be in [0,1] with default spread=1')
    if cfg.tsne_iterations<=250 or min(cfg.threads,cfg.chunksize,cfg.embedding_workers,cfg.io_workers)<1:
        raise ValueError('Invalid iterations, CPU budget, worker count or chunk size')


def paths(root):
    root = Path(root)
    return {d: (root / 'processed_data' / f'{SLUG[d]}_processed.csv',
                root / 'processed_data/fingerprint_diversity/fingerprints' / f'{SLUG[d]}_fingerprints.csv.gz') for d in DB}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def dump_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding='utf-8')


def descriptor_columns(path):
    header = pd.read_csv(path, nrows=0).columns
    mapping = {}
    for col in DESC:
        found = [c for c in (col, *ALIASES.get(col, ())) if c in header]
        if len(found) != 1:
            raise ValueError(f'{path}: expected exactly one column for {col!r}; found {found}')
        mapping[found[0]] = col
    if KEY not in header:
        raise ValueError(f'{path}: missing {KEY}')
    return mapping


def valid_structure(key, params):
    """Parse and sanitize an existing SMILES, without changing its identity."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(key, params)
    return mol is not None and mol.GetNumAtoms() > 0


def fingerprint_payload_mask(frame):
    """Validate complete encoded payloads without allocating decoded matrices.

    Binary strings must contain exactly the expected number of bits. Base64
    syntax, canonical padding and length guarantee a 2048-uint32 MAP4C payload.
    Only candidate rows are checked and decoded during a lookup pass.
    """
    valid = np.ones(len(frame), dtype=bool)
    for rep in ('MACCS', 'ECFP4', 'ECFP6'):
        valid &= frame[FP_COL[rep]].str.fullmatch(r'[01]{%d}' % BITS[rep], na=False).to_numpy(bool)
    # 8192 bytes = 2730 full triplets + two bytes; one '=' and two zero pad bits.
    valid &= frame[FP_COL['MAP4C']].str.fullmatch(
        r'[A-Za-z0-9+/]{10922}[AEIMQUYcgkosw048]=', na=False).to_numpy(bool)
    return valid


def _load_population(db, dp, fp, root, cfg):
    """Inventory descriptor identities only, retaining the first occurrence.

    No RDKit parsing, descriptor completeness testing, fingerprint payload
    inspection, or fingerprint status scan is performed at this stage.
    Fingerprint files are first opened for candidate lookup during sampling.
    """
    mapping = descriptor_columns(dp)
    df = pd.read_csv(dp, usecols=[KEY, *mapping], dtype={KEY: str},
                     keep_default_na=False, low_memory=False).rename(columns=mapping)
    n_raw = len(df)
    missing = df[KEY].str.strip().eq('')
    n_missing = int(missing.sum())
    clean = df.loc[~missing].drop_duplicates(KEY, keep='first').set_index(KEY).sort_index()
    count = len(clean)
    if cfg.strict_population_counts and count != EXPECTED[db]:
        raise ValueError(f'{db}: {count} descriptor identities; expected {EXPECTED[db]}. '
                         'Inspect the inputs before disabling historical count checks.')
    clean.attrs['deduplicated_count'] = count
    audit = dict(database=db, descriptor_rows=n_raw,
                 missing_descriptor_identities=n_missing, descriptor_unique=count,
                 duplicate_descriptor_rows=n_raw-n_missing-count,
                 candidate_pool=count)
    # Hashing is an optional raw-byte provenance read, not chemical validation.
    provenance = [{'path': str(path.relative_to(root)), 'bytes': path.stat().st_size,
                   'sha256': sha256(path) if cfg.hash_inputs else None} for path in (dp, fp)]
    return db, clean, audit, provenance


def load_populations(root, cfg):
    """Inventory identities; defer all candidate eligibility tests until sampling."""
    root = Path(root)
    inputs = paths(root)
    workers = min(cfg.io_workers, cpu_budget(cfg), len(DB))
    print(f'Inventorying {len(DB)} databases ({workers} reader(s)); no chemical validation', flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_load_population, db, *inputs[db], root, cfg) for db in DB]
        populations, audits, provenance = {}, [], []
        for future in futures:
            db, common, audit, records = future.result()
            populations[db] = common
            audits.append(audit); provenance.extend(records)
            print(f'Inventoried {db}: {len(common):,} untested identities', flush=True)
    return populations, pd.DataFrame(audits), provenance


def _sample_database(db, p, fp, n, cfg):
    """Draw from untested identities; validate only draws; replenish deficits.

    Every identity is tried at most once. Uniform draws without replacement
    and fixed eligibility rules yield a uniform sample of the valid subset.
    First-occurrence identity semantics apply even when a row is rejected.
    """
    from rdkit import Chem
    p = p.sort_index()
    rng = np.random.default_rng(np.random.SeedSequence([cfg.sample_seed, DB.index(db)]))
    remaining = np.arange(len(p))
    accepted, descriptor_batches, records, round_number = {}, [], [], 0
    params = Chem.SmilesParserParams()
    params.sanitize = True
    params.parseName = False
    params.allowCXSMILES = False
    while len(accepted) < n and len(remaining):
        round_number += 1
        quota = min(n-len(accepted), len(remaining))
        positions = remaining if quota == len(remaining) else np.sort(rng.choice(remaining, quota, replace=False))
        remaining = np.setdiff1d(remaining, positions, assume_unique=True)
        keys = p.index[positions].tolist()
        # Numeric conversion and completeness checks concern drawn rows only.
        descriptors = p.iloc[positions][list(DESC)].apply(pd.to_numeric, errors='coerce')
        finite = np.isfinite(descriptors.to_numpy(float)).all(axis=1)
        complete = set(descriptors.index[finite])
        good_smiles = {k for k in keys if k in complete and valid_structure(k, params)}
        encodings, failures = _read_candidate_fingerprints(fp, good_smiles, cfg)
        for k in keys:
            if k not in complete:
                status = 'nonfinite_descriptor'
            elif k not in good_smiles:
                status = 'invalid_smiles'
            elif k in encodings:
                status = 'accepted'
                accepted[k] = encodings[k]
            else:
                status = failures[k]
            records.append(dict(database=db, **{KEY:k}, validation_round=round_number,
                                validation_status=status, accepted=status=='accepted'))
        if encodings:
            descriptor_batches.append(descriptors.loc[list(encodings)])
    audit = pd.DataFrame(records, columns=['database',KEY,'validation_round','validation_status','accepted'])
    counts = audit.validation_status.value_counts()
    tested = len(audit)
    invalid_desc = int(counts.get('nonfinite_descriptor',0))
    invalid_smiles = int(counts.get('invalid_smiles',0))
    rejected_payload = int(counts.get('invalid_fingerprint_payload',0))
    missing_fp = int(counts.get('missing_fingerprint',0))
    status_failure = int(counts.get('invalid_fingerprint_status',0))
    rejected = tested-len(accepted)
    stats = dict(database=db, population=len(p), target=n, sample=len(accepted),
                 retained_fraction=len(accepted)/len(p) if len(p) else np.nan,
                 candidates_tested=tested, rejected_candidates=rejected,
                 candidate_rejection_fraction=rejected/tested if tested else np.nan,
                 nonfinite_descriptors=invalid_desc, invalid_smiles=invalid_smiles,
                 invalid_fingerprint_payloads=rejected_payload, missing_fingerprints=missing_fp,
                 invalid_fingerprint_status=status_failure,
                 structure_candidates_tested=tested-invalid_desc,
                 fingerprint_candidates_tested=tested-invalid_desc-invalid_smiles,
                 validation_rounds=round_number, untested_candidates=len(remaining),
                 target_reached=len(accepted)==n, seed=cfg.sample_seed)
    chosen = (pd.concat(descriptor_batches).sort_index() if descriptor_batches
              else pd.DataFrame(columns=DESC, index=pd.Index([], name=KEY), dtype=float))
    assert len(chosen) == len(accepted) and chosen.index.is_unique
    assert tested + len(remaining) == len(p)
    assert tested == len(accepted) + invalid_desc + invalid_smiles + rejected_payload + missing_fp + status_failure
    return chosen, accepted, audit, stats


def make_sample(populations, cfg, root, out=None, population_audit=None):
    """Validate candidates and replenish until every database reaches N_FDA.

    The audit is written before raising on a shortfall. No cross-database
    exclusions are made; shared identities keep all sampled memberships.
    """
    for db, p in populations.items():
        if not p.index.is_unique:
            raise ValueError(f'{db}: candidate inventory must have unique identities')
    n = populations['FDA-approved drugs'].attrs['deduplicated_count']
    if n < 2:
        raise ValueError('FDA must contain at least two deduplicated identities')
    inputs = paths(root)
    workers = min(cfg.io_workers, cpu_budget(cfg), len(DB))
    print(f'Sampling and validating up to {n:,} accepted identities per database ({workers} reader(s))', flush=True)
    members, frames, stats, audits, payloads = [], [], [], [], {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_sample_database, db, populations[db], inputs[db][1], n, cfg) for db in DB]
        for db, future in zip(DB, futures):
            chosen, accepted, audit, summary = future.result()
            members.append(pd.DataFrame({'database':db, KEY:chosen.index}))
            frames.append(chosen); stats.append(summary); audits.append(audit)
            payloads[db] = accepted
            print(f'{db}: {len(accepted):,}/{n:,} accepted; {summary["rejected_candidates"]:,} rejected; {summary["validation_rounds"]} round(s)', flush=True)
    summary = pd.DataFrame(stats)
    validation = pd.concat(audits, ignore_index=True)
    if out is not None:
        out = Path(out); out.mkdir(parents=True, exist_ok=True)
        tables = {'sampling_summary': summary, 'candidate_validation': validation}
        if population_audit is not None:
            tables = {'population_audit': population_audit, **tables}
        write_workbook(out, tables)
    if not summary.target_reached.all():
        failed = summary.loc[~summary.target_reached, ['database','sample','target']]
        raise ValueError('FDA-sized sample could not be completed. Inspect the inventory and sampling audits:\n'+failed.to_string(index=False))
    membership = pd.concat(members, ignore_index=True)
    keys = np.random.default_rng(cfg.sample_seed).permutation(
        np.array(sorted(membership[KEY].unique()), dtype=object))
    desc = pd.concat(frames)
    desc = desc.loc[~desc.index.duplicated(keep='first')].loc[keys, list(DESC)]
    if not np.isfinite(desc.to_numpy(float)).all():
        raise ValueError('Nonfinite descriptor survived candidate validation')
    assert membership.groupby('database').size().eq(n).all()
    assert not membership.duplicated(['database',KEY]).any()
    return {'keys':keys, 'membership':membership, 'descriptors':desc.to_numpy(float),
            'validated_fingerprints':payloads, 'candidate_validation':validation}, summary


def decode_binary(value, size):
    a = np.frombuffer(value.encode('ascii'), dtype=np.uint8)
    if len(a) != size or not np.isin(a, [48,49]).all():
        raise ValueError(f'Malformed {size}-bit fingerprint')
    return a-48


def decode_map4c(value):
    a = np.frombuffer(base64.b64decode(value, validate=True), dtype='<u4')
    if len(a) != BITS['MAP4C']:
        raise ValueError('MAP4C signature is not 2048 uint32 values')
    return a


def _read_candidate_fingerprints(fp, wanted, cfg):
    """Read first occurrences of selected keys; return decoded payloads and rejections.

    A refill may require another compressed-file pass. Keep accepted payloads
    in memory so the final integration never rereads them. Invalid first rows
    are remembered and cannot be replaced by later duplicates.
    """
    found, failures = {}, {}
    if not wanted:
        return found, failures
    pending = set(wanted)
    for chunk in pd.read_csv(fp, usecols=[KEY,'map4c_status',*FP_COL.values()], dtype=str,
                             keep_default_na=False, chunksize=cfg.chunksize):
        rows = chunk.loc[chunk[KEY].isin(pending)].drop_duplicates(KEY, keep='first')
        if rows.empty:
            continue
        payload_ok = fingerprint_payload_mask(rows)
        for row, valid in zip(rows.to_dict('records'), payload_ok):
            k = row[KEY]; pending.remove(k)
            if row['map4c_status'] != 'ok':
                failures[k] = 'invalid_fingerprint_status'
            elif not valid:
                failures[k] = 'invalid_fingerprint_payload'
            else:
                # Regex checks cover length/alphabet/padding before decoding.
                try:
                    found[k] = {r: decode_map4c(row[col]) if r=='MAP4C' else decode_binary(row[col],BITS[r])
                                for r,col in FP_COL.items()}
                except ValueError:
                    failures[k] = 'invalid_fingerprint_payload'
        if not pending:
            break
    failures.update({k:'missing_fingerprint' for k in pending})
    assert set(found).isdisjoint(failures) and set(found)|set(failures)==wanted
    return found, failures


def load_sampled_fingerprints(root, sample, cfg):
    """Integrate cached validated encodings without another fingerprint-file pass.

    Shared identities retain their memberships and one encoding. Conflicting
    encodings across databases are an upstream integrity error, not a reason
    to silently substitute another molecule.
    """
    union = sorted(sample['keys'])
    index = {k:i for i,k in enumerate(union)}
    arrays = {r: np.empty((len(union), BITS[r]), dtype=np.uint32 if r=='MAP4C' else np.uint8) for r in BITS}
    seen = np.zeros(len(union), bool)
    for db in DB:
        found = sample['validated_fingerprints'][db]
        for k, encodings in found.items():
            j = index[k]
            for r, a in encodings.items():
                if seen[j] and not np.array_equal(arrays[r][j],a):
                    raise ValueError(f'{db}: inconsistent {r} for shared identity {k}')
                arrays[r][j] = a
            seen[j] = True
    if not seen.all():
        raise ValueError('Missing sampled identities after fingerprint integration')
    print(f'Integrated {len(union):,} validated fingerprint identities (cached payloads)', flush=True)
    return index, arrays


def representation(sample, rep, index, arrays):
    if rep == 'Descriptors':
        return sample['descriptors']
    return arrays[rep][[index[k] for k in sample['keys']]]


# Joint feature refinement is fitted on the pooled, balanced sample.


def refine_features(x, rep, threshold, dominance_threshold=.99, binary_dominance_threshold=.99):
    """Fit one joint mask on the primary pooled unique structures.

    Descriptors: modal-value dominance >= threshold, then greedy |Pearson r|.
    Binary features: modal-value dominance >= binary threshold, then |Pearson r| pruning.
    For categorical MinHash positions, remove constants and exact redundant
    equality partitions only; hash integer magnitudes have no chemical meaning.
    """
    if not 0 < threshold <= 1:
        raise ValueError('Correlation threshold must be in (0,1]')
    if not all(0.5 < t <= 1 for t in (dominance_threshold,binary_dominance_threshold)):
        raise ValueError('Dominance thresholds must be in (0.5,1]')
    if not np.isfinite(x).all():
        raise ValueError(f'{rep}: nonfinite features must be resolved before refinement')
    labels = list(DESC) if rep=='Descriptors' else list(range(x.shape[1]))
    scaler = StandardScaler().fit(x) if rep=='Descriptors' else None
    variable = np.any(x != x[0], axis=0)
    reason = {i: ('constant', None) for i in np.flatnonzero(~variable)}
    # Modal equality is evaluated on exact, unscaled values. Every row is a
    # distinct pooled structure with complete features. Binary bits use counts.
    if rep in ('MACCS','ECFP4','ECFP6'):
        ones = x.sum(axis=0, dtype=np.int64)
        modal_counts = np.maximum(ones, len(x)-ones)
        cutoff = binary_dominance_threshold
    else:
        modal_counts = np.array([np.unique(x[:, i], return_counts=True)[1].max()
                                 for i in range(x.shape[1])])
        cutoff = dominance_threshold if rep=='Descriptors' else None
    dominance = modal_counts / len(x)
    if cutoff is not None:
        near_constant = variable & (dominance >= cutoff)
        reason.update({i: ('dominant_value', None) for i in np.flatnonzero(near_constant)})
        variable = variable & ~near_constant
    cols = np.flatnonzero(variable)
    kept = []
    if rep == 'MAP4C':
        partitions = {}
        for i in cols:
            # Canonicalize categories by their first occurrence, independent of hash values.
            _, first, inv = np.unique(x[:,i], return_index=True, return_inverse=True)
            code = np.argsort(np.argsort(first))[inv].astype(np.int32).tobytes()
            if code in partitions:
                reason[i] = ('identical_equality_partition', partitions[code])
            else:
                partitions[code] = i; kept.append(i)
    elif len(cols):
        z = x[:,cols].astype(np.float64)
        std = z.std(axis=0)
        z = (z-z.mean(axis=0))/std
        corr = np.abs(z.T@z/len(z))
        # Retain declared descriptor order; binary bits favor larger variance.
        order = np.arange(len(cols)) if rep=='Descriptors' else np.argsort(-std, kind='stable')
        chosen = []
        for j in order:
            conflict = next((h for h in chosen if corr[j,h] > threshold), None)
            if conflict is None:
                chosen.append(j); kept.append(cols[j])
            else:
                reason[cols[j]] = ('high_abs_pearson', cols[conflict])
    kept = np.array(sorted(kept), dtype=int)
    if len(kept) < 2:
        raise ValueError(f'{rep}: fewer than two informative features')
    for i in kept: reason[i] = ('retained', None)
    report = pd.DataFrame([{'representation':rep, 'feature':labels[i], 'decision':reason[i][0],
                            'redundant_with':labels[reason[i][1]] if reason[i][1] is not None else ''}
                           for i in range(len(labels))])
    if scaler is not None:
        report['center'] = scaler.mean_; report['scale'] = scaler.scale_
    report['modal_count'] = modal_counts
    report['modal_fraction'] = dominance
    report['dominance_threshold'] = cutoff if cutoff is not None else np.nan
    report['n_observations'] = len(x)
    return {'kept':kept, 'scaler':scaler, 'report':report}


def transform(x, refinement):
    full = refinement['scaler'].transform(x) if refinement['scaler'] is not None else x
    return full, full[:,refinement['kept']]


def distances(x, rep, block=256, threads=1):
    """Exact pairwise distances on the sampled pool; float32 storage, blocked work.

    Euclidean for standardized descriptors, binary Jaccard, and categorical
    Hamming (1 - positional MinHash agreement). No hash magnitudes are used.
    """
    n = len(x); d = np.empty((n,n),np.float32)
    if rep in ('MACCS','ECFP4','ECFP6'):
        y = x.astype(np.float32); counts = y.sum(axis=1)
        for start in range(0,n,block):
            end=min(start+block,n)
            inter = y[start:end]@y.T
            union = counts[start:end,None]+counts[None,:]-inter
            sim = np.divide(inter,union,out=np.ones_like(inter),where=union>0)
            d[start:end] = 1-sim
    else:
        # float64 represents every uint32 exactly; cdist hamming tests equality.
        y = np.asarray(x,dtype=np.float64)
        metric = 'hamming' if rep=='MAP4C' else 'euclidean'
        # SciPy's distance kernels release the GIL; disjoint output blocks
        # permit bounded threading without copying the complete matrix.
        def distance_block(start):
            end=min(start+block,n)
            d[start:end] = cdist(y[start:end],y,metric=metric)
        with ThreadPoolExecutor(max_workers=threads) as pool:
            list(pool.map(distance_block, range(0,n,block)))
    np.fill_diagonal(d,0)
    if not np.isfinite(d).all() or d.min() < 0:
        raise ValueError('Invalid distance matrix')
    return d


def pair_indices(n, count, seed):
    """Uniform distinct unordered pairs without constructing the triangle."""
    total=n*(n-1)//2
    ranks=np.random.default_rng(seed).choice(total,min(count,total),replace=False)
    starts=np.arange(n,dtype=np.int64)*(2*n-np.arange(n,dtype=np.int64)-1)//2
    i=np.searchsorted(starts,ranks,side='right')-1
    j=i+1+ranks-starts[i]
    return i,j


def rank_reference(d, anchors):
    """Rank all other molecules for selected anchors; deterministic stable ties."""
    a=d[anchors].copy(); a[np.arange(len(anchors)),anchors]=np.inf
    order=np.argsort(a,axis=1,kind='stable')
    ranks=np.empty(order.shape,np.int32)
    np.put_along_axis(ranks,order,np.arange(1,d.shape[0]+1,dtype=np.int32)[None,:],axis=1)
    return order,ranks,a


def quality(ref, low, ks, rows=None):
    """Exact anchor-averaged trustworthiness, continuity and k-NN recall.

    Reference ranks are over all n-1 other molecules, not just anchors.
    Stable index ordering resolves ties; report boundary ties as a diagnostic.
    """
    hi_order,hi_rank,hi_d = ref; lo_order,lo_rank,lo_d = low
    if rows is not None:
        hi_order,hi_rank,hi_d = hi_order[rows],hi_rank[rows],hi_d[rows]
        lo_order,lo_rank,lo_d = lo_order[rows],lo_rank[rows],lo_d[rows]
    m,n=hi_rank.shape
    result=[]
    for k in ks:
        if not 0<k<n/2: raise ValueError(f'Invalid k={k} for n={n}')
        hi=hi_order[:,:k]; lo=lo_order[:,:k]
        rhi=np.take_along_axis(hi_rank,lo,axis=1); rlo=np.take_along_axis(lo_rank,hi,axis=1)
        norm=2/(m*k*(2*n-3*k-1))
        t=1-norm*np.maximum(rhi-k,0).sum()
        c=1-norm*np.maximum(rlo-k,0).sum()
        overlap=(rhi<=k).mean()
        tied=np.isclose(hi_d[np.arange(m),hi_order[:,k-1]],hi_d[np.arange(m),hi_order[:,k]],rtol=0,atol=1e-8).mean()
        result.append(dict(k=k,trustworthiness=float(t),continuity=float(c),knn_recall=float(overlap),
                           boundary_tie_fraction=float(tied),score=float((t+c+overlap)/3)))
    return result


def rho(a,b):
    if np.ptp(a)==0 or np.ptp(b)==0: return np.nan
    return float(spearmanr(a,b).statistic)


def candidates(cfg,n):
    yield 'PCA',{}
    for p,l in itertools.product(cfg.tsne_perplexities,cfg.tsne_learning_rates):
        if p<n: yield 't-SNE',{'perplexity':p,'learning_rate':l}
    for k,m in itertools.product(cfg.umap_neighbors,cfg.umap_min_dist):
        if 2<=k<n: yield 'UMAP',{'n_neighbors':k,'min_dist':m}


def embed(x,d,rep,method,params,seed,cfg,threads=None):
    """Fit one reproducible candidate. Suppress only the two known warnings."""
    threads = cpu_budget(cfg) if threads is None else threads
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=FutureWarning,
                                message=r"'force_all_finite' was renamed to 'ensure_all_finite'.*",
                                module=r'sklearn\.utils\.deprecation')
        warnings.filterwarnings('ignore', category=UserWarning,
                                message=r'using precomputed metric; inverse_transform will be unavailable.*',
                                module=r'umap\.umap_')
        if method=='PCA':
            if rep=='MAP4C':
                # Normalized linear kernel on implicit position-specific one-hot vectors.
                z=KernelPCA(n_components=2,kernel='precomputed',eigen_solver='randomized',random_state=seed).fit_transform(1-d)
            else:
                z=PCA(n_components=2,svd_solver='randomized',random_state=seed).fit_transform(x)
        elif method=='t-SNE':
            z=TSNE(n_components=2,metric='precomputed',init='random',method='barnes_hut',
                   max_iter=cfg.tsne_iterations,random_state=seed,n_jobs=threads,**params).fit_transform(d.copy())
        elif method=='UMAP':
            import umap
            # Seeded UMAP is single-job; independent configurations run in parallel.
            # Inverse transforms are not required for this visualization study.
            z=umap.UMAP(n_components=2,metric='precomputed',init='random',random_state=seed,
                        n_jobs=1,n_epochs=cfg.umap_epochs,verbose=False,**params).fit_transform(d.copy())
        else: raise ValueError(method)
    if z.shape!=(len(x),2) or not np.isfinite(z).all():
        raise ValueError(f'{rep}/{method}: invalid embedding')
    return z


def _fit_candidate(x, d, rep, method, params, cfg, threads):
    """Process-safe independent fit; the parent owns logging and output files."""
    start = time.perf_counter()
    with threadpool_limits(limits=threads):
        z = embed(x,d,rep,method,params,cfg.embedding_seed,cfg,threads=threads)
    return method, params, z, time.perf_counter()-start


def candidate_fits(x,d,rep,grid,cfg):
    """Bound process parallelism; memory-map large read-only arrays via joblib.

    Each candidate receives a private copy only where a library may mutate the
    distance matrix. Keep one representation in memory at a time; control peak
    memory by reducing embedding_workers. JOBLIB_TEMP_FOLDER can point to scratch.
    """
    workers, inner = worker_plan(cfg, len(grid))
    print(f'{rep}: {len(grid)} candidates | seed {cfg.embedding_seed} | '
          f'{workers} fit worker(s), {inner} thread(s)/worker', flush=True)
    if workers == 1:
        for method, params in grid:
            yield _fit_candidate(x,d,rep,method,params,cfg,inner)
    else:
        with parallel_config(backend='loky', inner_max_num_threads=inner):
            with Parallel(n_jobs=workers, return_as='generator_unordered',
                          max_nbytes='10M', mmap_mode='r', pre_dispatch=workers,
                          batch_size=1) as pool:
                yield from pool(delayed(_fit_candidate)(x,d,rep,m,p,cfg,inner) for m,p in grid)


def cross_database(d,z,sample,rep):
    """Post-selection descriptive directional nearest-reference distances.

    Exclude identical structures from the target set for each query. Values
    depend on reference sample size and metric; do not compare raw magnitudes
    across representations or treat proximity as chemical identity overlap.
    """
    keys=sample['keys']; members=sample['membership']; idx={k:i for i,k in enumerate(keys)}
    groups={db:np.array([idx[k] for k in members.loc[members.database.eq(db),KEY]]) for db in DB}
    rows=[]
    for a,b in itertools.permutations(DB,2):
        ia,ib=groups[a],groups[b]
        h=d[np.ix_(ia,ib)].copy(); l=cdist(z[ia],z[ib]); same=ia[:,None]==ib[None,:]
        h[same]=np.inf; l[same]=np.inf
        ok=np.isfinite(h.min(axis=1))
        # Per-query nearest target under high-dimensional versus 2D geometry.
        lo=np.argmin(l[ok],axis=1)
        is_nearest=np.isclose(h[ok][np.arange(len(lo)),lo],h[ok].min(axis=1),rtol=0,atol=1e-8)
        rows.append(dict(representation=rep,query_database=a,reference_database=b,
                         query_n=int(ok.sum()),reference_n=len(ib),median_hd_nearest=float(np.median(h[ok].min(axis=1))) if ok.any() else np.nan,
                         projected_nearest_is_hd_nearest=float(np.mean(is_nearest)) if ok.any() else np.nan))
    return rows


def benchmark_rep(sample,rep,index,arrays,refinement,cfg):
    """Select on tuning anchors only. Audit anchors are disjoint, but transductive.

    Both refined and original geometries are evaluated; only original scores
    enter the predefined selection rule. No database or annotation labels
    are accessed until after winner selection.
    """
    n=len(sample['keys']); maxk=max(cfg.ks)
    if n<=2*maxk or n<4: raise ValueError('Sample too small for k grid')
    full,x=transform(representation(sample,rep,index,arrays),refinement)
    with threadpool_limits(limits=cpu_budget(cfg)):
        d=distances(x,rep,threads=cpu_budget(cfg))
        original=d if x.shape[1]==full.shape[1] else distances(full,rep,threads=cpu_budget(cfg))
        a=min(cfg.anchors_per_split,n//2)
        anchors=np.random.default_rng(cfg.sample_seed+100).choice(n,2*a,replace=False)
        tune=slice(0,a); audit=slice(a,2*a)
        ref=rank_reference(d,anchors); raw=ref if original is d else rank_reference(original,anchors)
        pi,pj=pair_indices(n,cfg.n_pairs,cfg.sample_seed+101)
        pair_d=d[pi,pj]; pair_raw=original[pi,pj]
        distortion=quality(raw,ref,cfg.ks)
        filter_report=[dict(representation=rep,**r,pair_spearman=rho(pair_raw,pair_d)) for r in distortion]
        grid=list(candidates(cfg,n))
        # Collect only small 2D coordinate arrays while workers fit candidates;
        # score them after all fits finish to avoid competing for worker CPUs.
        fits=[]
        for method,params,z,elapsed in candidate_fits(x,d,rep,grid,cfg):
            fits.append((method,params,z,elapsed))
            name=method+' '+json.dumps(params,sort_keys=True)
            print(f'  Finished {rep} | {name} | {elapsed:.1f} s', flush=True)
        scores=[]; coords={}
        for method,params,z,elapsed in fits:
            name=method+' '+json.dumps(params,sort_keys=True)
            coords[name]=z
            ld=cdist(z[anchors],z).astype(np.float32)
            # Build ranks directly from rectangular anchor-to-all distances.
            ld[np.arange(len(anchors)),anchors]=np.inf
            order=np.argsort(ld,axis=1,kind='stable'); ranks=np.empty(order.shape,np.int32)
            np.put_along_axis(ranks,order,np.arange(1,n+1,dtype=np.int32)[None,:],axis=1)
            low=(order,ranks,ld)
            pd2=np.linalg.norm(z[pi]-z[pj],axis=1)
            correlations={'refined':rho(pair_d,pd2),'original':rho(pair_raw,pd2)}
            for geometry,reference in [('refined',ref),('original',raw)]:
                for split,rows in [('tuning',tune),('audit',audit)]:
                    for q in quality(reference,low,cfg.ks,rows):
                        scores.append(dict(representation=rep,candidate=name,method=method,
                                           parameters=json.dumps(params,sort_keys=True),seed=cfg.embedding_seed,geometry=geometry,split=split,
                                           n_structures=n,n_anchors=a,pair_spearman=correlations[geometry],
                                           elapsed_seconds=elapsed,**q))
        # Completion order can differ between parallel runs; exported ordering cannot.
        scores=pd.DataFrame(scores).sort_values(['candidate','geometry','split','k']).reset_index(drop=True)
        ranked=(scores.loc[(scores.geometry=='original')&(scores.split=='tuning')]
                .groupby(['candidate','method','parameters'],as_index=False).score.mean()
                .rename(columns={'score':'tuning_score'}).sort_values(['tuning_score','candidate'],ascending=[False,True]))
        winner=ranked.iloc[0]
        method_best=ranked.drop_duplicates('method').copy()
        winner_z=coords[winner.candidate]
        relations=cross_database(original,winner_z,sample,rep)
        # The same anchor identities/order are used across primary representations.
        return {'scores':scores,'ranked':ranked,'winner':winner.to_dict(),
                'method_best':method_best,'embeddings':{r.method:coords[r.candidate] for r in method_best.itertuples()},
                'winner_z':winner_z,'filter_report':pd.DataFrame(filter_report),'relations':pd.DataFrame(relations),
                'high_neighbors':raw[0][:,:maxk].copy(),'anchors':anchors.copy()}


def fit_refinements(sample, index, arrays, cfg):
    """Fit one shared feature mask for each representation."""
    with threadpool_limits(limits=cpu_budget(cfg)):
        return {rep: refine_features(representation(sample,rep,index,arrays),rep,
                                     cfg.correlation_threshold,cfg.descriptor_dominance_threshold,
                                      cfg.binary_dominance_threshold)
                for rep in REPS}


def feature_filter_summary(sample, index, arrays, refinements):
    """Count 95/99% modal features before pruning, and report zero binary vectors.

    The 95% column is a diagnostic only, not an extra model or the number of
    features that would survive a different correlation-pruning sequence.
    """
    rows = []
    for rep in REPS:
        r = refinements[rep]; t = r['report']; decisions = t.decision.value_counts()
        record = dict(representation=rep, original_features=len(t),
                      retained_features=len(r['kept']), removed_features=len(t)-len(r['kept']),
                      constant_removed=int(decisions.get('constant',0)),
                      dominant_value_removed=int(decisions.get('dominant_value',0)),
                      correlation_removed=int(decisions.get('high_abs_pearson',0)),
                      equality_partition_removed=int(decisions.get('identical_equality_partition',0)),
                      modal_ge_99pct=int(t.modal_fraction.ge(.99).sum()),
                      modal_ge_95pct=int(t.modal_fraction.ge(.95).sum()),
                      dominance_threshold=t.dominance_threshold.iloc[0])
        if rep in ('MACCS','ECFP4','ECFP6'):
            x = representation(sample,rep,index,arrays)
            original_zero = ~x.any(axis=1); refined_zero = ~x[:,r['kept']].any(axis=1)
            record.update(original_zero_vectors=int(original_zero.sum()),
                          refined_zero_vectors=int(refined_zero.sum()),
                          newly_zero_vectors=int((refined_zero & ~original_zero).sum()))
        rows.append(record)
    return pd.DataFrame(rows)


def select_main_panels(selected):
    """Show one descriptor view and one fingerprint view.

    Select the fingerprint with the highest original-geometry tuning score.
    Prefer a different projection method only in an exact score tie; no
    lower-scoring method is substituted for a representation's winner.
    """
    winners = selected.loc[selected.is_winner].copy()
    descriptor = winners.loc[winners.representation.eq('Descriptors')].iloc[0]
    fps = winners.loc[winners.representation.ne('Descriptors')].copy()
    fps['different_method'] = fps.method.ne(descriptor.method)
    fps = fps.sort_values(['tuning_score','different_method','representation'],
                          ascending=[False,False,True])
    main = ['Descriptors', fps.iloc[0].representation]
    out = winners.copy()
    out['figure'] = np.where(out.representation.isin(main), 'Figure 8', 'Figure S32')
    out['panel'] = out.representation.map({r:chr(97+i) for i,r in enumerate(main)})
    other = [r for r in REPS if r not in main]
    out.loc[out.figure.eq('Figure S32'),'panel'] = out.loc[out.figure.eq('Figure S32'),'representation'].map(
        {r:chr(97+i) for i,r in enumerate(other)})
    return main, other, out


def run_benchmark(sample,index,arrays,cfg,out,refinements=None):
    """Benchmark all methods and select configurations using tuning anchors."""
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    validate_config(cfg)
    refinements = fit_refinements(sample,index,arrays,cfg) if refinements is None else refinements
    primary={}; all_scores=[]; all_ranked=[]; all_filter=[]; all_rel=[]; decisions=[]; embeddings=[]; cross=[]
    for rep in REPS:
        refinement=refinements[rep]; decisions.append(refinement['report'])
        r=benchmark_rep(sample,rep,index,arrays,refinement,cfg)
        primary[rep]=r
        all_scores.append(r['scores'])
        all_ranked.append(r['ranked'].assign(representation=rep))
        all_filter.append(r['filter_report']); all_rel.append(r['relations'])
        for method,z in r['embeddings'].items():
            e=pd.DataFrame({KEY:sample['keys'],'x':z[:,0],'y':z[:,1]})
            e=e.merge(sample['membership'],on=KEY,validate='one_to_many')
            embeddings.append(e.assign(representation=rep,method=method,
                              is_winner=method==r['winner']['method'],seed=cfg.embedding_seed))
        print(f'Completed {rep}; selected {r["winner"]["candidate"]}',flush=True)
    for a,b in itertools.combinations(REPS,2):
        ra,rb=primary[a],primary[b]
        assert np.array_equal(ra['anchors'],rb['anchors'])
        for k in cfg.ks:
            val=np.mean([len(set(x[:k])&set(y[:k]))/k for x,y in zip(ra['high_neighbors'],rb['high_neighbors'])])
            cross.append(dict(representation_1=a,representation_2=b,k=k,high_dimensional_knn_overlap=float(val)))
    scores=pd.concat(all_scores,ignore_index=True); ranked=pd.concat(all_ranked,ignore_index=True)
    winner_rows=[]
    for rep,r in primary.items():
        for row in r['method_best'].itertuples():
            subset=scores[(scores.representation==rep)&(scores.candidate==row.candidate)&(scores.split=='audit')]
            original=subset.loc[subset.geometry.eq('original')]
            refined=subset.loc[subset.geometry.eq('refined')]
            winner_rows.append(dict(representation=rep,method=row.method,parameters=row.parameters,
                is_winner=row.candidate==r['winner']['candidate'],tuning_score=row.tuning_score,
                audit_score=original.score.mean(),seed=cfg.embedding_seed,
                trustworthiness=original.trustworthiness.mean(),continuity=original.continuity.mean(),
                knn_recall=original.knn_recall.mean(),pair_spearman=original.pair_spearman.mean(),
                refined_audit_score=refined.score.mean(),boundary_tie_fraction=original.boundary_tie_fraction.mean()))
    selected=pd.DataFrame(winner_rows)
    main,other,figure_selection=select_main_panels(selected)
    outputs={'embedding_scores':scores,'candidate_rankings':ranked,'selected_methods':selected,
             'figure_selection':figure_selection,
             'feature_decisions':pd.concat(decisions,ignore_index=True),
             'feature_filter_summary':feature_filter_summary(sample,index,arrays,refinements),
             'feature_geometry_preservation':pd.concat(all_filter,ignore_index=True),
             'cross_database_neighbors':pd.concat(all_rel,ignore_index=True),
             'cross_representation_neighbors':pd.DataFrame(cross),
             'embedding_coordinates':pd.concat(embeddings,ignore_index=True)}
    return primary,outputs



WORKBOOK = 'chemical_multiverse_summary.xlsx'
FIGURE_STEMS = ('Figure_8_chemical_multiverse', 'Figure_S32_chemical_multiverse',
                'Figure_S33_multiverse_diagnostics')


def publication_tables(population_audit, sampling_summary, outputs, k=30):
    """Construct the publication tables from full-precision analysis outputs.

    S7 has two blocks, S8 retains one tuning-selected configuration per method
    and representation (including nonwinning methods), and S9 is directional
    from Cuban-NPDB to the three references. No scientific calculation is
    changed by the publication formatting. Numeric cells remain numeric.
    """
    a = population_audit.merge(sampling_summary, on='database', validate='one_to_one')
    ac = ['database','descriptor_rows','descriptor_unique','candidates_tested',
          'rejected_candidates','sample']
    a = a.set_index('database').loc[list(DB)].reset_index()[ac].copy()
    a.loc[len(a)] = ['Total memberships', *a[ac[1:]].sum().tolist()]
    a.columns = ['Collection','Descriptor records','Unique identities','Candidates evaluated','Rejected','Final sample']
    geometry = outputs['feature_geometry_preservation']
    g = geometry.loc[geometry.k.eq(k), ['representation','knn_recall','pair_spearman']]
    b = outputs['feature_filter_summary'].merge(g,on='representation',validate='one_to_one')
    bc = ['original_features','retained_features','constant_removed','dominant_value_removed',
          'correlation_removed','equality_partition_removed','knn_recall','pair_spearman']
    b = b.set_index('representation').loc[list(REPS),bc].reset_index()
    b.columns = ['Representation','Original features','Retained','Constants removed','Dominant removed',
                 'Correlated removed','Equality partitions removed',f'{k}-NN recall','Spearman ρ']
    selected = outputs['selected_methods'].copy()
    selected['representation'] = pd.Categorical(selected.representation, REPS, ordered=True)
    selected['method'] = pd.Categorical(selected.method, ['PCA','t-SNE','UMAP'], ordered=True)
    selected = selected.sort_values(['representation','method'])
    def parameters(row):
        p = json.loads(row.parameters)
        if row.method == 't-SNE':
            rate = p['learning_rate']
            return f"perplexity={p['perplexity']}; learning rate={rate}"
        if row.method == 'UMAP':
            return f"n_neighbors={p['n_neighbors']}; min_dist={p['min_dist']}"
        return '—'
    c = selected[['representation','method','is_winner','tuning_score','audit_score',
                  'trustworthiness','continuity','knn_recall','pair_spearman']].copy()
    c['method'] = c.method.astype(str)
    c.loc[c.representation.eq('MAP4C') & c.method.eq('PCA'),'method'] = 'Kernel PCA'
    c.insert(2,'parameters', [parameters(r) for r in selected.itertuples()])
    c.columns = ['Representation','Method','Selected parameters','Selected overall','Tuning score','Audit score',
                 'Trustworthiness','Continuity','k-NN recall','Spearman ρ']
    neighbors = outputs['cross_database_neighbors']
    d = (neighbors.loc[neighbors.query_database.eq(DB[0])]
         .pivot(index='representation',columns='reference_database',values='median_hd_nearest')
         .loc[list(REPS),list(DB[1:])].reset_index())
    d.columns.name = None
    d = d.rename(columns={'representation':'Molecular representation'})
    d['Molecular representation'] = d['Molecular representation'].replace({'Descriptors':'Numerical descriptors'})
    assert len(c) == len(REPS)*selected.method.nunique()
    assert not c.duplicated(['Representation','Method']).any()
    assert c.groupby('Representation',observed=True)['Selected overall'].sum().eq(1).all()
    assert d[list(DB[1:])].notna().all().all()
    return {'Table_S7': (a,b), 'Table_S8': c, 'Table_S9': d}


def write_workbook(out, tables, publication=None):
    """Atomically replace the single workbook; do not generate summary CSVs.

    A sampling-stage workbook is available on candidate failure. On success,
    the complete workbook supersedes it. Full-precision values are retained;
    four-decimal number formatting is applied to publication metrics only.
    """
    out = Path(out); out.mkdir(parents=True,exist_ok=True)
    target = out/WORKBOOK
    temporary = out/('.'+WORKBOOK+'.tmp.xlsx')
    try:
        with pd.ExcelWriter(temporary,engine='xlsxwriter',engine_kwargs={
                'options':{'strings_to_formulas':False,'strings_to_urls':False}}) as writer:
            book = writer.book
            header = book.add_format({'bold':True,'bg_color':'#E6E6E6','bottom':1,'text_wrap':True,'valign':'vcenter'})
            title = book.add_format({'bold':True,'font_size':11})
            four = book.add_format({'num_format':'0.0000'})
            integer = book.add_format({'num_format':'#,##0'})
            bold = book.add_format({'bold':True})
            bold_four = book.add_format({'bold':True,'num_format':'0.0000'})
            def block(name, table, row=0, publication_table=False):
                table.to_excel(writer,sheet_name=name,startrow=row,index=False)
                ws = writer.sheets[name]
                for j,col in enumerate(table.columns):
                    ws.write(row,j,str(col),header)
                    lengths = table[col].astype(str).str.len()
                    width = min(55,max(13,len(str(col))+2,int(lengths.max())+2 if len(lengths) else 0))
                    fmt = None
                    if publication_table and pd.api.types.is_float_dtype(table[col]): fmt = four
                    if publication_table and pd.api.types.is_integer_dtype(table[col]): fmt = integer
                    ws.set_column(j,j,width,fmt)
                ws.set_row(row,30)
                return ws
            for name,table in tables.items():
                if len(table)>1_048_575:
                    raise ValueError(f'{name} exceeds Excel row capacity; export it as a compressed large table')
                ws = block(name,table)
                ws.freeze_panes(1,0)
                if len(table): ws.autofilter(0,0,len(table),len(table.columns)-1)
            if publication is not None:
                a,b = publication['Table_S7']
                ws = block('Table_S7',a,row=1,publication_table=True)
                ws.write(0,0,'(a) Molecular population and sampling',title)
                row = len(a)+4
                block('Table_S7',b,row=row,publication_table=True)
                ws.write(row-1,0,'(b) Feature refinement and original-space geometry',title)
                # Explicit formats are necessary because the two blocks share columns.
                for start,t in ((1,a),(row,b)):
                    for j,col in enumerate(t.columns):
                        for i,v in enumerate(t[col]):
                            if pd.api.types.is_float_dtype(t[col]): ws.write_number(start+i+1,j,float(v),four)
                            elif pd.api.types.is_integer_dtype(t[col]): ws.write_number(start+i+1,j,int(v),integer)
                for j in range(len(b.columns)): ws.set_column(j,j,26)
                ws.freeze_panes(2,1)
                c = publication['Table_S8']; ws = block('Table_S8',c,publication_table=True)
                ws.freeze_panes(1,2)
                for i,r in enumerate(c.itertuples(index=False,name=None),1):
                    if r[3]:
                        for j,v in enumerate(r):
                            if j>=4: ws.write_number(i,j,float(v),bold_four)
                            elif j==3: ws.write_boolean(i,j,bool(v),bold)
                            else: ws.write(i,j,str(v),bold)
                d = publication['Table_S9']; ws = block('Table_S9',d,publication_table=True)
                ws.freeze_panes(1,1)
                for i,r in enumerate(d.itertuples(index=False,name=None),1):
                    for j,v in enumerate(r[1:],1):
                        if v==min(r[1:]): ws.write_number(i,j,float(v),bold_four)
        temporary.replace(target)
    finally:
        if temporary.exists(): temporary.unlink()
    return target


def export_results(out, population_audit, sampling_summary, sample, outputs, cfg):
    """Write consolidated tabular results and the two large compressed exports."""
    out = Path(out); out.mkdir(parents=True,exist_ok=True)
    tables = {'population_audit':population_audit,'sampling_summary':sampling_summary,
              'candidate_validation':sample['candidate_validation'],
              **{name:t for name,t in outputs.items() if name!='embedding_coordinates'}}
    pub = publication_tables(population_audit,sampling_summary,outputs,k=30)
    for name,t in (('sample_memberships',sample['membership']),
                   ('embedding_coordinates',outputs['embedding_coordinates'])):
        t.to_csv(out/(name+'.csv.gz'),index=False)
    return write_workbook(out,tables,pub)


def plot_results(sample,primary,outputs,out):
    """Publication figures with identical axes across each representation's views."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    main,other,_=select_main_panels(outputs['selected_methods'])
    idx={k:i for i,k in enumerate(sample['keys'])}
    groups={db:np.array([idx[k] for k in sample['membership'].loc[
        sample['membership'].database.eq(db),KEY]]) for db in DB}
    membership=sample['membership']
    order=np.random.default_rng(42).permutation(len(membership))
    combined=membership.iloc[order]
    rows=np.array([idx[k] for k in combined[KEY]])
    legend=[Line2D([0],[0],marker='o',ls='',color=PALETTE[d],label=d,markersize=5) for d in DB]
    legend.append(Line2D([0],[0],marker='o',ls='',color='#bcbcbc',label='Other databases',markersize=5))
    def save(fig,name):
        fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight')
        fig.savefig(out/(name+'.pdf'),bbox_inches='tight')
        plt.close(fig)
    def draw(ax,z,highlight,title,lim,big=False):
        if highlight is None:
            ax.scatter(z[rows,0],z[rows,1],c=combined.database.map(PALETTE).tolist(),
                       s=5 if big else 3,alpha=.72,linewidths=0,rasterized=True)
        else:
            fg=groups[highlight]
            bg=np.setdiff1d(np.arange(len(z)),fg)
            ax.scatter(z[bg,0],z[bg,1],c='#bcbcbc',s=5 if big else 3,alpha=.45,
                       linewidths=0,rasterized=True)
            ax.scatter(z[fg,0],z[fg,1],c=PALETTE[highlight],s=7 if big else 4,alpha=.85,
                       linewidths=0,rasterized=True)
        ax.set(xlim=lim[0],ylim=lim[1],xticks=[],yticks=[])
        ax.set_aspect('equal',adjustable='box')
        ax.set_title(title,fontsize=9 if big else 8,pad=3)
    def multipanel(reps,name):
        # One rectangular row per representation, with a large square and four small squares.
        fig=plt.figure(figsize=(9,4.35*len(reps)+.5),layout='constrained')
        outer=fig.add_gridspec(len(reps)+1,1,height_ratios=[1]*len(reps)+[.09])
        for i,rep in enumerate(reps):
            r=primary[rep]; z=r['winner_z']
            center=(z.max(axis=0)+z.min(axis=0))/2
            radius=max(float(np.ptp(z,axis=0).max())*.53,1e-6)
            lim=[(v-radius,v+radius) for v in center]
            row=outer[i].subgridspec(1,2,width_ratios=[1,1.08],wspace=.06)
            left=fig.add_subplot(row[0])
            right=row[1].subgridspec(2,2,wspace=.06,hspace=.08)
            draw(left,z,DB[0],f'{rep} | {r["winner"]["method"]} — Cuban-NPDB',lim,True)
            left.text(-.03,1.04,f'{chr(97+i)})',transform=left.transAxes,
                      fontsize=12,fontweight='bold',ha='right',va='bottom')
            for j,db in enumerate([*DB[1:],None]):
                ax=fig.add_subplot(right[j//2,j%2])
                draw(ax,z,db,db or 'All databases',lim)
        leg=fig.add_subplot(outer[-1]); leg.axis('off')
        leg.legend(handles=legend,loc='center',ncol=3,frameon=False,fontsize=8)
        save(fig,name)
    with plt.rc_context({'font.size':9,'axes.spines.top':True,'axes.spines.right':True,
                         'axes.linewidth':.6,'pdf.fonttype':42}):
        multipanel(main,'Figure_8_chemical_multiverse')
        multipanel(other,'Figure_S32_chemical_multiverse')
        # Figure S33: benchmark fidelity (a) and original-space neighborhood agreement (b).
        selected=outputs['selected_methods']
        fig=plt.figure(figsize=(8,9.2),layout='constrained')
        grid=fig.add_gridspec(2,1,height_ratios=[1,1.3])
        ax=fig.add_subplot(grid[0])
        ax.set_title('a)',loc='left',fontweight='bold',fontsize=12)
        for i,method in enumerate(('PCA','t-SNE','UMAP')):
            t=selected.loc[selected.method.eq(method)].set_index('representation').reindex(REPS)
            if t.audit_score.notna().any():
                ax.bar(np.arange(len(REPS))+(i-1)*.25,t.audit_score,width=.24,label=method,
                       color=('#b5b5b5','#667788','#323f4b')[i])
        ax.set_xticks(range(len(REPS)),REPS)
        ax.set_ylim(0,1); ax.set_ylabel('Original-space audit preservation score')
        ax.legend(frameon=False)
        t=outputs['cross_representation_neighbors']; k=sorted(t.k.unique())[len(t.k.unique())//2]
        a=np.eye(len(REPS))
        for row in t.loc[t.k.eq(k)].itertuples():
            i,j=REPS.index(row.representation_1),REPS.index(row.representation_2)
            a[i,j]=a[j,i]=row.high_dimensional_knn_overlap
        ax=fig.add_subplot(grid[1])
        ax.set_title('b)',loc='left',fontweight='bold',fontsize=12)
        im=ax.imshow(a,vmin=0,vmax=1,cmap='Blues')
        ax.set_xticks(range(len(REPS)),REPS,rotation=35,ha='right')
        ax.set_yticks(range(len(REPS)),REPS)
        for i,j in itertools.product(range(len(REPS)),repeat=2):
            ax.text(j,i,f'{a[i,j]:.2f}',ha='center',va='center',color='white' if a[i,j]>.6 else 'black')
        fig.colorbar(im,ax=ax,label=f'Original-space {k}-NN overlap')
        save(fig,'Figure_S33_multiverse_diagnostics')


def metadata(root,cfg,provenance,sample,outputs,out):
    packages={}
    for p in ('numpy','pandas','scipy','scikit-learn','umap-learn','matplotlib','threadpoolctl','joblib','rdkit','xlsxwriter'):
        try: packages[p]=version(p)
        except PackageNotFoundError: packages[p]=None
    main,other,_=select_main_panels(outputs['selected_methods'])
    dump_json(Path(out)/'analysis_metadata.json',{
        'workflow_version':WORKFLOW_VERSION,'configuration':asdict(cfg),'python':platform.python_version(),'packages':packages,
        'inputs':provenance,'module_sha256':sha256(Path(__file__)),
        'sample_memberships':len(sample['membership']),'unique_structures':len(sample['keys']),
        'sample_per_database':sample['membership'].groupby('database').size().to_dict(),
        'main_representations':main,'supplementary_representations':other,
        'summary_workbook':WORKBOOK,'figure_stems':FIGURE_STEMS,
        'selection':'Mean original-space tuning trustworthiness, continuity and kNN recall across k; lexical candidate tie-break; one fixed embedding seed',
        'parallelism':{'effective_cpu_budget':cpu_budget(cfg),'max_embedding_workers':min(cfg.embedding_workers,cpu_budget(cfg)),
                       'max_io_workers':min(cfg.io_workers,cpu_budget(cfg)), 'backend':'joblib loky; bounded reader threads'},
        'identities':'Exact sugar-removed stereochemistry-aware SMILES; retain first occurrence within database; validate sampled candidates and replenish without replacement; preserve shared memberships and one coordinate per sampled unique structure',
        'feature_refinement':'Exact raw-value modal fraction >= configured threshold for descriptors and binary fingerprints, then greedy absolute Pearson pruning; MAP4C constants and identical equality partitions only; original-space reference remains unfiltered; 95% counts diagnostic only',
        'sampling':'Full deduplicated FDA target; uniform draws from deduplicated descriptor identities, followed by candidate-only finite descriptor, SMILES and first-occurrence fingerprint checks; replenish without replacement; rates refer to tested candidates only',
        'hash_semantics':'MAP4C positional agreement, not numeric hash distance',
        'quality_reference':'Original and refined distances assessed; original tuning scores select models. Audit anchors remain transductive.'})


def run(root,cfg=Config()):
    """Command-line equivalent to the notebook's progressive cells."""
    root=Path(root).resolve()
    out=root/OUTPUT_DIR; out.mkdir(parents=True,exist_ok=True)
    validate_config(cfg)
    populations,audit,provenance=load_populations(root,cfg)
    write_workbook(out, {'population_audit':audit})
    sample,summary=make_sample(populations,cfg,root,out=out,population_audit=audit)
    del populations  # Release full descriptor populations before fitting.
    sample['membership'].to_csv(out/'sample_memberships.csv.gz',index=False)
    index,arrays=load_sampled_fingerprints(root,sample,cfg)
    primary,outputs=run_benchmark(sample,index,arrays,cfg,out)
    export_results(out,audit,summary,sample,outputs,cfg)
    plot_results(sample,primary,outputs,out/'figures')
    metadata(root,cfg,provenance,sample,outputs,out)
    return primary,outputs


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--threads', type=int, default=Config.threads, help='Total CPU budget')
    parser.add_argument('--workers', type=int, default=Config.embedding_workers, help='Concurrent embedding fits; reduce for limited memory')
    parser.add_argument('--io-workers', type=int, default=Config.io_workers, help='Concurrent database readers')
    args=parser.parse_args()
    run(args.root, Config(threads=args.threads, embedding_workers=args.workers, io_workers=args.io_workers))
