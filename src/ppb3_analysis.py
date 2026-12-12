"""Cuban-NPDB: reproducible post-processing of supplied PPB3 predictions.

No network calls, model inference, experimental activity retrieval or molecular
standardization. The analytical key is the retained stereochemistry-aware sugar-processed
SMILES. Prediction rows are restricted to current UUIDs; submitted structures
are retained in memory without a structural-equality gate. RDKit is used only for optional
nearest-neighbor structural comparisons. No new molecular standardization.
Darsaraee et al., JCIM 2026, 66, 2466–2473, doi:10.1021/acs.jcim.6c00299.
Requires Python >=3.10, RDKit, pandas, numpy, scipy, matplotlib>=3.7, xlsxwriter, tabulate.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Mapping, Sequence, Any
import hashlib
import importlib.metadata as md
import json
import platform
import re
import warnings
import textwrap

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu
import matplotlib.pyplot as plt
from functools import lru_cache
from rdkit import Chem, rdBase

VERSION = '1.5.0'
KEY = 'sugar_removed_curated_smiles'
ID = 'id'
TARGET = 'Target_ID'
SCORE = 'Confidence_Score'
META = ['Target_Name', 'Target_Organism', 'Target_Type', 'Protein_Class']
NATIVE = 'Native/endemic only'
INTRO = 'Introduced/cultivated only'
MIXED = 'Mixed native + introduced'
OTHER = 'Unresolved/other status'
NONE = 'No linked botanical record'
GROUPS = ['All Cuban-NPDB', 'Native/endemic associated', 'Endemic associated',
          NATIVE, INTRO, MIXED, OTHER, NONE, 'Strict native/endemic only']
MISSING = 'Unclassified/unknown'

# Exact normalized checklist labels; ambiguous strings are never substring-matched.
STATUS_MAP = {
    'endemic': 'endemic', 'native': 'native',
    'present but doubtfully native': 'doubtfully native', 'doubtfully native': 'doubtfully native',
    'naturalised': 'introduced', 'naturalized': 'introduced',
    'not native but possibly naturalised': 'introduced',
    'not native but possibly naturalized': 'introduced',
    'possibly naturalised': 'introduced', 'possibly naturalized': 'introduced',
    'frequent casual alien': 'introduced', 'rare casual alien': 'introduced',
    'casual alien': 'introduced', 'casual': 'introduced', 'introduced': 'introduced',
    'widely cultivated': 'cultivated', 'occasionally cultivated': 'cultivated',
    'cultivated': 'cultivated',
}
# Explicit conservative crosswalk. No inference from protein names; generic
# 'enzyme' is not equivalent to Ertl's 'other enzyme'; additions require documented ontology equivalence.
CLASS_MAP = {
    'kinase': 'kinase', 'protein kinase': 'kinase', 'kinases': 'kinase',
    'protease': 'protease', 'proteases': 'protease',
    'gpcr': 'gpcr', 'g protein-coupled receptor': 'gpcr',
    'g-protein coupled receptor': 'gpcr', 'g protein coupled receptor': 'gpcr',
    'g-protein-coupled receptor': 'gpcr', 'g protein-coupled receptors': 'gpcr',
    'ion channel': 'ion channel', 'ion channels': 'ion channel',
    'nuclear receptor': 'nuclear receptor', 'nuclear hormone receptor': 'nuclear receptor',
    'transporter': 'transporter', 'transporters': 'transporter',
    'other enzyme': 'other enzyme', 'phosphatase': 'phosphatase',
    'phosphodiesterase': 'phosphodiesterase', 'oxidoreductase': 'oxidoreductase',
    'ligase': 'ligase', 'hydrolase': 'hydrolase', 'transferase': 'transferase',
    'lyase': 'lyase', 'isomerase': 'isomerase', 'structural': 'structural',
    'epigenetic regulator': 'epigenetic regulator', 'transcription factor': 'transcription factor',
}
PROTEIN_TYPES = {'single protein', 'protein complex', 'protein complex group',
                 'protein family', 'protein-protein interaction', 'protein nucleic-acid complex',
                 'chimeric protein', 'selectivity group'}

@dataclass(frozen=True)
class Config:
    """Prespecified analytical thresholds, population anchors and validation policies."""
    valid: float = 0.2
    high: float = 0.8
    top_k: int = 20
    primary_model: str = 'Consensus'
    expected_structures: int | None = None
    expected_linked: int | None = None
    strict_predictions: bool = False
    strict_magic: bool = False
    top_plot: int = 10
    dpi: int = 450
    status_overrides: Mapping[str, str] = field(default_factory=dict)
    ppb_class_overrides: Mapping[str, str] = field(default_factory=dict)
    magic_class_overrides: Mapping[str, str] = field(default_factory=dict)
    # File is expected to contain the eligible checklist or a prefiltered table.
    # If rank filtering is required, set explicit accepted rank labels (incl. '').
    eligible_ranks: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not (0 <= self.valid < self.high <= 1):
            raise ValueError('Require 0 <= valid < high <= 1.')
        if self.top_k < 1 or self.top_plot < 1 or self.dpi < 300:
            raise ValueError('Invalid top_k/top_plot/dpi.')
        if any(v not in {'endemic','native','doubtfully native','introduced','cultivated','other'}
               for v in self.status_overrides.values()):
            raise ValueError('Invalid status override category.')


def norm(value: Any) -> str:
    """Normalize annotation labels, never chemical structure strings."""
    return ' '.join(str(value).strip().lower().split()) if pd.notna(value) else ''


def read_table(path: str | Path, required: Sequence[str]) -> pd.DataFrame:
    """Read CSV/TSV with literal identifiers and validate required headers."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    sep = '\t' if path.suffix.lower() == '.tsv' else ','
    df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False,
                     encoding='utf-8-sig', low_memory=False)
    df.columns = df.columns.str.strip()
    require(df, required, str(path))
    for c in df.columns:
        df[c] = df[c].str.strip()
    return df


def require(df: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    """Fail early on an unexpected schema."""
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f'{label}: missing columns {sorted(missing)}')
    if df.columns.duplicated().any():
        raise ValueError(f'{label}: duplicated column names')


def audit_row(stage: str, metric: str, value: Any, detail: str = '') -> dict:
    return dict(stage=stage, metric=metric, value=value, detail=detail)


def prepare_compounds(compounds: pd.DataFrame, cfg: Config,
                      aliases: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Construct the full structural universe and an ID-to-structure bridge.

    Optional aliases have columns id and sugar_removed_curated_smiles, e.g. the
    pre-deduplication standardized table. Only aliases mapping to a retained
    structure are usable. The full universe is never inferred from PPB3 rows.
    """
    require(compounds, [ID, KEY], 'compounds')
    if compounds.empty or (compounds[[ID, KEY]] == '').any().any():
        raise ValueError('Curated compounds must have nonempty IDs and SMILES.')
    bridge = compounds[[ID, KEY]].drop_duplicates()
    if aliases is not None:
        require(aliases, [ID, KEY], 'aliases')
        bridge = pd.concat([bridge, aliases.loc[~aliases[ID].isin(bridge[ID]), [ID, KEY]]], ignore_index=True).drop_duplicates()
    if (bridge[ID] == '').any() or (bridge[KEY] == '').any():
        raise ValueError('Alias bridge contains blank ID or SMILES.')
    conflict = bridge.groupby(ID)[KEY].nunique()
    if (conflict > 1).any():
        raise ValueError(f'ID maps to multiple structures: {conflict[conflict > 1].index[:5].tolist()}')
    retained = set(compounds[KEY])
    excluded = bridge[~bridge[KEY].isin(retained)]
    bridge = bridge[bridge[KEY].isin(retained)].sort_values(ID).reset_index(drop=True)
    universe = (compounds[[ID, KEY]].drop_duplicates().sort_values(ID)
                .drop_duplicates(KEY).rename(columns={ID:'representative_id'}))
    universe = universe.merge(bridge.groupby(KEY)[ID].nunique().rename('n_compound_ids'), on=KEY)
    universe = universe.sort_values(KEY).reset_index(drop=True)
    a = [audit_row('identity','curated_rows',len(compounds)),
         audit_row('identity','unique_structures',len(universe)),
         audit_row('identity','retained_ids_including_aliases',len(bridge)),
         audit_row('identity','alias_ids_outside_universe',len(excluded)),
         audit_row('identity','expected_structures',cfg.expected_structures)]
    return universe, bridge, pd.DataFrame(a)


def prepare_botany(universe: pd.DataFrame, bridge: pd.DataFrame, plants: pd.DataFrame,
                   links: pd.DataFrame, cfg: Config,
                   species_edges: pd.DataFrame | None = None,
                   species_status: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Assign occurrence status using documented plant identifiers and NP lineage.

    No reconstruction of species counts or enforcement of manuscript anchors is
    undertaken. Recognized status categories determine group membership; other
    statuses are recorded but do not veto a documented recognized association.
    'Only' means exclusive among recognized native/introduced associations,
    not proof of botanical exclusivity. Mixed associations remain separate.
    """
    require(plants,['__id','countrystatus'],'plants')
    require(links,['plant','np'],'links')
    status_map={**STATUS_MAP,**{norm(k):v for k,v in cfg.status_overrides.items()}}
    p=plants.copy()
    if 'country' in p: p=p[p.country.map(norm).eq('cuba')]
    p=p[p['__id'].ne('')].copy()
    p['status_raw']=p.countrystatus.map(norm)
    p['status_group']=p.status_raw.map(status_map).fillna('other')
    status_audit=p.groupby(['status_raw','status_group'])['__id'].nunique().rename('n_plant_ids').reset_index()
    # Ambiguous duplicate plant identifiers are not assigned a recognized status.
    lookup=p[['__id','status_raw','status_group']].drop_duplicates()
    conflict=lookup.groupby('__id').status_group.nunique()
    lookup.loc[lookup['__id'].isin(conflict[conflict.gt(1)].index),'status_group']='other'
    lookup=lookup.groupby('__id',as_index=False).agg(status_group=('status_group','first'),status_raw=('status_raw',lambda x:' | '.join(sorted(set(x)))))
    b=links[['plant','np']].drop_duplicates().merge(bridge,left_on='np',right_on=ID,how='left',validate='m:1')
    b=b.merge(lookup,left_on='plant',right_on='__id',how='left',validate='m:1')
    b['link_state']=np.select([b[KEY].isna(),b['__id'].isna()],['NP ID not mapped','Plant ID not mapped'],default='Linked')
    unresolved=b[b.link_state.ne('Linked')][['plant','np',KEY,'link_state']].copy()
    assoc=b[b.link_state.eq('Linked')][[KEY,'plant','status_raw','status_group','link_state']].drop_duplicates()
    assoc['species_key']=assoc.plant # plant record ID, not a normalized species count
    assoc['native_status']=assoc.status_group.isin(['native','endemic','doubtfully native'])
    assoc['introduced_status']=assoc.status_group.isin(['introduced','cultivated'])
    assoc['endemic_status']=assoc.status_group.eq('endemic')
    assoc['doubtful_native_status']=assoc.status_group.eq('doubtfully native')
    assoc['other_status']=assoc.status_group.eq('other')
    flags=['native_status','introduced_status','endemic_status','doubtful_native_status','other_status']
    u=universe.merge(assoc.groupby(KEY)[flags].any(),on=KEY,how='left')
    u=u.merge(assoc.groupby(KEY).plant.nunique().rename('n_linked_plant_records'),on=KEY,how='left')
    for col in flags: u[col]=u[col].eq(True)
    u['n_linked_plant_records']=u.n_linked_plant_records.fillna(0).astype(int)
    n,i,o=u.native_status,u.introduced_status,u.other_status
    u['origin_group']=np.select([n&i,n&~i,i&~n,o],[MIXED,NATIVE,INTRO,OTHER],default=NONE)
    u['strict_native_only']=u.origin_group.eq(NATIVE)&~u.doubtful_native_status
    audit=pd.DataFrame([audit_row('botany','taxon_method','Direct plant-ID occurrence status; recognized categories'),
        audit_row('botany','structures_with_linked_plant',int(u.n_linked_plant_records.gt(0).sum())),
        audit_row('botany','structures_with_recognized_status',int((n|i).sum())),
        audit_row('botany','unmapped_np_links',int(b[KEY].isna().sum())),
        audit_row('botany','unmapped_plant_links',int(b['__id'].isna().sum())),
        audit_row('botany','structures_with_other_status',int(o.sum()))])
    return u,assoc,unresolved,status_audit,audit

def memberships(universe: pd.DataFrame) -> pd.DataFrame:
    """Overlapping analytical memberships plus mutually exclusive origin groups."""
    parts = []
    masks = {'All Cuban-NPDB':pd.Series(True,index=universe.index),
             'Native/endemic associated':universe.native_status,
             'Endemic associated':universe.endemic_status,
             'Strict native/endemic only':universe.strict_native_only}
    for g in [NATIVE,INTRO,MIXED,OTHER,NONE]:
        masks[g]=universe.origin_group.eq(g)
    for g in GROUPS:
        parts.append(universe.loc[masks[g],[KEY]].assign(group=g))
    return pd.concat(parts,ignore_index=True)


@lru_cache(maxsize=200_000)
def canonical_identity(smiles: str) -> str | None:
    """Return RDKit canonical isomeric SMILES, without chemical normalization.

    Charges, isotopes, fragments, bond orders and assigned stereochemistry
    remain part of the key. Atom-map labels are retained; they are not silently
    stripped. Invalid or empty strings yield no comparable identity.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) if mol is not None else None


def load_alias_lineage(path: str | Path, compounds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Adapt the biodiversity lineage export (np_id or id) to the ID bridge.

    Unmapped/failed raw records are retained in the lineage audit, not assigned
    to a structure. Historical mappings outside the retained universe are skipped. Current UUIDs
    take precedence; known conflicting historical representatives are skipped. No identity is inferred from chemical similarity or names.
    """
    raw = read_table(path, [KEY])
    if ID not in raw and 'np_id' in raw:
        raw = raw.rename(columns={'np_id': ID})
    require(raw, [ID, KEY], 'lineage')
    raw = raw.copy()
    if (raw[ID] == '').any() or raw[ID].duplicated().any():
        raise ValueError('Lineage must contain exactly one nonempty record per raw NP ID.')
    blank = raw[KEY].map(norm).isin(['', 'nan', 'none', 'na', 'n/a'])
    if 'mapped' in raw:
        mapped = raw['mapped'].map(norm).isin(['true','1','yes'])
        if (mapped & blank).any() or (~mapped & ~blank).any():
            raise ValueError('Lineage mapped flag contradicts structural identity.')
    else:
        mapped = ~blank
    lookup = compounds.set_index(ID)[KEY].to_dict()
    retained = set(compounds[KEY])
    raw['lineage_state'] = np.where(mapped, 'Mapped', 'Excluded/unmapped in source')
    usable = mapped & raw[KEY].isin(retained)
    raw.loc[mapped & ~usable, 'lineage_state'] = 'Historical structure no longer retained'
    if 'representative_id' in raw:
        expected = raw['representative_id'].map(lookup)
        conflict = usable & expected.notna() & expected.ne(raw[KEY])
        raw.loc[conflict, 'lineage_state'] = 'Historical representative changed'
        usable &= ~conflict
    current = raw[ID].isin(lookup)
    raw.loc[current, 'lineage_state'] = 'Current UUID takes precedence'
    return raw.loc[usable & ~current, [ID, KEY]].copy(), raw


def resolve_query_rows(df: pd.DataFrame, bridge: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """Restrict provider rows to current compound UUIDs; preserve submitted SMILES.

    The caller supplies the current curated ID bridge (not historical aliases).
    UUID continuity is assumed based on the database revision history. The
    input structure is archived but does not gate assignment. Extra provider
    IDs are outside the current analysis population and are silently ignored.
    """
    require(df,[ID,KEY],'query rows')
    lookup=bridge.set_index(ID)[KEY]
    x=df[df[ID].isin(lookup.index)].copy().rename(columns={KEY:'input_smiles'})
    x[KEY]=x[ID].map(lookup)
    x['id_mapped_smiles']=x[KEY]
    x['query_join']='Current UUID'
    x['input_canonical_smiles']=None
    x['id_canonical_smiles']=None
    return x


def query_identity_audit(raw: pd.DataFrame, bridge: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """Archive accepted UUID–SMILES pairs; extra provider IDs are not QC failures."""
    x=resolve_query_rows(raw[[ID,KEY]],bridge,universe)
    return x.groupby(list(x.columns),dropna=False,sort=False).size().rename('n_prediction_rows').reset_index()


def missing_prediction_ids(raw: pd.DataFrame, bridge: pd.DataFrame, p: pd.DataFrame | None = None) -> pd.DataFrame:
    """List current IDs absent from the provider output, including shared structures.

    A missing UUID can share a structure with another returned UUID; this is
    distinct from a missing structure-level prediction. No extra IDs are flagged.
    """
    missing=bridge.loc[~bridge[ID].isin(raw[ID]),[ID,KEY]].copy()
    missing['structure_has_usable_prediction']=missing[KEY].isin(p[KEY]) if p is not None else False
    return missing.reset_index(drop=True)

def target_aliases(raw: pd.DataFrame) -> pd.DataFrame:
    """List source-supplied target labels keyed by ChEMBL target identifier.

    Alternative names are annotations, not evidence that separate ChEMBL IDs
    represent interchangeable biological targets.
    """
    if 'Target_Name' not in raw:
        return pd.DataFrame(columns=[TARGET,'Target_Name','n_rows'])
    x = raw[[TARGET,'Target_Name']].copy()
    x[TARGET] = x[TARGET].str.strip().str.upper()
    x = x[x[TARGET].str.fullmatch(r'CHEMBL\d+',na=False) & x.Target_Name.ne('')]
    return x.groupby([TARGET,'Target_Name']).size().rename('n_rows').reset_index()


def _mode_label(values: pd.Series) -> str:
    """Deterministic most frequent nonmissing value (lexicographic tie break)."""
    v = values[~values.map(norm).isin(['','unclassified','unknown','not known','nan','none','na','n/a'])]
    if v.empty:
        return MISSING
    counts = v.value_counts()
    return sorted(counts[counts.eq(counts.max())].index)[0]


def prepare_predictions(raw: pd.DataFrame, universe: pd.DataFrame, bridge: pd.DataFrame,
                        cfg: Config, model: str) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    """Clean one model's output; retain max score per structure-target, top K.

    Return normalized predictions (including subthreshold rows), a per-query
    row-status table, rejected rows, metadata conflict audit, and audit counts.
    Missing targets/scores are rejected. Empty/absent output is not inactivity.
    """
    require(raw,[ID,KEY,TARGET,SCORE],'PPB3')
    for col in raw.columns:
        if norm(col) in {'model','model_name','prediction_model'} and raw[col].map(norm).replace('',np.nan).nunique()>1:
            raise ValueError(f'{model}: input includes multiple model labels; separate model files before analysis.')
    x=resolve_query_rows(raw,bridge,universe)
    for c in META:
        if c not in x:
            x[c]=''
    x[TARGET]=x[TARGET].str.upper().str.strip()
    x['score_raw']=x[SCORE]
    x[SCORE]=pd.to_numeric(x[SCORE],errors='coerce')
    # Record row availability before rejecting malformed target data.
    matched=x[x[KEY].notna()].copy()
    x['rejection']=np.select([x[KEY].isna(),~x[SCORE].between(0,1),
                              ~x[TARGET].str.fullmatch(r'CHEMBL\d+',na=False)],
                             ['Unresolved query','Invalid confidence','Missing/invalid target ID'],default='')
    bad=x[x.rejection.ne('')].copy()
    good=x[x.rejection.eq('')].copy()
    # Normalize case of protein class and target type for stable aggregation.
    good['Protein_Class']=good.Protein_Class.map(norm)
    good['Target_Type']=good.Target_Type.str.upper().str.strip()
    # Metadata is a target property, not a row count. Count conflicts, retain
    # deterministic modal label from distinct query-target-metadata records.
    meta_source=good[[KEY,TARGET,*META]].drop_duplicates()
    catalog=meta_source.groupby(TARGET)[META].agg(_mode_label).reset_index()
    conflicts=[]
    for c in META:
        m=meta_source[~meta_source[c].map(norm).isin(['','unclassified','unknown','not known','nan','none','na','n/a'])]
        variants=m.groupby(TARGET)[c].agg(lambda s:' | '.join(sorted(set(s))))
        n=m.groupby(TARGET)[c].nunique()
        for t in n[n.gt(1)].index:
            conflicts.append({TARGET:t,'field':c,'n_labels':int(n[t]),'labels':variants[t]})
    conflict_df=pd.DataFrame(conflicts,columns=[TARGET,'field','n_labels','labels'])
    # Stable tie break; max within structure-target; retain input ID for trace.
    good=good.sort_values([KEY,SCORE,TARGET,ID],ascending=[True,False,True,True],kind='mergesort')
    unique=good.drop_duplicates([KEY,TARGET]).copy()
    unique['rank']=unique.groupby(KEY).cumcount()+1
    p=unique[unique['rank'].le(cfg.top_k)].copy()
    p=p.drop(columns=META).merge(catalog,on=TARGET,how='left',validate='m:1')
    p=p[[KEY,ID,'input_smiles','query_join','id_mapped_smiles','input_canonical_smiles','id_canonical_smiles',TARGET,*META,SCORE,'rank']+(['standard_inchi_key'] if 'standard_inchi_key' in p else [])]
    p['valid']=p[SCORE].ge(cfg.valid)
    p['high']=p[SCORE].ge(cfg.high)
    p['cs_eq_1']=p[SCORE].eq(1.0) # Exact numeric equality; no rounding/tolerance.
    rawcounts=matched.groupby(KEY).size().rename('n_raw_rows')
    goodcounts=good.groupby(KEY).size().rename('n_usable_rows')
    uniquecounts=unique.groupby(KEY).size().rename('n_unique_before_cap')
    q=universe[[KEY]].merge(rawcounts,on=KEY,how='left').merge(goodcounts,on=KEY,how='left').merge(uniquecounts,on=KEY,how='left')
    for c in ['n_raw_rows','n_usable_rows','n_unique_before_cap']:
        q[c]=q[c].fillna(0).astype(int)
    missing=missing_prediction_ids(raw,bridge,p)
    a=[audit_row(model,'current_ids_without_returned_rows',len(missing)),
       audit_row(model,'structures_without_returned_rows',int(q.n_raw_rows.eq(0).sum())),
       audit_row(model,'structures_without_usable_rows',int(q.n_usable_rows.eq(0).sum())),
       audit_row(model,'accepted_prediction_rows',len(x)),
       audit_row(model,'invalid_target_or_score_rows',len(bad)),
       audit_row(model,'duplicate_structure_target_rows_removed',len(good)-len(unique)),
       audit_row(model,'rows_removed_by_top_k',len(unique)-len(p))]
    return p,q,bad,conflict_df,pd.DataFrame(a)


def prepare_nn(raw: pd.DataFrame | None, bridge: pd.DataFrame, universe: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Optional nearest-neighbor table: id, SMILES, Tanimoto, optional target.

    Equal fingerprints are not necessarily identical molecular structures.
    A literal query/neighbor SMILES equality is reported separately, only if
    neighbor_smiles is supplied in the same standardized representation.
    """
    cols=[KEY,TARGET,'Tanimoto','fingerprint_match','literal_structure_match','neighbor_smiles','neighbor_chembl_id','fingerprint','neighbor_rank','canonical_structure_match','query_join']
    if raw is None:
        return pd.DataFrame(columns=cols),pd.DataFrame([audit_row('NN','provided',False)])
    require(raw,[ID,KEY,'Tanimoto'],'nearest neighbors')
    n=resolve_query_rows(raw,bridge,universe)
    n['Tanimoto']=pd.to_numeric(n.Tanimoto,errors='coerce')
    valid=n[KEY].notna()&n.Tanimoto.between(0,1)
    rejected=int((~valid).sum())
    n=n[valid].copy()
    if TARGET not in n: n[TARGET]=''
    n[TARGET]=n[TARGET].str.upper()
    if 'neighbor_smiles' not in n: n['neighbor_smiles']=''
    n['fingerprint_match']=n.Tanimoto.eq(1.)
    n['literal_structure_match']=n.neighbor_smiles.ne('')&n.neighbor_smiles.eq(n.input_smiles)
    for name in ['neighbor_chembl_id','fingerprint','neighbor_rank']:
        if name not in n: n[name]=''
    nc=n.neighbor_smiles.map(canonical_identity)
    n['canonical_structure_match']=nc.notna() & nc.eq(n.input_smiles.map(canonical_identity))
    return n[cols].drop_duplicates(),pd.DataFrame([audit_row('NN','provided',True),audit_row('NN','rejected_rows',rejected),audit_row('NN','usable_rows',len(n))])


def compound_summary(universe: pd.DataFrame,p: pd.DataFrame,q: pd.DataFrame,nn: pd.DataFrame,
                     cfg: Config) -> pd.DataFrame:
    """One row per structure, including no returned rows and zero valid targets."""
    c=universe.merge(q,on=KEY,validate='1:1')
    counts=p.groupby(KEY).agg(n_reported=(TARGET,'size'),n_valid=('valid','sum'),n_high=('high','sum'),
                              n_cs_eq_1=('cs_eq_1','sum'),max_cs=(SCORE,'max'))
    c=c.merge(counts,on=KEY,how='left',validate='1:1')
    for col in ['n_reported','n_valid','n_high','n_cs_eq_1']:
        c[col]=c[col].fillna(0).astype(int)
    c['has_returned_rows']=c.n_raw_rows.gt(0)
    c['has_usable_predictions']=c.n_reported.gt(0)
    c['has_valid']=c.n_valid.gt(0); c['has_high']=c.n_high.gt(0); c['has_cs_eq_1']=c.n_cs_eq_1.gt(0)
    c['high_without_cs_eq_1']=c.has_high & ~c.has_cs_eq_1
    c['valid_at_top_k_cap']=c.n_valid.eq(cfg.top_k); c['high_at_top_k_cap']=c.n_high.eq(cfg.top_k)
    c['output_state']=np.select([~c.has_returned_rows,~c.has_usable_predictions,~c.has_valid],
                                ['No returned rows','Returned but unusable','Usable, none valid'],default='At least one valid')
    if nn.empty:
        c['nn_checked']=False; c['nn_tanimoto_eq_1']=False; c['nn_literal_structure_match']=False
        c['max_nn_tanimoto']=np.nan; c['nn_canonical_structure_match']=False
    else:
        z=nn.groupby(KEY).agg(nn_tanimoto_eq_1=('fingerprint_match','any'),
                               nn_literal_structure_match=('literal_structure_match','any'),nn_canonical_structure_match=('canonical_structure_match','any'),max_nn_tanimoto=('Tanimoto','max'))
        c=c.merge(z,on=KEY,how='left',validate='1:1')
        c['nn_checked']=c.max_nn_tanimoto.notna()
        for col in ['nn_tanimoto_eq_1','nn_literal_structure_match','nn_canonical_structure_match']: c[col]=c[col].eq(True)
    assert (c.n_cs_eq_1<=c.n_high).all() and (c.n_high<=c.n_valid).all() and (c.n_valid<=c.n_reported).all()
    assert (c.n_reported<=cfg.top_k).all() and len(c)==len(universe)
    return c


def fraction(num: int | float, den: int | float) -> float:
    """Return NaN for an undefined proportion."""
    return float(num/den) if den else np.nan


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float,float]:
    """Wilson 95% score interval for a descriptive binomial proportion."""
    if n==0: return (np.nan,np.nan)
    p=k/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return (max(0.,center-half),min(1.,center+half))


def coverage_tables(c: pd.DataFrame, m: pd.DataFrame, p: pd.DataFrame,
                    cfg: Config) -> dict[str,pd.DataFrame]:
    """Coverage, counts and score distributions on full group denominators.

    Also report coverage among queries with usable rows to expose missingness.
    Score histograms are over retained query-target pairs, not molecules;
    maximum score distributions give equal weight to each scored molecule.
    """
    cm=m.merge(c,on=KEY,validate='m:1')
    pm=m.merge(p[[KEY,TARGET,SCORE,'valid','high','cs_eq_1']],on=KEY,how='inner',validate='m:m')
    cov=[]; richness=[]; hist=[]; scores=[]; states=[]
    bins=np.unique(np.r_[np.linspace(0,1,11),cfg.valid,cfg.high])
    for group in GROUPS:
        x=cm[cm.group.eq(group)]; xp=pm[pm.group.eq(group)]; n=len(x)
        n_use=int(x.has_usable_predictions.sum())
        for state in ['No returned rows','Returned but unusable','Usable, none valid','At least one valid']:
            k=int(x.output_state.eq(state).sum());states.append(dict(group=group,state=state,n=k,denominator=n,proportion=fraction(k,n)))
        for metric in ['has_returned_rows','has_usable_predictions','has_valid','has_high','has_cs_eq_1','high_without_cs_eq_1','valid_at_top_k_cap','high_at_top_k_cap','nn_checked','nn_tanimoto_eq_1','nn_literal_structure_match','nn_canonical_structure_match']:
            k=int(x[metric].sum()); lo,hi=wilson(k,n)
            den_checked=int(x.nn_checked.sum())
            cov.append(dict(group=group,metric=metric,n=k,denominator=n,proportion=fraction(k,n),
                            wilson_low=lo,wilson_high=hi,n_usable=n_use,
                            proportion_among_usable=fraction(int(x.loc[x.has_usable_predictions,metric].sum()),n_use),
                            nn_checked=den_checked,proportion_among_nn_checked=(fraction(k,den_checked) if metric.startswith('nn_') and metric!='nn_checked' else np.nan)))
        for threshold,col,flag in [(cfg.valid,'n_valid','valid'),(cfg.high,'n_high','high')]:
            values=x[col]; pos=values[values.gt(0)]; xx=xp.loc[xp[flag],SCORE]
            for cohort,v in [('all',values),('usable_rows',x.loc[x.has_usable_predictions,col]),('positive',pos)]:
                richness.append(dict(group=group,threshold=threshold,cohort=cohort,n=len(v),mean=v.mean(),std=v.std(),median=v.median(),q25=v.quantile(.25),q75=v.quantile(.75),min=v.min(),max=v.max(),n_zero=int(v.eq(0).sum()),n_cap=int(v.eq(cfg.top_k).sum())))
                for j in range(cfg.top_k+1):
                    k=int(v.eq(j).sum());hist.append(dict(group=group,threshold=threshold,cohort=cohort,n_targets=j,n_compounds=k,denominator=len(v),proportion=fraction(k,len(v))))
            scores.append(dict(group=group,distribution=f'pairs_ge_{threshold:g}',n=len(xx),mean=xx.mean(),std=xx.std(),median=xx.median(),q25=xx.quantile(.25),q75=xx.quantile(.75),min=xx.min(),max=xx.max()))
        for label,values in [('all_retained_pairs',xp[SCORE]),('maximum_per_scored_compound',x.max_cs.dropna()),('valid_pairs',xp.loc[xp.valid,SCORE]),('high_pairs',xp.loc[xp.high,SCORE])]:
            v=values.to_numpy(float); counts,_=np.histogram(v,bins=bins)
            for j,k in enumerate(counts):
                hist_label='[low, high]' if j==len(counts)-1 else '[low, high)'
                # Separate table for score bins (see return).
                scores.append(dict(group=group,distribution=label,bin_low=bins[j],bin_high=bins[j+1],bin_rule=hist_label,n=int(k),denominator=len(v),proportion=fraction(k,len(v))))
            scores.append(dict(group=group,distribution=label,n=len(v),mean=values.mean(),std=values.std(),median=values.median(),q25=values.quantile(.25),q75=values.quantile(.75),min=values.min(),max=values.max()))
    s=pd.DataFrame(scores)
    return {'Coverage':pd.DataFrame(cov),'Output_states':pd.DataFrame(states),'Richness_summary':pd.DataFrame(richness),
            'Richness_hist':pd.DataFrame(hist),'Score_summary':s[s.bin_low.isna()].drop(columns=['bin_low','bin_high','bin_rule','denominator','proportion']),
            'Score_hist':s[s.bin_low.notna()][['group','distribution','bin_low','bin_high','bin_rule','n','denominator','proportion']]}


def target_profiles(p: pd.DataFrame,m: pd.DataFrame,cfg: Config) -> pd.DataFrame:
    """Unique-structure prevalence and pair frequency for target categories.

    Distinct target IDs are counted separately even if their names coincide.
    Protein class frequency includes unknown explicitly; a protein-only view
    avoids using non-protein targets to inflate the unclassified protein bin.
    Proportions of compounds across categories need not sum to one.
    """
    den=m.groupby('group').size().to_dict(); rows=[]
    pp=m.merge(p,on=KEY,how='inner',validate='m:m')
    for threshold,flag in [(cfg.valid,'valid'),(cfg.high,'high')]:
        x=pp[pp[flag]]
        for level,col,subset in [('Target',TARGET,x),('Target type','Target_Type',x),
                                 ('Protein class (all targets)','Protein_Class',x),
                                 ('Protein class (protein targets)','Protein_Class',x[x.Target_Type.map(norm).isin(PROTEIN_TYPES)]),
                                 ('Organism','Target_Organism',x)]:
            z=subset.groupby(['group',col],dropna=False).agg(n_compounds=(KEY,'nunique'),n_pairs=(TARGET,'size'),
                                                           n_distinct_targets=(TARGET,'nunique'),median_cs=(SCORE,'median')).reset_index().rename(columns={col:'category'})
            if z.empty: continue
            z['level']=level; z['threshold']=threshold
            z['denominator']=z.group.map(den); z['prevalence']=z.n_compounds/z.denominator
            total=subset.groupby('group').size(); positive=subset.groupby('group')[KEY].nunique()
            z['n_pairs_in_level']=z.group.map(total); z['pair_fraction']=z.n_pairs/z.n_pairs_in_level
            z['n_positive_in_level']=z.group.map(positive);z['prevalence_among_level_positive']=z.n_compounds/z.n_positive_in_level
            if level=='Target':
                catalog=p[[TARGET,*META]].drop_duplicates(TARGET).rename(columns={TARGET:'category'})
                z=z.merge(catalog,on='category',how='left',validate='m:1')
            rows.append(z)
    columns=['group','category','n_compounds','n_pairs','n_distinct_targets','median_cs','level','threshold','denominator','prevalence','n_pairs_in_level','pair_fraction','n_positive_in_level','prevalence_among_level_positive',*META]
    return (pd.concat(rows,ignore_index=True).reindex(columns=columns)
            .sort_values(['threshold','group','level','n_compounds','category'],ascending=[True,True,True,False,True]) if rows else pd.DataFrame(columns=columns))


def bh(p: Sequence[float]) -> np.ndarray:
    """Benjamini–Hochberg correction, leaving unavailable tests NaN."""
    x=np.asarray(p,dtype=float); out=np.full(x.shape,np.nan)
    i=np.flatnonzero(np.isfinite(x));order=i[np.argsort(x[i])]
    if len(order): out[order]=np.minimum(1,np.minimum.accumulate((x[order]*len(order)/np.arange(1,len(order)+1))[::-1])[::-1])
    return out


def binary_test(a: int, na: int, b: int, nb: int) -> dict:
    """Two-sided Fisher test and risk difference (native minus introduced).

    Newcombe hybrid score interval for difference of independent proportions;
    sample OR may be infinite (zero-cell tables), retained as text on export.
    """
    pa,pb=fraction(a,na),fraction(b,nb)
    d=pa-pb
    lo_a,hi_a=wilson(a,na); lo_b,hi_b=wilson(b,nb)
    lo=d-np.sqrt((pa-lo_a)**2+(hi_b-pb)**2);hi=d+np.sqrt((hi_a-pa)**2+(pb-lo_b)**2)
    if na and nb:
        res=fisher_exact([[a,na-a],[b,nb-b]],alternative='two-sided');odds,pval=float(res.statistic),float(res.pvalue)
    else: odds=pval=np.nan
    return dict(n_native=na,n_intro=nb,k_native=a,k_intro=b,rate_native=pa,rate_intro=pb,risk_difference=d,
                rd_low=lo,rd_high=hi,odds_ratio=odds,p_value=pval)


def compare_origins(c: pd.DataFrame, p: pd.DataFrame, profiles: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Exploratory structure-level contrasts between disjoint origin groups.

    Primary: exclusive recognized occurrence groups among valid structures.
    Sensitivity: strict native and exclusion of exact-CS indicators. Fisher for prevalence; Mann–Whitney U for
    richness with rank-biserial effect size (positive = native higher).
    BH separately by contrast/cohort and metric family; no causal inference.
    """
    tests=[]; cat_tests=[]
    for contrast,mask_a in [('recognized_status',c.origin_group.eq(NATIVE)),('strict_native',c.strict_native_only)]:
        for cohort,mask in [('valid_only',c.has_valid),('valid_no_cs_eq_1',c.has_valid & ~c.has_cs_eq_1)]:
            a=c[mask&mask_a]; b=c[mask&c.origin_group.eq(INTRO)]
            na,nb=len(a),len(b)
            for threshold,metric,col in [(cfg.valid,'has_valid','n_valid'),(cfg.high,'has_high','n_high')]:
                common=dict(contrast=contrast,cohort=cohort,threshold=threshold)
                if threshold == cfg.high:
                    tests.append({**common,'metric':'high confidence among valid','test':'Fisher exact',**binary_test(int(a[metric].sum()),na,int(b[metric].sum()),nb)})
                x,y=a[col],b[col]
                if na and nb:
                    r=mannwhitneyu(x,y,alternative='two-sided',method='asymptotic'); u,pv=float(r.statistic),float(r.pvalue);rb=2*u/(na*nb)-1
                else:u=pv=rb=np.nan
                tests.append({**common,'metric':'distinct targets','test':'Mann–Whitney U','n_native':na,'n_intro':nb,
                              'median_native':x.median(),'median_intro':y.median(),'mean_native':x.mean(),'mean_intro':y.mean(),
                              'u_statistic':u,'rank_biserial':rb,'p_value':pv})
    df=pd.DataFrame(tests)
    df['q_value']=df.groupby(['contrast','cohort','metric'],dropna=False).p_value.transform(bh)
    # Full union of observed categories, zero-fill in the opposite cohort.
    # Profile tests use the same valid-prediction denominator as target_profiles.
    a=c[c.has_valid & c.origin_group.eq(NATIVE)];b=c[c.has_valid & c.origin_group.eq(INTRO)]
    for (threshold,level),g in profiles[profiles.group.isin([NATIVE,INTRO])].groupby(['threshold','level']):
        z=g.pivot(index='category',columns='group',values='n_compounds').fillna(0)
        for category,row in z.iterrows():
            cat_tests.append(dict(threshold=threshold,level=level,category=category,
                                  **binary_test(int(row.get(NATIVE,0)),len(a),int(row.get(INTRO,0)),len(b))))
    cats=pd.DataFrame(cat_tests,columns=['threshold','level','category','n_native','n_intro','k_native','k_intro','rate_native','rate_intro','risk_difference','rd_low','rd_high','odds_ratio','p_value'])
    cats['q_value']=cats.groupby(['level','threshold']).p_value.transform(bh)
    return df,cats.sort_values(['level','threshold','q_value','category'])


def split_labels(value: Any) -> list[str]:
    """Parse the pipe-separated labels supplied in the Magic Rings export."""
    return [s.strip() for s in str(value).split(' | ') if s.strip()] if pd.notna(value) else []


def parse_bool(value: Any) -> bool | None:
    """Distinguish missing/invalid boolean from a real negative annotation."""
    s=norm(value)
    return True if s in {'true','1','yes'} else False if s in {'false','0','no'} else None


def prepare_magic(raw: pd.DataFrame, universe: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    """Link Magic Rings on the exact chiral sugar-processed SMILES field.

    Parse aligned ring/class/flag triples from magic_ring_annotations instead
    of zipping separately deduplicated label lists. If triple annotations are
    absent or inconsistent, retain class-level fallback (not ring assignments).
    No UUID required; missing report rows remain unknown, not negative.
    """
    require(raw,[KEY,'contains_magic_ring','contains_active_magic_ring','active_target_classes'],'Magic Rings')
    x=raw.copy()
    if 'database' in x: x=x[x.database.map(norm).eq('cuban-npdb')]
    bad=x[~x[KEY].isin(universe[KEY])].copy()
    if cfg.strict_magic and len(bad): raise ValueError(f'{len(bad)} Magic Rings rows have no matching structure.')
    x=x[x[KEY].isin(universe[KEY])].copy()
    rows=[];issues=[];comp=[]
    for key,g in x.groupby(KEY,sort=True):
        flags=[parse_bool(v) for v in g.contains_active_magic_ring]
        allflags=[parse_bool(v) for v in g.contains_magic_ring]
        active=True if True in flags else False if flags and all(v is False for v in flags) else None
        anyring=True if True in allflags else False if allflags and all(v is False for v in allflags) else None
        observed=set();fallback=set();all_classes=set();active_motifs=set();all_motifs=set()
        for _,r in g.iterrows():
            triples=split_labels(r.get('magic_ring_annotations',''))
            for s in triples:
                parts=s.split(' :: ')
                if len(parts)!=3 or not all(parts):
                    issues.append({KEY:key,'issue':'Malformed ring annotation','detail':s});continue
                ring,cls,flag=parts; cls=norm(cls);flag=flag.upper()
                if flag=='A': active_motifs.add(ring);observed.add(cls)
                all_motifs.add(ring);all_classes.add(cls)
                rows.append({KEY:key,'ring_smiles':ring,'magic_class':cls,'activity_flag':flag,'annotation_source':'aligned_triple'})
            fallback.update(norm(s) for s in split_labels(r.get('active_target_classes','')))
            all_motifs.update(split_labels(r.get('magic_ring_smiles','')))
            active_motifs.update(split_labels(r.get('active_magic_ring_smiles','')))
        for cls in sorted(fallback-observed):
            rows.append({KEY:key,'ring_smiles':'','magic_class':cls,'activity_flag':'A','annotation_source':'class_only_fallback'})
        if len(set(v for v in flags if v is not None))>1:
            issues.append({KEY:key,'issue':'Conflicting duplicate active flags','detail':str(flags)})
            active=None
        if len(set(v for v in allflags if v is not None))>1:
            issues.append({KEY:key,'issue':'Conflicting duplicate ring flags','detail':str(allflags)})
            anyring=None
        if active is True and not (observed or fallback):
            issues.append({KEY:key,'issue':'Active ring flag with unavailable class','detail':'Keep positive coverage; no class agreement inferred.'})
        if active is False and (observed or fallback or active_motifs):
            issues.append({KEY:key,'issue':'Negative active flag conflicts with annotations','detail':str(active)})
            active=None
        if anyring is False and (active is True or all_motifs):
            issues.append({KEY:key,'issue':'Negative ring flag conflicts with annotations','detail':str(anyring)})
            anyring=None
        comp.append({KEY:key,'magic_reported':True,'contains_magic_ring':anyring,'contains_active_magic_ring':active,
                     'n_magic_motifs':len(all_motifs),'n_active_magic_motifs':len(active_motifs),
                     'active_magic_classes':' | '.join(sorted(observed|fallback)), 'n_magic_rows':len(g)})
    mc=pd.DataFrame(comp,columns=[KEY,'magic_reported','contains_magic_ring','contains_active_magic_ring','n_magic_motifs','n_active_magic_motifs','active_magic_classes','n_magic_rows'])
    mc=universe[[KEY]].merge(mc,on=KEY,how='left',validate='1:1');mc['magic_reported']=mc.magic_reported.eq(True)
    ann=pd.DataFrame(rows,columns=[KEY,'ring_smiles','magic_class','activity_flag','annotation_source']).drop_duplicates()
    a=[audit_row('Magic','input_cuban_rows',len(x)+len(bad)),audit_row('Magic','unmatched_rows',len(bad)),audit_row('Magic','matched_structures',int(mc.magic_reported.sum())),audit_row('Magic','active_flag_unknown',int(mc.contains_active_magic_ring.isna().sum())),audit_row('Magic','annotation_issues',len(issues))]
    audit=pd.DataFrame(a)
    return mc,ann,pd.concat([pd.DataFrame(issues,columns=[KEY,'issue','detail']),bad[[KEY]].assign(issue='Unmatched Magic Rings SMILES',detail='')],ignore_index=True),audit


def ppb_broad_classes(label: str) -> set[str]:
    """Map explicit ChEMBL hierarchy branches to candidate Magic Rings categories.

    Comma-separated component classes are parsed independently. Generic enzyme,
    unknown and residual classes are not equated to 'other enzyme' or 'other target'.
    These are broad candidate correspondences, not target-level equivalences.
    """
    found=set()
    for part in norm(label).split(','):
        part=part.strip()
        if re.match(r'^enzyme kinase(?: |$)',part) or part in {'kinase','protein kinase'}: found.add('kinase')
        elif re.match(r'^enzyme protease(?: |$)',part) or part=='protease': found.add('protease')
        elif re.match(r'^membrane receptor 7tm(?:[0-9]| |$)',part) or part in {'gpcr','g protein-coupled receptor'}: found.add('gpcr')
        elif re.match(r'^ion channel(?: |$)',part): found.add('ion channel')
        elif re.match(r'^(?:transcription factor )?nuclear receptor(?: |$)',part): found.add('nuclear receptor')
        elif re.match(r'^epigenetic regulator(?: |$)',part): found.add('epigenetic target')
        elif re.match(r'^transporter(?: |$)',part): found.add('transporter')
        # Explicit non-kinase/non-protease enzyme branches; residual class is approximate.
        elif re.match(r'^enzyme (?:reductase|oxidoreductase|hydrolase|transferase|lyase|isomerase|ligase|phosphatase)(?: |$)',part): found.add('other enzyme')
    return found


def class_crosswalk(p: pd.DataFrame, ann: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Archive candidate ontology correspondences, including unmapped labels."""
    rows=[]
    for source,labels,overrides in [('PPB3',p.Protein_Class.unique(),cfg.ppb_class_overrides),('Magic Rings',ann.magic_class.unique(),cfg.magic_class_overrides)]:
        ov={norm(k):norm(v) for k,v in overrides.items()}
        allowed={'kinase','protease','gpcr','ion channel','nuclear receptor','transporter','other enzyme','epigenetic target'}
        for label in sorted(set(map(norm,labels))):
            mapped=({ov[label]} if ov[label] else set()) if label in ov else (ppb_broad_classes(label) if source=='PPB3' else {label} & allowed)
            rule='explicit override' if label in ov else 'candidate hierarchy correspondence' if mapped else 'unmapped'
            for cls in sorted(mapped) or ['']:
                rows.append(dict(source=source,raw_class=label,mapped_class=cls,rule=rule))
    return pd.DataFrame(rows,columns=['source','raw_class','mapped_class','rule'])


def magic_summary(m: pd.DataFrame, mc: pd.DataFrame, ann: pd.DataFrame) -> dict[str,pd.DataFrame]:
    """Independent ring coverage and motif frequencies; no target cross-linkage.

    This is the same full-cohort denominator and active-ring filter as v1.2.
    Raw ring annotations remain in the supplied report, not a second archive.
    """
    active=ann[ann.activity_flag.eq('A') & ann[KEY].isin(mc.loc[mc.contains_active_magic_ring.eq(True),KEY])].copy()
    coverage=[]; motifs=[]
    mm=m.merge(mc,on=KEY,validate='m:1')
    for group,g in mm.groupby('group'):
        for metric in ['magic_reported','contains_magic_ring','contains_active_magic_ring']:
            k=int(g[metric].eq(True).sum()); d=int(g[metric].notna().sum())
            coverage.append(dict(group=group,metric=metric,n=k,denominator=len(g),proportion=fraction(k,len(g)),n_known=d,proportion_among_known=fraction(k,d)))
    for level,col in [('active_ring','ring_smiles'),('active_class','magic_class')]:
        z=m.merge(active.loc[active[col].ne(''),[KEY,col]].drop_duplicates(),on=KEY)
        z=z.groupby(['group',col])[KEY].nunique().rename('n_compounds').reset_index().rename(columns={col:'category'})
        z['level']=level;z['denominator']=z.group.map(m.groupby('group').size());z['prevalence']=z.n_compounds/z.denominator;motifs.append(z)
    return {'Magic_coverage':pd.DataFrame(coverage),
            'Magic_motif_profiles':pd.concat(motifs,ignore_index=True)}


def high_target_panel(profiles: pd.DataFrame,cfg: Config, threshold: float | None = None) -> pd.DataFrame:
    """Select top six overall and four additional endemic targets at a specified threshold.

    Rates are molecule-level prevalences among valid-prediction structures.
    Rank by count within each group, tie-break by ChEMBL ID; preserve target type.
    """
    thr=cfg.high if threshold is None else threshold
    d=profiles[profiles.level.eq('Target') & profiles.threshold.eq(thr)]
    base=d[d.group.eq('All Cuban-NPDB')].sort_values(['n_compounds','category'],ascending=[False,True]).head(6)
    end=d[d.group.eq('Endemic associated') & ~d.category.isin(base.category)].sort_values(['n_compounds','category'],ascending=[False,True]).head(4)
    chosen=pd.concat([base,end]).drop_duplicates('category')
    groups=['All Cuban-NPDB',NATIVE,INTRO,'Endemic associated']
    den=profiles[profiles.level.eq('Target') & profiles.threshold.eq(cfg.valid)].groupby('group').denominator.first()
    rows=[]
    for rank,row in enumerate(chosen.itertuples(),1):
        for group in groups:
            g=d[d.group.eq(group)&d.category.eq(row.category)]
            n=int(g.n_compounds.iloc[0]) if len(g) else 0; N=int(den.get(group,0))
            rows.append(dict(rank=rank,category=row.category,Target_Name=row.Target_Name,Target_Type=row.Target_Type,Target_Organism=row.Target_Organism,group=group,n_compounds=n,denominator=N,prevalence=fraction(n,N)))
    return pd.DataFrame(rows,columns=['rank','category','Target_Name','Target_Type','Target_Organism','group','n_compounds','denominator','prevalence'])

def analyze_model(raw: pd.DataFrame, universe: pd.DataFrame, bridge: pd.DataFrame,
                  m: pd.DataFrame, mc: pd.DataFrame, ann: pd.DataFrame, cfg: Config,
                  model: str, nn_raw: pd.DataFrame | None = None) -> dict[str,pd.DataFrame]:
    """Compute model-specific summaries without exporting intermediate joins."""
    p,q,bad,conflicts,a=prepare_predictions(raw,universe,bridge,cfg,model)
    nn,na=prepare_nn(nn_raw,bridge,universe)
    c=compound_summary(universe,p,q,nn,cfg)
    valid_m=m[m[KEY].isin(c.loc[c.has_valid,KEY])]
    profiles=target_profiles(p,valid_m,cfg)
    comparisons,category_tests=compare_origins(c,p,profiles,cfg)
    results={'Model_audit':pd.concat([a,na],ignore_index=True),
             'Target_metadata_conflicts':conflicts,
             'Missing_prediction_IDs':missing_prediction_ids(raw,bridge,p),
             **coverage_tables(c,m,p,cfg),'Target_profiles':profiles,
             'High_target_panel':high_target_panel(profiles,cfg),
             'Valid_target_panel':high_target_panel(profiles,cfg,cfg.valid),
             'Origin_tests':comparisons,'Category_tests':category_tests}
    return {k:v.assign(model=model) for k,v in results.items()}


def input_manifest(paths: Mapping[str,str | Path]) -> pd.DataFrame:
    """Capture input SHA-256, byte length, and path for reproducibility."""
    rows=[]
    for label,path in paths.items():
        path=Path(path); h=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
        rows.append(dict(input=label,path=str(path),bytes=path.stat().st_size,sha256=h.hexdigest()))
    return pd.DataFrame(rows)


def run_metadata(cfg: Config, models: Sequence[str], prediction_metadata: Mapping[str,Any] | None = None) -> pd.DataFrame:
    """Versions, thresholds and user-supplied run provenance; no guessed dates."""
    vals={'pipeline_version':VERSION,'python':platform.python_version(),'platform':platform.platform(),'rdkit_runtime':rdBase.rdkitVersion,
          'identity':'Direct current curated UUID mapping; provider-only IDs excluded; source query SMILES preserved in original input; UUID continuity assumed',
          'models':list(models),'PPB3_reference':'10.1021/acs.jcim.6c00299',
          'PPB3_training_release_from_paper':'ChEMBL 34 (original publication; confirm supplied run)',
          'PPB3_consensus':'max score per target across seven models; top 20',
          'scope':'No experimental retrieval, family-level presence comparisons or formal Magic Rings target cross-linkage',
          'tests':'Exploratory; Fisher exact, Mann–Whitney U asymptotic; BH by test family; no independence correction for scaffold relatedness',
          'prediction_metadata':dict(prediction_metadata or {}),**asdict(cfg)}
    for pkg in ['pandas','numpy','scipy','matplotlib','xlsxwriter','tabulate','nbformat','ipykernel','rdkit']:
        try: vals[pkg]=md.version(pkg)
        except md.PackageNotFoundError: vals[pkg]='not installed'
    return pd.DataFrame([{'parameter':k,'value':json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,(dict,list,tuple)) else str(v)} for k,v in vals.items()])


def combine_tables(shared: Mapping[str,pd.DataFrame], model_results: Sequence[Mapping[str,pd.DataFrame]]) -> dict[str,pd.DataFrame]:
    """Combine model-specific results with a model column, never pool scores."""
    tables=dict(shared)
    keys=list(dict.fromkeys(k for result in model_results for k in result))
    for k in keys:
        frames=[r[k] for r in model_results if k in r]
        tables[k]=pd.concat(frames,ignore_index=True) if len(frames)>1 else frames[0]
    return tables


def compact_tables(tables: Mapping[str,pd.DataFrame]) -> dict[str,pd.DataFrame]:
    """Select the reusable numerical archive from in-memory analysis results.

    No molecular-level predictions, repeated provenance joins or ring-target
    co-occurrences are exported. All category tests and numerical profiles
    are retained. The target catalog normalizes repeated target annotations.
    Empty optional QC tables are omitted; nonempty exceptions are retained.
    Full numerical histograms are restricted to the plotted distributions.
    Original inputs and SHA-256 hashes enable exact reconstruction.
    """
    names=['Run_metadata','Input_manifest','Input_columns','Join_audit','Status_mapping',
           'Group_counts','Model_audit','Missing_prediction_IDs','Unresolved_links',
           'Target_metadata_conflicts','Magic_issues','Coverage','Output_states',
           'Richness_summary','Richness_hist','Score_summary','Score_hist',
           'Target_profiles','Origin_tests','Category_tests','High_target_panel',
           'Valid_target_panel','Magic_coverage','Magic_motif_profiles']
    optional={'Missing_prediction_IDs','Unresolved_links','Target_metadata_conflicts','Magic_issues'}
    out={k:tables[k].copy() for k in names if k in tables and (k not in optional or not tables[k].empty)}
    cv=out['Coverage']; nn=bool(cv.loc[cv.metric.eq('nn_checked'),'n'].gt(0).any())
    if not nn: cv=cv[~cv.metric.str.startswith('nn_')].drop(columns=['nn_checked','proportion_among_nn_checked'],errors='ignore')
    out['Coverage']=cv
    # Keep one full-population richness summary/histogram, including zeros.
    for key in ['Richness_summary','Richness_hist']:
        out[key]=out[key].loc[out[key].cohort.eq('all')].drop(columns='cohort')
    # pairs_ge_* and valid_pairs/high_pairs have identical numerical summaries.
    out['Score_summary']=out['Score_summary'].loc[~out['Score_summary'].distribution.isin(['valid_pairs','high_pairs'])]
    out['Score_hist']=out['Score_hist'].loc[out['Score_hist'].distribution.isin(['maximum_per_scored_compound','all_retained_pairs'])]
    p=out['Target_profiles']
    cat_cols=[*(['model'] if 'model' in p else []),'category',*META]
    catalog=p.loc[p.level.eq('Target'),cat_cols].drop_duplicates().rename(columns={'category':TARGET})
    out['Target_catalog']=catalog
    out['Target_profiles']=p.drop(columns=META)
    return out


def publication_tables(tables: Mapping[str,pd.DataFrame], cfg: Config) -> dict[str,pd.DataFrame]:
    """Construct the three publication-facing PPB3 SI tables (S13–S15).

    S13 retains full-cohort coverage, Wilson intervals, missingness and cap counts.
    S14 reports maximum score among scored structures and retained-target richness
    across the full cohort. S15 combines primary tests with the plotted protein
    class contrasts and selected individual targets discussed in the manuscript.
    Fractions and effect sizes remain unrounded; all source tests are retained
    separately in Category_tests and Origin_tests. No new tests are performed.
    """
    def get(name: str) -> pd.DataFrame:
        d=tables[name].copy()
        return d.loc[d.model.eq(cfg.primary_model)].drop(columns='model') if 'model' in d else d
    cv=get('Coverage'); states=get('Output_states'); rich=get('Richness_summary'); scores=get('Score_summary')
    if 'cohort' in rich: rich=rich.loc[rich.cohort.eq('all')]
    coverage=[]
    for group in GROUPS:
        c=cv.loc[cv.group.eq(group)].set_index('metric')
        if c.empty: continue
        s=states.loc[states.group.eq(group)].set_index('state')
        n=int(c.loc['has_valid','denominator'])
        row={'group':group,'n_structures':n,'n_no_returned_rows':int(s.loc['No returned rows','n']),
             'n_returned_unusable':int(s.loc['Returned but unusable','n']),
             'n_usable_none_valid':int(s.loc['Usable, none valid','n']),
             'n_CS_exactly_1':int(c.loc['has_cs_eq_1','n'])}
        for label,metric,cap in [('valid','has_valid','valid_at_top_k_cap'),('high','has_high','high_at_top_k_cap')]:
            v=c.loc[metric]; k=c.loc[cap]
            row.update({f'{label}_n':int(v.n),f'{label}_proportion':v.proportion,
                        f'{label}_wilson_low':v.wilson_low,f'{label}_wilson_high':v.wilson_high,
                        f'{label}_n_at_cap':int(k.n),f'{label}_cap_proportion':k.proportion})
        coverage.append(row)
    t13=pd.DataFrame(coverage)
    a=scores.loc[scores.distribution.eq('maximum_per_scored_compound')].copy()
    a['measure']='Maximum confidence (scored structures)';a['threshold']=np.nan
    b=rich.copy();b['measure']='Retained distinct targets (full cohort)'
    cols=['group','measure','threshold','n','mean','std','median','q25','q75','min','max','n_zero','n_cap']
    t14=pd.concat([a,b],ignore_index=True).reindex(columns=cols)
    t14['_order']=t14.group.map({g:i for i,g in enumerate(GROUPS)})
    t14=t14.sort_values(['_order','measure','threshold']).drop(columns='_order').reset_index(drop=True)
    origin=get('Origin_tests'); ct=get('Category_tests')
    primary=origin.loc[origin.contrast.eq('recognized_status') & origin.cohort.eq('valid_only')].copy()
    primary['section']='Primary cohort comparisons';primary['category']=primary.metric
    pc=ct.loc[ct.level.eq('Protein class (protein targets)') & ct.threshold.eq(cfg.valid) & ct.risk_difference.notna()].copy()
    pc=pc.assign(_absolute=pc.risk_difference.abs()).sort_values(['_absolute','category'],ascending=[False,True]).head(cfg.top_plot).drop(columns='_absolute')
    pc['section']='Largest protein-class contrasts';pc['test']='Fisher exact'
    target_ids=['CHEMBL387','CHEMBL392','CHEMBL398','CHEMBL364','CHEMBL1743121','CHEMBL1697668']
    tt=ct.loc[ct.level.eq('Target') & ct.threshold.eq(cfg.valid) & ct.category.isin(target_ids)].copy()
    catalog=get('Target_catalog') if 'Target_catalog' in tables else pd.DataFrame()
    if not catalog.empty:
        lookup=catalog.drop_duplicates(TARGET).set_index(TARGET).Target_Name
        tt['target_name']=tt.category.map(lookup)
    tt['section']='Selected individual targets discussed';tt['test']='Fisher exact'
    t15=pd.concat([primary,pc,tt],ignore_index=True).reindex(columns=['section','threshold','category','target_name','test','n_native','n_intro','k_native','k_intro','rate_native','rate_intro','mean_native','mean_intro','median_native','median_intro','risk_difference','rd_low','rd_high','rank_biserial','odds_ratio','p_value','q_value'])
    return {'Table_S13_PPB3_coverage':t13,'Table_S14_PPB3_descriptive':t14,'Table_S15_PPB3_contrasts':t15}


def write_workbook(tables: Mapping[str,pd.DataFrame], path: str | Path) -> Path:
    """Write a single Excel workbook, splitting only sheets exceeding Excel limits.

    Row-streaming avoids large xlsxwriter memory use. Freeze header, filter,
    numeric precision and literal text writing protect scientific identifiers.
    IEEE infinity is represented as text; missing results are blank. No formulas
    or separate CSVs are generated. Sheet index documents split sheets.
    """
    import xlsxwriter
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.stem+'.tmp.xlsx')
    cap=1_048_575; index=[]; used={'Contents'}
    with xlsxwriter.Workbook(str(tmp),{'constant_memory':True,'strings_to_formulas':False,'strings_to_urls':False}) as wb:
        header=wb.add_format({'bold':True,'font_color':'white','bg_color':'#28465B','text_wrap':True,'valign':'vcenter'})
        num=wb.add_format({'num_format':'0.000000'}); pct=wb.add_format({'num_format':'0.00%'}); sci=wb.add_format({'num_format':'0.000E+00'})
        contents=wb.add_worksheet('Contents')
        def write_sheet(name: str, df: pd.DataFrame) -> None:
            ws=wb.add_worksheet(name); ws.freeze_panes(1,0);ws.set_row(0,30)
            if not len(df.columns): return
            if len(df.columns)>16384: raise ValueError(f'Too many columns for Excel: {name}')
            ws.write_row(0,0,[str(x) for x in df.columns],header)
            ws.autofilter(0,0,len(df),len(df.columns)-1)
            fmts=[]
            for j,col in enumerate(df.columns):
                sample=df[col].head(100).astype(str).map(len)
                width=min(48,max(13,len(str(col))+2,int(sample.quantile(.9))+2 if len(sample) else 0))
                ws.set_column(j,j,width)
                s=str(col)
                fmts.append(sci if s in {'p_value','q_value'} else pct if ('proportion' in s or 'prevalence' in s or 'wilson_' in s or s in {'rate_native','rate_intro','pair_fraction','risk_difference','rd_low','rd_high','wilson_low','wilson_high','agreement_all','agreement_among_comparable'}) else num)
            for i,row in enumerate(df.itertuples(index=False,name=None),1):
                for j,v in enumerate(row):
                    if v is None or pd.isna(v): continue
                    if isinstance(v,(bool,np.bool_)): ws.write_boolean(i,j,bool(v))
                    elif isinstance(v,(int,np.integer)): ws.write_number(i,j,int(v))
                    elif isinstance(v,(float,np.floating)):
                        if np.isfinite(v): ws.write_number(i,j,float(v),fmts[j])
                        else: ws.write_string(i,j,str(v))
                    else:
                        s=str(v)
                        if len(s)>32767: raise ValueError(f'Excel text cell too long in {name}, row {i+1}, column {j+1}')
                        ws.write_string(i,j,s)
        for label,df in tables.items():
            n_parts=max(1,(len(df)+cap-1)//cap)
            for i in range(n_parts):
                suffix=f'_{i+1}' if n_parts>1 else ''
                base=re.sub(r'[\[\]:*?/\\]','_',label)
                name=base[:31-len(suffix)]+suffix
                if name in used: raise ValueError(f'Duplicate Excel sheet name: {name}')
                used.add(name);chunk=df.iloc[i*cap:(i+1)*cap]
                write_sheet(name,chunk);index.append((name,label,len(chunk),i*cap+1 if len(chunk) else 0,i*cap+len(chunk)))
        contents.write_row(0,0,['Worksheet','Result table','Rows','Start row (data)','End row (data)'],header)
        contents.freeze_panes(1,0);contents.set_column(0,1,33);contents.set_column(2,4,19)
        for i,row in enumerate(index,1): contents.write_row(i,0,row)
        contents.autofilter(0,0,len(index),4)
    tmp.replace(path)
    return path


def _md_table(df: pd.DataFrame, cols: Sequence[str] | None = None, limit: int | None = None) -> str:
    """Compact Markdown tables; unpadded cells minimize redundant whitespace."""
    x=df[list(cols)] if cols else df
    if limit is not None: x=x.head(limit)
    if x.empty: return '_No observations._'
    def fmt(v: Any) -> str:
        if pd.isna(v): return 'NA'
        if isinstance(v,(float,np.floating)): return f'{v:.6g}'
        return str(v).replace('|',r'\|').replace('\n',' ')
    return '\n'.join(['|'+ '|'.join(map(str,x.columns))+'|',
                       '|'+ '|'.join(['---']*len(x.columns))+'|',
                       *('|'+'|'.join(fmt(v) for v in row)+'|' for row in x.itertuples(index=False,name=None))])


def write_report(tables: Mapping[str,pd.DataFrame], cfg: Config, path: str | Path) -> Path:
    """Manuscript-facing digest; complete numerical statistics reside in Excel."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    lines=['# Cuban-NPDB — PPB3 target-prediction summary','',
           f'Pipeline {VERSION}; primary model {cfg.primary_model}; CS ≥ {cfg.valid:g} / ≥ {cfg.high:g}; top-{cfg.top_k} retained distinct targets.','',
           '## Analytical definitions','',
           'Unique chiral sugar-processed structures; direct current UUID matching assumes continuity, not chemical equivalence. Historical aliases recover botanical links only. Occurrence-status groups describe documented associations, not conservation status or local isolation. Associated cohorts overlap; “only” means exclusive among recognized native/introduced statuses (native includes doubtfully native). Coverage and richness use the full cohort; maximum scores use scored structures; target prevalence and origin tests use structures with ≥1 valid prediction at both thresholds. Confidence is not experimental activity; CS = 1 is a developer-reported indicator, not independently verified membership. Top-K censoring, documentation bias and structural relatedness limit inference. Magic Rings evidence is complementary; cross-ontology agreement and experimental retrieval are deferred.','',
           'All proportions in tables are fractions (0–1). Full precision, input hashes, runtime metadata, complete category tests and numerical figure data: `PPB3_numerical_results.xlsx`.','']
    def add(title:str,df:pd.DataFrame,cols:Sequence[str]|None=None,limit:int|None=None) -> None:
        lines.extend([f'### {title}','',_md_table(df,cols,limit),''])
    for model in tables['Coverage'].model.unique():
        def get(name:str)->pd.DataFrame:
            v=tables[name];return v[v.model.eq(model)].drop(columns='model') if 'model' in v else v
        lines.extend([f'## {model}',''])
        cv=get('Coverage'); primary=cv[cv.group.eq('All Cuban-NPDB')].set_index('metric')
        def n(k:str)->int: return int(primary.loc[k,'n'])
        den=int(primary.iloc[0].denominator)
        ss=get('Score_summary'); ss=ss[ss.group.eq('All Cuban-NPDB')].set_index('distribution')
        pairs=[int(ss.loc[f'pairs_ge_{t:g}','n']) for t in (cfg.valid,cfg.high)]
        lines.extend([f'{n("has_returned_rows"):,}/{den:,} structures have returned rows; {n("has_usable_predictions"):,} have usable predictions. '
                      f'{n("has_valid"):,} ({100*fraction(n("has_valid"),den):.2f}%) have ≥1 valid prediction and '
                      f'{n("has_high"):,} ({100*fraction(n("has_high"),den):.2f}%) have ≥1 high-confidence prediction. '
                      f'There are {pairs[0]:,} valid and {pairs[1]:,} high-confidence structure–target pairs. '
                      f'{n("has_cs_eq_1"):,} structures have CS = 1; {n("valid_at_top_k_cap"):,} reach the valid reporting cap. '
                      + (f'{n("nn_checked"):,} structures have supplied nearest-neighbor checks.' if 'nn_checked' in primary.index else 'Nearest-neighbor evidence was not supplied.'),''])
        rows=[]
        for group in GROUPS:
            g=cv[cv.group.eq(group)].set_index('metric'); N=int(g.iloc[0].denominator)
            if not N: continue
            rows.append({'group':group,'n':N,'valid_n':int(g.loc['has_valid','n']),'valid_fraction':g.loc['has_valid','proportion'],
                         'high_n':int(g.loc['has_high','n']),'high_fraction':g.loc['has_high','proportion'],
                         'high_CI_low':g.loc['has_high','wilson_low'],'high_CI_high':g.loc['has_high','wilson_high']})
        add('Coverage by cohort',pd.DataFrame(rows))
        if 'Missing_prediction_IDs' in tables:
            missing=get('Missing_prediction_IDs');lines.extend([f'Missing current UUIDs: {len(missing):,} (full list in workbook).',''])
        rr=get('Richness_summary'); rr=rr[rr.cohort.eq('all')] if 'cohort' in rr else rr
        add('Target richness (full cohorts)',rr[rr.group.isin(PLOT_GROUPS)],['group','threshold','n','mean','median','q25','q75','n_zero','n_cap'])
        add('Maximum score by scored cohort',get('Score_summary').query("distribution == 'maximum_per_scored_compound' and group in @PLOT_GROUPS"),['group','n','mean','median','q25','q75'])
        add('Leading high-confidence targets (Main panel b)',get('High_target_panel'),['rank','category','Target_Name','group','n_compounds','denominator','prevalence'])
        profiles=get('Target_profiles'); tt=profiles[profiles.level.eq('Target type') & profiles.group.eq('All Cuban-NPDB')]
        add('Target types (whole collection)',tt,['threshold','category','n_compounds','denominator','prevalence'])
        ot=get('Origin_tests').query("contrast == 'recognized_status' and cohort == 'valid_only'")
        add('Primary origin contrasts',ot,[c for c in ['threshold','metric','n_native','n_intro','risk_difference','rd_low','rd_high','rank_biserial','p_value','q_value'] if c in ot])
        ct=get('Category_tests').query("level == 'Protein class (protein targets)' and threshold == @cfg.valid").copy()
        ct=ct.assign(abs_rd=ct.risk_difference.abs()).sort_values(['abs_rd','category'],ascending=[False,True])
        add('Largest protein-class contrasts (Main panel c)',ct,['category','rate_native','rate_intro','risk_difference','rd_low','rd_high','q_value'],cfg.top_plot)
    if 'Magic_coverage' in tables:
        mc=tables['Magic_coverage'];add('Independent active Magic Rings coverage',mc[mc.metric.eq('contains_active_magic_ring')],['group','n','denominator','proportion'])
    lines.extend(['## Publication outputs','','Main composite (a–d): coverage, high-confidence targets, protein-class contrasts and independent active Magic Rings coverage. SI composite 1 (a–f): maximum CS, pair scores, richness at both thresholds, and target types at both thresholds. SI composite 2 (a–d): valid target ranking, protein classes at both thresholds and high-confidence organisms.','',
                  'Publication-facing Tables S13–S15 are included as dedicated worksheets (coverage, descriptive statistics, and selected contrasts). The workbook preserves all category tests, including non-significant results, and the complete target profiles. No raw predictions, priority-pair duplicates or intermediate joins are re-exported. Tests are exploratory (Fisher exact, Mann–Whitney U, Newcombe risk-difference intervals and BH adjustment as documented in the notebook).'])
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8');return path


# ----------------------- Publication figures ------------------------------
PLOT_GROUPS=['All Cuban-NPDB','Native/endemic associated',NATIVE,INTRO,'Endemic associated']
SHORT={'All Cuban-NPDB':'All structures','Native/endemic associated':'Native-associated',
       NATIVE:'Native only',INTRO:'Introduced only','Endemic associated':'Endemic-associated'}
# Fixed group colors across panels; threshold colors are a separate semantic encoding.
GROUP_COLORS=dict(zip(PLOT_GROUPS,['#395B78','#2E8069','#79A88D','#B48050','#885A9D']))
THRESHOLD_COLORS=('#395B78','#2E8069')
FIG_STYLE={'font.family':'DejaVu Sans','font.size':12,'axes.titlesize':13,'axes.titleweight':'bold',
           'axes.labelsize':12,'xtick.labelsize':10.5,'ytick.labelsize':10.5,
           'legend.fontsize':10.5,'legend.labelspacing':0.65,'legend.handlelength':2.2,
           'legend.handletextpad':0.7,'legend.borderaxespad':0.8,'legend.columnspacing':1.4,
           'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
           'axes.linewidth':0.9,'savefig.facecolor':'white'}


# Typography scale relative to v1.4; all point-sized text, including explicit annotations.
FONT_SCALE=1.30
for _key in ('font.size','axes.titlesize','axes.labelsize','xtick.labelsize','ytick.labelsize','legend.fontsize'):
    FIG_STYLE[_key] *= FONT_SCALE

def _empty(ax: Any, message: str='No observations') -> None:
    ax.text(.5,.5,message,ha='center',va='center',transform=ax.transAxes,wrap=True)
    ax.set_xticks([]);ax.set_yticks([])


def _legend(ax: Any, **kwargs: Any) -> None:
    """Use readable sentence-style labels with a dedicated legend position."""
    handles,labels=ax.get_legend_handles_labels()
    if handles: ax.legend(handles,labels,frameon=False,**kwargs)


def _title(ax: Any, letter: str, title: str) -> None:
    """Exactly one title artist: clear all title locations before setting it."""
    for loc in ('left','center','right'): ax.set_title('',loc=loc)
    ax.set_title(f'{letter})  {title}',loc='left',pad=8,fontsize=13*FONT_SCALE,fontweight='bold')


def _label(value: Any, width: int=30) -> str:
    """Sentence case for descriptive labels; preserve established acronyms."""
    s=str(value).replace('CELL-LINE','Cell line').replace('NUCLEIC-ACID','Nucleic acid')
    # Display aliases preserve the original analytical labels in the workbook.
    aliases={'transporter electrochemical slc slc21':'Electrochemical transporter: SLC21',
             'membrane receptor 7tm1 peptide glycohormone receptor glycohormone receptor':'7TM1 peptide glycohormone receptor',
             'enzyme phosphatase protein phosphatase tyr':'Protein tyrosine phosphatase',
             'ion channel vgc trp':'Ion channel: VGC TRP',
             'ion channel lgic gabaa':'Ion channel: LGIC GABA-A'}
    s=aliases.get(s.casefold(),s)
    if s.isupper() and len(s)>4: s=s.lower().capitalize()
    elif s and s[0].islower(): s=s[0].upper()+s[1:]
    return textwrap.fill(s,width,break_long_words=False,break_on_hyphens=False)


def plot_coverage(ax: Any,r: Mapping[str,pd.DataFrame],cfg: Config) -> None:
    """Threshold-specific coverage, Wilson intervals and full cohort denominators."""
    d=r['Coverage']; x=np.arange(len(PLOT_GROUPS)); w=.34
    for i,(metric,thr) in enumerate([('has_valid',cfg.valid),('has_high',cfg.high)]):
        s=d[d.metric.eq(metric)].set_index('group').reindex(PLOT_GROUPS);v=s.proportion.to_numpy(float)*100
        lo=s.wilson_low.to_numpy(float)*100;hi=s.wilson_high.to_numpy(float)*100
        xpos=x+(i-.5)*w
        ax.bar(xpos,v,w,label=f'CS ≥ {thr:g}',yerr=np.maximum(0,np.vstack([v-lo,hi-v])),capsize=3,color=THRESHOLD_COLORS[i],linewidth=0)
        for j,k in enumerate(v):
            if np.isfinite(k):ax.text(xpos[j],hi[j]+1.8,f'{k:.1f}',ha='center',va='bottom',fontsize=10*FONT_SCALE)
    ax.set_xticks(x,['All','Native-\nassociated','Native\nonly','Introduced\nonly','Endemic-\nassociated'])
    ax.set_ylim(0,113);ax.set_ylabel('Structures (%)')
    _legend(ax,loc='upper center',bbox_to_anchor=(.5,-.17),ncol=2,borderaxespad=0.15)


def plot_scores(ax: Any,r: Mapping[str,pd.DataFrame],cfg: Config, pairs: bool=False, *, legend: bool=True) -> None:
    """Score histograms: each molecule or retained pair contributes one count."""
    dist='all_retained_pairs' if pairs else 'maximum_per_scored_compound'
    d=r['Score_hist'];d=d[d.distribution.eq(dist)];drew=False
    for group in PLOT_GROUPS:
        g=d[d.group.eq(group)].sort_values('bin_low');v=g.proportion.to_numpy(float)
        if len(g) and np.isfinite(v).any():
            ax.stairs(v*100,np.r_[g.bin_low.to_numpy(),g.bin_high.iloc[-1]],label=SHORT[group],color=GROUP_COLORS[group],linewidth=1.8);drew=True
    if not drew:_empty(ax,'No usable scores')
    for thr in [cfg.valid,cfg.high]:ax.axvline(thr,ls='--',color='0.55',lw=.9,zorder=0)
    ax.set_xlim(0,1);ax.set_xlabel('Confidence score' if pairs else 'Maximum confidence score')
    ax.set_ylabel('Retained pairs per bin (%)' if pairs else 'Scored structures per bin (%)')
    if legend: _legend(ax,loc='upper center',bbox_to_anchor=(.5,-.12),ncol=3)


def plot_richness(ax: Any,r: Mapping[str,pd.DataFrame],cfg: Config,threshold: float|None=None, *, legend: bool=True) -> None:
    """Full-cohort richness, including zero and top-K saturation."""
    d=r['Richness_hist'];d=d[d.cohort.eq('all')] if 'cohort' in d else d
    thrs=[threshold] if threshold is not None else [cfg.valid,cfg.high]
    groups=PLOT_GROUPS if threshold is not None else ['All Cuban-NPDB','Endemic associated']
    for group in groups:
        for thr in thrs:
            g=d[d.group.eq(group)&d.threshold.eq(thr)].sort_values('n_targets')
            if g.proportion.notna().any():
                ax.plot(g.n_targets,g.proportion*100,marker='o',ms=3.2,lw=1.65,
                        ls='-' if thr==cfg.valid or threshold is not None else '--',color=GROUP_COLORS[group],
                        label=SHORT[group] if threshold is not None else f'{SHORT[group]} · CS ≥ {thr:g}')
    ax.set_xticks(sorted(set([0,1,cfg.top_k,*range(5,cfg.top_k,5)])))
    ax.set_xlabel('Distinct retained targets per structure');ax.set_ylabel('Structures (%)')
    if legend: _legend(ax,loc='upper center',bbox_to_anchor=(.5,-.12),ncol=3)


def plot_profiles(ax: Any,r: Mapping[str,pd.DataFrame],cfg: Config,level: str,threshold: float, *, groups: Sequence[str] | None=None, legend: bool=True) -> None:
    """Top categories ranked by whole-collection prevalence; normalized within cohorts."""
    d=r['Target_profiles'];d=d[d.level.eq(level)&d.threshold.eq(threshold)]
    base=d[d.group.eq('All Cuban-NPDB')].sort_values(['n_compounds','category'],ascending=[False,True]).head(cfg.top_plot)
    if base.empty:_empty(ax);return
    cats=base.category.tolist()[::-1];y=np.arange(len(cats))
    groups=list(groups) if groups is not None else ['All Cuban-NPDB',NATIVE,INTRO,'Endemic associated']
    w=.80/len(groups)
    den=r['Coverage'].query("metric == 'has_valid'").set_index('group').n
    for j,group in enumerate(groups):
        g=d[d.group.eq(group)].set_index('category').reindex(cats)
        v=g.prevalence.fillna(0)*100 if den.get(group,0)>0 else np.full(len(cats),np.nan)
        ax.barh(y+(j-(len(groups)-1)/2)*w,v,w,label=SHORT[group],color=GROUP_COLORS[group])
    # Organism names are displayed verbatim, not capitalized or reclassified.
    labels=[textwrap.fill(str(c),30,break_long_words=False) if level=='Organism' else _label(c,29) for c in cats]
    ax.set_yticks(y,labels);ax.set_xlabel('Valid-prediction structures (%)')
    if legend: _legend(ax,loc='upper center',bbox_to_anchor=(.5,-.12),ncol=2)


def plot_contrast(ax: Any,r: Mapping[str,pd.DataFrame],cfg: Config) -> None:
    """Largest absolute protein-class risk differences, with 95% score intervals."""
    d=r['Category_tests'];d=d[d.level.eq('Protein class (protein targets)')&d.threshold.eq(cfg.valid)&d.risk_difference.notna()]
    d=d.assign(abs_rd=d.risk_difference.abs()).sort_values(['abs_rd','category'],ascending=[False,True]).head(cfg.top_plot).iloc[::-1]
    if d.empty:_empty(ax,'No exclusive-group comparison');return
    y=np.arange(len(d));v=d.risk_difference.to_numpy()*100;lo=d.rd_low.to_numpy()*100;hi=d.rd_high.to_numpy()*100
    ax.errorbar(v,y,xerr=np.maximum(0,np.vstack([v-lo,hi-v])),fmt='o',color=GROUP_COLORS[NATIVE],capsize=3,ms=5,lw=1.5)
    ax.axvline(0,color='.5',lw=.9);ax.set_yticks(y,[_label(x,29) for x in d.category])
    ax.set_xlabel('Native − introduced (percentage points)')
    ax.margins(x=.08,y=.08)


def plot_high_targets(ax: Any,r: Mapping[str,pd.DataFrame],cfg: Config, threshold: float|None=None) -> None:
    """Ranked target heatmap; the same valid-cohort denominator at both thresholds."""
    thr=cfg.high if threshold is None else threshold
    d=r['High_target_panel' if thr==cfg.high else 'Valid_target_panel']; groups=['All Cuban-NPDB',NATIVE,INTRO,'Endemic associated']
    if d.empty: _empty(ax,'No retained targets'); return
    z=d.pivot(index='rank',columns='group',values='prevalence').reindex(columns=groups)*100
    labels=d.drop_duplicates('rank').set_index('rank').reindex(z.index)
    def short_name(row: Any) -> str:
        name=str(row.Target_Name).replace('Solute carrier organic anion transporter family member 1B','OATP1B')
        kind={'SINGLE PROTEIN':'protein','CELL-LINE':'cell line','ORGANISM':'organism'}.get(str(row.Target_Type),str(row.Target_Type).lower())
        return textwrap.fill(name+' ['+kind+']',28,break_long_words=False)
    vmax=max(float(np.nanmax(z.to_numpy())),1) if z.notna().any().any() else 1
    cmap=plt.get_cmap('Blues').copy();cmap.set_bad('#eeeeee')
    im=ax.imshow(np.ma.masked_invalid(z.to_numpy(float)),aspect='auto',cmap=cmap,vmin=0,vmax=vmax)
    for i in range(len(z)):
        for j in range(len(groups)):
            v=z.iloc[i,j]
            ax.text(j,i,f'{v:.1f}' if np.isfinite(v) else 'NA',ha='center',va='center',fontsize=10.5*FONT_SCALE,color='white' if np.isfinite(v) and v>vmax*.6 else 'black')
    ax.set_xticks(range(len(groups)),['All','Native\nonly','Introduced\nonly','Endemic-\nassociated'])
    ax.set_yticks(range(len(z)),[short_name(row) for row in labels.itertuples()])
    ax.tick_params(length=0,pad=6)
    cb=ax.figure.colorbar(im,ax=ax,shrink=.83,pad=.035,aspect=25)
    cb.set_label('Valid-prediction structures (%)',fontsize=11*FONT_SCALE,labelpad=10)
    cb.ax.tick_params(labelsize=10*FONT_SCALE)


def plot_magic_coverage(ax: Any, r: Mapping[str,pd.DataFrame], cfg: Config) -> None:
    """Independent active-ring coverage, full cohort denominator.

    Missing ring annotations are not treated as absence in the display: a
    partial-coverage cohort is explicitly labelled as a lower bound. No PPB3
    score, target class or compound-target association enters this panel.
    """
    d=r.get('Magic_coverage',pd.DataFrame())
    if d.empty:
        _empty(ax,'Magic Rings annotations unavailable');return
    d=d[d.metric.eq('contains_active_magic_ring')].set_index('group').reindex(PLOT_GROUPS)
    y=np.arange(len(PLOT_GROUPS));v=d.proportion.to_numpy(float)*100
    ax.barh(y,v,height=.62,color=[GROUP_COLORS[g] for g in PLOT_GROUPS])
    ax.set_yticks(y,[SHORT[g] for g in PLOT_GROUPS]);ax.invert_yaxis()
    xmax=max(30.,float(np.nanmax(v))*1.67) if np.isfinite(v).any() else 30.
    ax.set_xlim(0,xmax);ax.set_xlabel('Structures with active-labeled rings (%)')
    for i,(_,row) in enumerate(d.iterrows()):
        if pd.notna(row.proportion) and row.denominator>0:
            mark='*' if row.n_known<row.denominator else ''
            ax.text(v[i]+xmax*.025,i,f'{v[i]:.1f}%{mark} ({int(row.n):,}/{int(row.denominator):,})',va='center',fontsize=10*FONT_SCALE)
        else: ax.text(xmax*.02,i,'NA',va='center',fontsize=10*FONT_SCALE)
    if (d.n_known<d.denominator).any():
        ax.text(0,-.17,'* Lower bound: incomplete ring annotation',transform=ax.transAxes,fontsize=10*FONT_SCALE)


def export_figures(r: Mapping[str,pd.DataFrame], cfg: Config, out: str|Path) -> list[Path]:
    """Export four, six and four panel composites with compact spacing.

    Cohort legends are shared at figure level in SI, removing repeated legend
    blocks between rows. Constrained layout retains sufficient clearance for
    wrapped category labels and colorbars. All analytical values are unchanged;
    SI1 target-type profiles additionally display the native-associated cohort.
    """
    from matplotlib.patches import Patch
    out=Path(out);out.mkdir(parents=True,exist_ok=True);paths=[]
    def composite(stem: str, panels: Sequence[tuple[str,Any]], rows: int,
                  legend_groups: Sequence[str] = ()) -> None:
        fig,axes=plt.subplots(rows,2,figsize=(19,6.0*rows),layout='constrained')
        # At most half the former explicit padding/gutters (.20/.22/.10/.12).
        fig.get_layout_engine().set(w_pad=.09,h_pad=.09,wspace=.04,hspace=.04)
        for i,(ax,(title,fun)) in enumerate(zip(axes.flat,panels)):
            fun(ax);_title(ax,chr(97+i),title)
        if legend_groups:
            handles=[Patch(facecolor=GROUP_COLORS[g],label=SHORT[g]) for g in legend_groups]
            fig.legend(handles=handles,loc='outside lower center',ncols=len(handles),frameon=False,
                       borderaxespad=.25,columnspacing=1.5,handletextpad=.6)
        for ext in ('png','pdf'):
            path=out/f'{stem}.{ext}';fig.savefig(path,dpi=cfg.dpi,facecolor='white');paths.append(path)
        plt.close(fig)
    with plt.rc_context(FIG_STYLE):
        composite('Main_PPB3_composite',[
            ('Prediction coverage',lambda a:plot_coverage(a,r,cfg)),
            (f'Leading targets · CS ≥ {cfg.high:g}',lambda a:plot_high_targets(a,r,cfg)),
            (f'Protein-class contrast · CS ≥ {cfg.valid:g}',lambda a:plot_contrast(a,r,cfg)),
            ('Active Magic Rings coverage',lambda a:plot_magic_coverage(a,r,cfg))],2)
        composite('SI_PPB3_01_confidence_and_richness',[
            ('Maximum confidence',lambda a:plot_scores(a,r,cfg,legend=False)),
            ('Pair-level confidence',lambda a:plot_scores(a,r,cfg,pairs=True,legend=False)),
            (f'Target richness · CS ≥ {cfg.valid:g}',lambda a:plot_richness(a,r,cfg,cfg.valid,legend=False)),
            (f'Target richness · CS ≥ {cfg.high:g}',lambda a:plot_richness(a,r,cfg,cfg.high,legend=False)),
            (f'Target types · CS ≥ {cfg.valid:g}',lambda a:plot_profiles(a,r,cfg,'Target type',cfg.valid,groups=PLOT_GROUPS,legend=False)),
            (f'Target types · CS ≥ {cfg.high:g}',lambda a:plot_profiles(a,r,cfg,'Target type',cfg.high,groups=PLOT_GROUPS,legend=False))],3,PLOT_GROUPS)
        composite('SI_PPB3_02_target_profiles',[
            (f'Leading targets · CS ≥ {cfg.valid:g}',lambda a:plot_high_targets(a,r,cfg,cfg.valid)),
            (f'Protein classes · CS ≥ {cfg.valid:g}',lambda a:plot_profiles(a,r,cfg,'Protein class (protein targets)',cfg.valid,legend=False)),
            (f'Protein classes · CS ≥ {cfg.high:g}',lambda a:plot_profiles(a,r,cfg,'Protein class (protein targets)',cfg.high,legend=False)),
            (f'Target organisms · CS ≥ {cfg.high:g}',lambda a:plot_profiles(a,r,cfg,'Organism',cfg.high,legend=False))],2,['All Cuban-NPDB',NATIVE,INTRO,'Endemic associated'])
    return paths
