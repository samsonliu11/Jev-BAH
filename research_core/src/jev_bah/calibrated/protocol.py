"""Frozen prospective definitions and label-blind independence audit."""
from pathlib import Path
import gzip
import json
from decimal import Decimal
from itertools import combinations
from ..common import checksum
from ..runtime.preflight import verify_preregistration

ROUNDS={'CALIBRATION_600':600,'FINAL_1000':1000,'FRESH_1000':1000}
SCHEMA='jev-independent-calibration-protocol-1'
FEATURES=('top1_hybrid_score','top1_top2_margin','score_entropy','bm25_dense_agree_top1',
          'top1_best_source_rank','top1_worst_source_rank','query_terms','hard_requirements',
          'h0_hard_supported_share','h0_hard_contradicted')
PRIMARY={'value_usd':.01,'latency_usd_per_s':0.00001}
SCENARIOS=[{'value_usd':v,'latency_usd_per_s':t} for v in (.001,.01,.1,1.) for t in (0.,.00001,.0001)]


def load(project,round_id):
    if round_id not in ROUNDS:raise ValueError('RESEARCH_ROUND_UNKNOWN')
    path=Path(project)/'protocol/CALIBRATED_SVOC'/f'{round_id}.json'
    p=json.loads(path.read_text());prereg=verify_preregistration(project)
    expected=ROUNDS[round_id];split='train' if round_id=='CALIBRATION_600' else 'test'
    if (p['schema']!=SCHEMA or p['round_id']!=round_id or p['task_count']!=expected or p['max_requests']!=expected
        or p['programme_cap_usd']!='40' or p['max_usd']!=str(Decimal(expected)*Decimal('0.001376256'))
        or p['paid_execution_enabled'] is not False or p['provider_retries']!=0 or p['cutoff']!=20
        or p['model']!='jev-1.14.0' or p['data_split']!=split or p['features']!=list(FEATURES)
        or p['primary_utility']!=PRIMARY or p['sensitivity_scenarios']!=SCENARIOS
        or p['task_sha256']!=checksum(Path(project)/'protocol'/f'{round_id}_task_ids.txt')):
        raise ValueError('RESEARCH_PROTOCOL_CHANGED_OR_UNSAFE')
    out={**p,'protocol_sha256':checksum(path),'preregistration_sha256':prereg['sha256'],'task_ids':(Path(project)/'protocol'/f'{round_id}_task_ids.txt').read_text().split()}
    if round_id=='FRESH_1000':out.update(verify_fresh(project,p))
    return out


FRESH_BOUND=('candidate/src/jev_bah/calibrated/confirmation.py','candidate/src/jev_bah/calibrated/confirmatory.py',
             'candidate/src/jev_bah/calibrated/evaluation.py','candidate/src/jev_bah/voc/features.py')


def verify_fresh(project,p):
    """FRESH_1000 is a separate confirmatory round with its own sealed preregistration (the V9 prospective
    preregistration and its seal stay untouched). Fail closed on any change of the preregistration, the task list,
    the analysis-only recalibrated model, or the code whose hash the preregistration binds."""
    root=Path(project)/'protocol';package=Path(project).parent
    pre=root/p['preregistration'];seal=root/(p['preregistration']+'.sha256')
    if pre.is_symlink() or seal.is_symlink() or not pre.is_file() or not seal.is_file():raise ValueError('FRESH_PREREGISTRATION_MISSING')
    if checksum(pre)!=seal.read_text().split()[0] or checksum(pre)!=p['preregistration_sha256']:raise ValueError('FRESH_PREREGISTRATION_SEAL_MISMATCH')
    reg=json.loads(pre.read_text())
    if (reg.get('execution_status')!='NOT_EXECUTED' or reg['task_set']['sha256']!=p['task_sha256'] or reg['round_id']!='FRESH_1000'
        or reg['design']['name']!=p.get('design') or reg['design']['online_policy']!=p.get('online_policy')
        or reg['frozen_inputs']['recalibrated_model_sha256']!=p['recalibrated_model_sha256']):raise ValueError('FRESH_PREREGISTRATION_TERMS_CHANGED')
    if sorted(reg['code_binding'])!=sorted(FRESH_BOUND) or any(checksum(package/rel)!=sha for rel,sha in reg['code_binding'].items()):
        raise ValueError('FRESH_BOUND_CODE_CHANGED')
    recal=root/'CALIBRATED_SVOC/FRESH_1000_RECALIBRATED_VOC.json'
    if recal.is_symlink() or not recal.is_file() or json.loads(recal.read_text()).get('model_sha256')!=p['recalibrated_model_sha256']:raise ValueError('FRESH_RECALIBRATED_MODEL_MISSING_OR_CHANGED')
    return {'fresh_preregistration_sha256':checksum(pre),'recalibrated_model_path':str(recal)}


def isolation(project):
    """No query Gold is read: verify sealed IDs, family registry and exposure flags."""
    project=Path(project);seal=verify_preregistration(project)
    names=['PILOT_100',*ROUNDS];ids={n:set((project/'protocol'/f'{n}_task_ids.txt').read_text().split()) for n in names}
    wanted=set.union(*ids.values())
    with gzip.open(project/'protocol/TASK_EXPOSURE_REGISTRY.jsonl.gz','rt') as stream:
        rows={r['task_id']:r for r in map(json.loads,stream) if r['dataset']=='SkillRet' and r['task_id'] in wanted}
    if set(rows)!=wanted:raise ValueError('INDEPENDENCE_REGISTRY_INCOMPLETE')
    overlaps={a+'__'+b:sorted(ids[a]&ids[b]) for a,b in combinations(names,2)}
    families={n:{rows[t]['family_id'] for t in ids[n]} for n in names}
    family_overlap={a+'__'+b:sorted(families[a]&families[b]) for a,b in combinations(names,2)}
    exposed=[t for n in ROUNDS for t in ids[n] if rows[t]['evidence_class']!='UNEXPOSED' or rows[t].get('family_in_used_split',False)]
    if any(overlaps.values()) or any(family_overlap.values()) or exposed:raise ValueError('DATA_INDEPENDENCE_NOT_ESTABLISHED')
    return {'status':'SEALED_ID_AND_FAMILY_DISJOINT','task_counts':{n:len(v) for n,v in ids.items()},
            'id_overlap':overlaps,'family_overlap':family_overlap,'known_exposed':exposed,
            'registry_sha256':checksum(project/'protocol/TASK_EXPOSURE_REGISTRY.jsonl.gz'),
            'query_gold_used':False,'limitation':'Historical registry cannot rule out unrecorded exposure; current text near-duplicate audit also required.'}
