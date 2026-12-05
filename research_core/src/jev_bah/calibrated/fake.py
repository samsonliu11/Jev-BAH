"""Explicit synthetic candidates + real SDK MockTransport + production business logic. Never a Live input."""
from dataclasses import asdict
from pathlib import Path
from datetime import datetime,timezone
import json, os, sqlite3
import numpy as np
from ..common import digest
from ..retrieval.candidate_store import CandidateRecord
from ..provider.typesafe_direct import make_contract_client,TypeSafeDirectProvider
from .protocol import load,FEATURES
from .rag import write_new
from .pipeline import execute,ledger_for
from .models import SEED


def candidates(protocol,source):
    rng=np.random.default_rng(SEED);ids=[f'skillret_{i:024x}' for i in range(20)]
    records=[];truth={}
    for i,tid in enumerate(protocol['task_ids']):
        query=f'Synthetic independent fixture {tid} ordinal {i}; choose a parquet handler.'
        scores=[(20-k)/1000 for k in range(20)]
        prov=[{'skill_id':sid,'hybrid_score':scores[k],'source_ranks':{'BM25':k+1,'Dense':k+1}} for k,sid in enumerate(ids)]
        rec=CandidateRecord('Hybrid',tid,tuple(ids),tuple(scores),20,source,tuple(prov))
        feat=dict(zip(FEATURES,rng.uniform(0,1,len(FEATURES)).tolist()));feat['bm25_dense_agree_top1']=i%2
        records.append({'task_id':tid,'query':query,'record':asdict(rec),'candidate_hash':rec.hash,'features':feat,'rag_seconds':0.001})
        truth[tid]=[ids[i%3]]
    body={'schema':'jev-research-candidates-1','round_id':protocol['round_id'],'code_state':source,'protocol_sha256':protocol['protocol_sha256'],
        'task_sha256':protocol['task_sha256'],'records':records,'skill_metadata':{s:{'name':s,'description':'Synthetic parquet tool','body':'Synthetic.'} for s in ids},
        'gold_used':False,'mock_candidate':True}
    return {**body,'sha256':digest(body)},truth

def make_ledger(folder,protocol):
    from r2_mock_pilot import create_mock_ledger
    import run_live_pilot as driver
    folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    path=folder/'MOCK_LEDGER.sqlite'
    if not path.exists():
        original=create_mock_ledger(folder,driver)
        #an explicitly synthetic historical unknown row remains in all future reservations
        with sqlite3.connect(path) as db:
            db.execute("INSERT INTO program_requests VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",('historic-unknown','OLD','old-run','old-auth','charged_unknown',1,32768,0,'0.000682752',None,None,None,'fixture unknown','2000-01-01',None))
    from ..controller.budget_guard import ProgrammeBudgetLedger
    class IsolatedLedger(ProgrammeBudgetLedger):CANONICAL_PATH=path.resolve()
    return ledger_for(path.resolve(),protocol,writes=True,ledger_class=IsolatedLedger)

def run_fake(project,root,*,round_id='CALIBRATION_600',model=None,fail_at=None,authorization_factory=None):
    """Authorization is exercised separately with real SSH test keys. This entry is always marked fake."""
    from r2_mock_pilot import ChoiceFixture
    protocol=load(project,round_id);root=Path(root);root.mkdir(mode=0o700,parents=True,exist_ok=True)
    ledger=make_ledger(root/'ledger',protocol);source=digest({'fake_source':str(project)})
    data,gold=candidates(protocol,source);run_id='research-'+round_id+'-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+os.urandom(6).hex()
    manifest={'source_state':source,'run_id':run_id,'round_id':round_id,'test_only':True};manifest['manifest_sha256']=digest(manifest)
    if authorization_factory:manifest=authorization_factory(protocol,source,run_id)
    #per-round atomic claim even in the fake harness
    write_new(root/(round_id+'.claim.json'),manifest)
    sdk=ChoiceFixture(fail_at)
    with make_contract_client(sdk) as client:
        if round_id=='FRESH_1000':
            from .confirmation import execute_confirmation
            recal=json.loads(Path(protocol['recalibrated_model_path']).read_text())
            result=execute_confirmation(protocol,data,manifest,ledger,TypeSafeDirectProvider(client),root/run_id,lambda:gold,model=model,recal=recal,fake=True)
        else:
            result=execute(protocol,data,manifest,ledger,TypeSafeDirectProvider(client),root/run_id,lambda:gold,model=model,fake=True)
    result['fixture_requests']=sdk.calls;result['folder']=str(root/run_id)
    return result
