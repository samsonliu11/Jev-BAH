"""Paired measurements through the production Gateway, Ledger and Journal; first error stops."""
from pathlib import Path
from contextlib import closing
from datetime import datetime,timezone
from decimal import Decimal
import json,os,sqlite3,time
from ..common import digest
from ..controller.budget_guard import ProgrammeBudgetLedger,OneTimeAuthorization,INPUT_ONLY_PRICE_VERSION
from ..provider.gateway import ProviderGateway,ReconciliationRequired
from ..retrieval.candidate_store import CandidateRecord
from ..selection.jev_choice import JevChoiceSelector
from ..selection.rag_selector import RAGSelector
from ..runtime.resume import ResponseJournal
from ..runtime.ledger_adapter import read_programme_ledger
from .rag import write_new,validate
from .models import fit_calibration,validate_model
from .evaluation import routes,evaluate


def ledger_for(path,protocol,*,writes=False,ledger_class=ProgrammeBudgetLedger):
    snapshot=read_programme_ledger(path,allow_unanchored_test=ledger_class is not ProgrammeBudgetLedger)
    return ledger_class(path,expected_binding=snapshot.binding,programme_cap_usd=40,input_token_cap=40_000_000_000,
        output_token_cap=40_000_000_000,request_cap=1000000,per_run_cap_usd=protocol['max_usd'],
        price_version=INPUT_ONLY_PRICE_VERSION,input_price_per_million='0.042',output_price_per_million='0',
        phase='CALIBRATED_SVOC_'+protocol['round_id'],writes_enabled=writes,research_round=protocol['round_id'])

def rows_for(ledger,run_id):
    with closing(sqlite3.connect(ledger.path.as_uri()+'?mode=ro',uri=True)) as db:
        db.row_factory=sqlite3.Row
        return [dict(r) for r in db.execute('select * from program_requests where run_binding=?',(run_id,))]

def reconcile(ledger,run_id,journal,auth):
    rows=rows_for(ledger,run_id);unknown=Decimal(0);settled=Decimal(0);problems=[]
    for r in rows:
        if r['state']=='done':
            settled+=Decimal(r['usd']);saved=journal.get(r['key'])
            if not saved or not ledger.settled_request(r['key'],run_id,auth,(r['input_tokens'],r['output_tokens'])) or saved.get('_usage')!={'input_tokens':r['input_tokens'],'output_tokens':r['output_tokens']}:problems.append(r['key'])
        else:unknown+=max(Decimal(r['reserve_usd']),Decimal(r['usd'] or '0'))
    total=read_programme_ledger(ledger.path,allow_unanchored_test=type(ledger) is not ProgrammeBudgetLedger)
    return {'reconciled':not problems and not unknown and all(r['state']=='done' for r in rows),
            'run_id':run_id,'physical_requests':sum(r['physical'] for r in rows),'ledger_rows':len(rows),
            'settled_usd':str(settled),'unknown_usd':str(unknown),'problems':problems,'programme_exposure_usd':str(total.exposure_exact),
            'programme_remaining_usd':str(Decimal(40)-total.exposure_exact)}

JEV_MODEL='jev-1.14.0'


def h1_request(candidates,raw):
    """The exact H1 metadata Choice of R7 (empty public context): calibration/FINAL measure the same arm as H1.
    The context is part of the model input (provider/typesafe_direct.py wire_payload), so run identifiers are never
    placed there; per-run uniqueness comes from the fresh journal, the round claim and the ledger-key check below."""
    rec=CandidateRecord(**raw['record'])
    meta={sid:candidates['skill_metadata'][sid]['name']+'\n'+candidates['skill_metadata'][sid]['description'] for sid in rec.ids}
    return rec,meta,{'query':raw['query'],'options':{sid:meta[sid] for sid in rec.ids},'context':{},'model':JEV_MODEL}


def prior_ledger_keys(ledger,candidates):
    """Fail closed before any dispatch if any request identity of this round already exists in the programme ledger
    (NO_CROSS_ROUND_REUSE is then provable, not assumed)."""
    keys=[digest({'operation':'choice','request':h1_request(candidates,raw)[2]}) for raw in candidates['records']]
    if len(set(keys))!=len(keys):raise ValueError('RESEARCH_DUPLICATE_REQUEST_IDENTITY_IN_ROUND')
    with closing(sqlite3.connect(ledger.path.as_uri()+'?mode=ro',uri=True)) as db:
        found=[k for k in keys if db.execute('select 1 from program_requests where key=?',(k,)).fetchone()]
    if found:raise ValueError('RESEARCH_REQUEST_IDENTITY_ALREADY_IN_LEDGER:'+str(len(found)))
    return len(keys)


def progress_routing(decision,raw,index):
    """The frozen per-task decision of every routed policy for one task (V9.6: the Agreement Gate is included;
    earlier runs emitted only the two VOC policies, so their dashboards showed the gate as NOT_RECORDED)."""
    routing={p:decision['decisions'][p][index] for p in ('MYOPIC_VOC','RISK_AWARE_VOC') if p in decision.get('decisions',{})}
    gate=decision.get('routes',{}).get('AGREEMENT_GATE')
    if gate:routing['AGREEMENT_GATE']={'route':gate[index],'reason':'BM25_DENSE_AGREE_TOP1' if raw['features']['bm25_dense_agree_top1'] else 'RETRIEVERS_DISAGREE'}
    return routing

def execute(protocol,candidates,manifest,ledger,provider,folder,gold_loader,*,model=None,fake=False,emit=lambda _:None):
    """Caller verifies signature and claims before entry. Provider cannot be invoked before reservation."""
    folder=Path(folder);folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    if not fake and candidates.get('mock_candidate'):raise ValueError('MOCK_CANDIDATE_FORBIDDEN_IN_LIVE')
    validate(candidates,protocol,manifest['source_state'])
    if protocol['round_id']=='FINAL_1000':validate_model(model,allow_fake=fake)
    unique_requests=prior_ledger_keys(ledger,candidates)
    write_new(folder/'run_binding.json',{'manifest_sha256':manifest['manifest_sha256'],'round_id':protocol['round_id'],
                                        'jev_request':'H1_METADATA_CHOICE_EMPTY_CONTEXT','unique_request_identities':unique_requests,
                                        'candidate_sha256':candidates['sha256'],'model_sha256':model.get('model_sha256') if model else None})
    journal=ResponseJournal(folder/'journal',{'run_id':manifest['run_id'],'code':manifest['source_state'],'round_id':protocol['round_id'],'protocol':protocol['protocol_sha256']})
    auth=OneTimeAuthorization(manifest['manifest_sha256'],manifest['run_id'],time.time()+min(86400,manifest.get('resource',{}).get('max_seconds',86400)),protocol['max_usd'],INPUT_ONLY_PRICE_VERSION,protocol['max_requests'])
    canary=None
    def settlement(key,answer,usage):
        nonlocal canary
        if canary is not None:return
        if (journal.get(key)!={**answer,'_usage':usage} or not ledger.settled_request(key,manifest['run_id'],auth,(usage['input_tokens'],usage['output_tokens']))):raise ReconciliationRequired('RESEARCH_CANARY_FAILED')
        canary={'key':key,'status':'VERIFIED'};write_new(folder/'CANARY.json',canary)
    gw=ProviderGateway(provider,ledger=ledger,authorization=auth,run_id=manifest['run_id'],paid_api_allowed=True,
                       input_upper=32768,output_upper=0,journal=journal,on_settlement=settlement)
    records=[];error=None;decision=None;gold=None
    try:
        #final policies consume features only and are frozen before any holdout Jev/Gold outcome exists
        if model:decision=routes(model,candidates['records'],allow_fake=fake)
        if decision:write_new(folder/'frozen_routes.json',decision)
        for raw in candidates['records']:
            rec,meta,_=h1_request(candidates,raw);tid=rec.task_id;start=time.perf_counter();stamp=datetime.now(timezone.utc).isoformat()
            rag=RAGSelector().select(rec)
            jev=JevChoiceSelector(gw,meta).select(raw['query'],rec)          #context {} exactly as r7 h1
            elapsed=time.perf_counter()-start
            paid=rows_for(ledger,manifest['run_id']);new=paid[-1] if paid else None
            #match by set difference, not sqlite row order
            keys={r['ledger_request_key'] for r in records};delta=[r for r in paid if r['key'] not in keys]
            if len(delta)!=1:raise ReconciliationRequired('RESEARCH_TASK_LEDGER_IDENTITY')
            new=delta[0]
            row={'task_id':tid,'features':raw['features'],'candidate_hash':rec.hash,'candidates':list(rec.ids),'candidate_scores':list(rec.scores),
                 'rag_selected':list(rag.selected_ids),'jev_selected':list(jev.selected_ids),'rag_seconds':raw['rag_seconds'],
                 'jev_seconds':elapsed,'jev_latency_meaning':'selector plus gateway, reservation, provider and settlement',
                 'jev_usd':new['usd'],'input_tokens':new['input_tokens'],'output_tokens':new['output_tokens'],'ledger_request_key':new['key'],
                 'started_at_utc':stamp,'finished_at_utc':datetime.now(timezone.utc).isoformat()}
            records.append(row);write_new(folder/'decisions'/f'{tid}.json',row)
            emit({'event':'research_progress','round_id':protocol['round_id'],'completed':len(records),'total':protocol['task_count'],
                  'task_id':tid,'input_tokens':sum(r['input_tokens'] for r in records),'output_tokens':sum(r['output_tokens'] for r in records),
                  'routing':progress_routing(decision,raw,len(records)-1) if decision else {},'physical_requests':gw.physical_dispatches,'last_event_utc':row['finished_at_utc'],**reconcile(ledger,manifest['run_id'],journal,auth)})
        if len(records)!=protocol['task_count'] or not canary:raise ValueError('RESEARCH_INCOMPLETE')
        write_new(folder/'SELECTIONS_SEAL.json',{'sha256':digest(records),'decisions_complete':True})
        gold=gold_loader() #the only gold ingress, strictly after all decisions and routes are sealed
        if set(gold)!=set(protocol['task_ids']):raise ValueError('EVALUATION_TASK_SET_MISMATCH')
        for r in records:
            truth=set(gold[r['task_id']]);r['candidate_recall']=len(truth&set(r['candidates']))/len(truth) if truth else 0
            for arm in ('rag','jev'):
                selected=r[arm+'_selected'];r[arm+'_correct']=int(bool(selected) and selected[0] in truth)
                r[arm+'_exact']=int(bool(truth) and set(selected)==truth)
        write_new(folder/'paired_records.json',records)
    except BaseException as exc:
        error=type(exc).__name__+':'+str(exc)[:500]
    receipt={**reconcile(ledger,manifest['run_id'],journal,auth),'fake_provider':fake,'verified_execution':not fake,
             'round_id':protocol['round_id'],'tasks_completed':len(records),'error':error,'real_paid_requests':0 if fake else gw.physical_dispatches,
             'manifest_sha256':manifest['manifest_sha256'],'records_sha256':digest(records),
             'status':'TESTED_WITH_FAKE_PROVIDER' if fake and not error else 'LIVE_COMPLETED' if not error else 'STOPPED_RECONCILIATION_REQUIRED'}
    write_new(folder/'RECONCILIATION.json',receipt)
    if error:return receipt
    try:
        if protocol['round_id']=='CALIBRATION_600':
            emit({'event':'calibration_progress','stage':'NESTED_CV_AND_FREEZE','round_id':protocol['round_id']})
            fitted=fit_calibration(records,protocol,receipt,fake=fake);write_new(folder/'calibrated_model.json',fitted)
        else:
            report=evaluate(records,decision,classification='TESTED_WITH_FAKE_PROVIDER' if fake else 'INDEPENDENT_PAIRED_OBSERVATIONS_FROZEN_POLICY_REPLAY')
            write_new(folder/'evaluation.json',report)
        from .figures import generate
        generate(folder,records,model=fitted if protocol['round_id']=='CALIBRATION_600' else model,
                 evaluation=None if protocol['round_id']=='CALIBRATION_600' else report,fake=fake)
    except Exception as exc:
        write_new(folder/'POSTPROCESS_ERROR.json',{'error':str(exc),'safe_resume':'Postprocessing only; never redispatch'})
        receipt={**receipt,'postprocess_error':str(exc)}
    write_new(folder/'RESULT.json',receipt)
    return receipt
