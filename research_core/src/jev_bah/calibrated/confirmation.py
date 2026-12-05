"""FRESH_1000 confirmation round: online primary policy first, counterfactual completion second, gold last.

Stage A (ONLINE): tasks in sealed order. For each task the Agreement Gate decision is written and hash-chained BEFORE
any provider call. Jev is called only when the gate routes to it; the physical dispatch count of stage A is the live
measurement of selective invocation. Stage A is sealed (ONLINE_SEAL.json) before stage B starts.
Stage B (COMPLETION): Jev is called once on every task stage A skipped, so every task has both arms and every frozen
policy can be replayed exactly. Each task has exactly one Jev request identity in the whole round (no reuse).
All routes and confirmatory scores are frozen from pre-invocation features before the first call; gold is read only
after SELECTIONS_SEAL.json. The provider, gateway, ledger, journal, router and evaluator are the frozen V9.7 ones.
"""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,time
import numpy as np
from ..common import digest
from ..controller.budget_guard import OneTimeAuthorization,INPUT_ONLY_PRICE_VERSION
from ..provider.gateway import ProviderGateway,ReconciliationRequired
from ..retrieval.candidate_store import CandidateRecord
from ..selection.jev_choice import JevChoiceSelector
from ..selection.rag_selector import RAGSelector
from ..runtime.resume import ResponseJournal
from .rag import write_new,validate
from .models import validate_model,predict,features_matrix
from .evaluation import routes,evaluate
from .pipeline import rows_for,reconcile,h1_request,prior_ledger_keys

DESIGN='ONLINE_PRIMARY_THEN_COUNTERFACTUAL_COMPLETION'
ONLINE_POLICY='AGREEMENT_GATE'
RECAL_SCHEMA='jev-fresh-recalibrated-voc-model-1'

def utc():return datetime.now(timezone.utc).isoformat()

def chain(head,body):return hashlib.sha256((head+json.dumps(body,sort_keys=True,default=str)).encode()).hexdigest()

def tie_key(task_id):return int(hashlib.sha256(('jev-bah-e01-tie|'+task_id).encode()).hexdigest()[:12],16)

def validate_recal(model,protocol):
    """The FINAL_1000-recalibrated model is analysis-only (never routes online); its hash is bound by the protocol."""
    body={k:v for k,v in model.items() if k!='model_sha256'}
    if (model.get('schema')!=RECAL_SCHEMA or model.get('model_sha256')!=digest(body)
        or model['model_sha256']!=protocol['recalibrated_model_sha256'] or model.get('fit_round')!='FINAL_1000'
        or model.get('feature_names')!=list(protocol['features'])):raise ValueError('FRESH_RECALIBRATED_MODEL_REQUIRED_OR_CHANGED')
    return model

def frozen_scores(model,recal,records):
    """Label-blind priorities for the confirmatory replay, all computable before any provider call."""
    X=features_matrix(records);F={f:np.array([r['features'][f] for r in records],float) for f in records[0]['features']}
    cal=model['models'][model['primary_model']];rc=recal['models']
    return {'task_ids':[r['task_id'] for r in records],
            'SIMILARITY_GATE':(-F['top1_hybrid_score']).tolist(),
            'AGREEMENT_GATE_MARGIN':((1-F['bm25_dense_agree_top1'])*10.0-F['top1_top2_margin']).tolist(),
            'CAL_P_JEV':predict(cal['jev'],X).tolist(),'CAL_P_RAG':predict(cal['rag'],X).tolist(),
            'RECAL_P_JEV':predict(rc['jev'],X).tolist(),'RECAL_P_RAG':predict(rc['rag'],X).tolist(),
            'CAL_GAIN':(predict(cal['jev'],X)-predict(cal['rag'],X)).tolist(),
            'RECAL_GAIN':(predict(rc['jev'],X)-predict(rc['rag'],X)).tolist(),
            'RECAL_THRESHOLD':recal['voc_threshold'],'tie_key':'sha256(jev-bah-e01-tie|task_id)'}

def _new_row(ledger,run_id,known):
    paid=rows_for(ledger,run_id);delta=[r for r in paid if r['key'] not in known]
    if len(delta)!=1:raise ReconciliationRequired('RESEARCH_TASK_LEDGER_IDENTITY')
    return delta[0]

def execute_confirmation(protocol,candidates,manifest,ledger,provider,folder,gold_loader,*,model,recal,fake=False,emit=lambda _:None,max_dispatch=None):
    folder=Path(folder);folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    if protocol['round_id']!='FRESH_1000' or protocol.get('design')!=DESIGN or protocol.get('online_policy')!=ONLINE_POLICY:raise ValueError('FRESH_PROTOCOL_REQUIRED')
    if not fake and candidates.get('mock_candidate'):raise ValueError('MOCK_CANDIDATE_FORBIDDEN_IN_LIVE')
    validate(candidates,protocol,manifest['source_state']);validate_model(model,allow_fake=fake);validate_recal(recal,protocol)
    unique_requests=prior_ledger_keys(ledger,candidates)
    n=len(candidates['records']);ceiling=protocol['max_requests'] if max_dispatch is None else max_dispatch
    write_new(folder/'run_binding.json',{'manifest_sha256':manifest['manifest_sha256'],'round_id':protocol['round_id'],'design':DESIGN,
              'online_policy':ONLINE_POLICY,'jev_request':'H1_METADATA_CHOICE_EMPTY_CONTEXT','unique_request_identities':unique_requests,
              'candidate_sha256':candidates['sha256'],'model_sha256':model['model_sha256'],'recalibrated_model_sha256':recal['model_sha256']})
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
    records=[];error=None;head='0'*64;known=set();stage_a_physical=None
    def call(raw,rec,meta):
        if gw.physical_dispatches>=ceiling:raise ReconciliationRequired('FRESH_HARD_DISPATCH_CEILING')
        start=time.perf_counter();jev=JevChoiceSelector(gw,meta).select(raw['query'],rec)
        elapsed=time.perf_counter()-start;row=_new_row(ledger,manifest['run_id'],known);known.add(row['key'])
        return jev,elapsed,row
    try:
        decision=routes(model,candidates['records'],allow_fake=fake)
        write_new(folder/'frozen_routes.json',decision)
        write_new(folder/'confirmatory_scores.json',frozen_scores(model,recal,candidates['records']))
        online=decision['routes'][ONLINE_POLICY]
        #stage a: the deployable gate, decision sealed before any dispatch for that task
        for i,raw in enumerate(candidates['records']):
            rec,meta,_=h1_request(candidates,raw);tid=rec.task_id;t0=time.perf_counter();stamp=utc()
            rag=RAGSelector().select(rec);route=online[i]
            event={'task_id':tid,'stage':'A','policy':ONLINE_POLICY,'route':route,'features':raw['features'],'candidate_hash':rec.hash,'sealed_utc':utc()}
            head=chain(head,event);write_new(folder/'online'/f'{tid}.decision.json',{**event,'chain_head':head})
            row={'task_id':tid,'features':raw['features'],'candidate_hash':rec.hash,'candidates':list(rec.ids),'candidate_scores':list(rec.scores),
                 'rag_selected':list(rag.selected_ids),'rag_seconds':raw['rag_seconds'],'online_route':route,'online_decision_chain':head,'started_at_utc':stamp}
            if route=='JEV':
                jev,elapsed,new=call(raw,rec,meta)
                row.update({'jev_stage':'A','jev_selected':list(jev.selected_ids),'jev_seconds':elapsed,'jev_usd':new['usd'],'input_tokens':new['input_tokens'],
                            'output_tokens':new['output_tokens'],'ledger_request_key':new['key'],'online_selected':list(jev.selected_ids)})
            else:
                row.update({'jev_stage':None,'online_selected':list(rag.selected_ids)})
            row['online_seconds']=time.perf_counter()-t0;row['online_finished_at_utc']=utc()
            records.append(row)
            emit({'event':'research_progress','round_id':protocol['round_id'],'stage':'A_ONLINE','completed':len(records),'total':n,'task_id':tid,
                  'routing':{ONLINE_POLICY:{'route':route}},'physical_requests':gw.physical_dispatches,'last_event_utc':row['online_finished_at_utc']})
        routed=sum(r['online_route']=='JEV' for r in records);stage_a_physical=gw.physical_dispatches
        if stage_a_physical!=routed:raise ReconciliationRequired('FRESH_STAGE_A_DISPATCH_MISMATCH')
        write_new(folder/'ONLINE_SEAL.json',{'chain_head':head,'records_sha256':digest(records),'tasks':n,'routed_to_jev':routed,
                  'physical_dispatches_stage_a':stage_a_physical,'skipped':n-routed,'sealed_utc':utc()})
        #stage b: counterfactual completion of every skipped task (one identity per task, never a repeat)
        by_id={r['task_id']:r for r in records};done=0
        for raw in candidates['records']:
            r=by_id[raw['task_id']]
            if r['jev_stage']=='A':continue
            rec,meta,_=h1_request(candidates,raw)
            jev,elapsed,new=call(raw,rec,meta);done+=1
            r.update({'jev_stage':'B','jev_selected':list(jev.selected_ids),'jev_seconds':elapsed,'jev_usd':new['usd'],'input_tokens':new['input_tokens'],
                      'output_tokens':new['output_tokens'],'ledger_request_key':new['key'],'completion_finished_at_utc':utc()})
            emit({'event':'research_progress','round_id':protocol['round_id'],'stage':'B_COMPLETION','completed':done,'total':n-routed,'task_id':r['task_id'],
                  'physical_requests':gw.physical_dispatches,'last_event_utc':r['completion_finished_at_utc']})
        if gw.physical_dispatches!=n or len(known)!=n or not canary:raise ValueError('RESEARCH_INCOMPLETE')
        for r in records:r['jev_latency_meaning']='selector plus gateway, reservation, provider and settlement'
        write_new(folder/'SELECTIONS_SEAL.json',{'sha256':digest(records),'decisions_complete':True,'online_chain_head':head})
        gold=gold_loader() #the only gold ingress, strictly after both stages are sealed
        if set(gold)!=set(protocol['task_ids']):raise ValueError('EVALUATION_TASK_SET_MISMATCH')
        for r in records:
            truth=set(gold[r['task_id']]);r['candidate_recall']=len(truth&set(r['candidates']))/len(truth) if truth else 0
            for arm in ('rag','jev','online'):
                selected=r[arm+'_selected'];r[arm+'_correct']=int(bool(selected) and selected[0] in truth)
                r[arm+'_exact']=int(bool(truth) and set(selected)==truth)
        write_new(folder/'paired_records.json',records)
    except BaseException as exc:
        error=type(exc).__name__+':'+str(exc)[:500]
    receipt={**reconcile(ledger,manifest['run_id'],journal,auth),'fake_provider':fake,'verified_execution':not fake,'design':DESIGN,
             'round_id':protocol['round_id'],'tasks_completed':sum('jev_selected' in r for r in records),'error':error,
             'real_paid_requests':0 if fake else gw.physical_dispatches,'stage_a_physical_requests':stage_a_physical,
             'manifest_sha256':manifest['manifest_sha256'],'records_sha256':digest(records),
             'status':'TESTED_WITH_FAKE_PROVIDER' if fake and not error else 'LIVE_COMPLETED' if not error else 'STOPPED_RECONCILIATION_REQUIRED'}
    write_new(folder/'RECONCILIATION.json',receipt)
    if error:return receipt
    try:
        report=evaluate(records,decision,classification='TESTED_WITH_FAKE_PROVIDER' if fake else 'FRESH_PAIRED_OBSERVATIONS_FROZEN_POLICY_REPLAY')
        write_new(folder/'evaluation.json',report)
        from .confirmatory import analyze
        write_new(folder/'confirmatory_analysis.json',analyze(records,json.loads((folder/'confirmatory_scores.json').read_text()),protocol,recal,
                  fake=fake,stage_a_physical=stage_a_physical))
    except Exception as exc:
        write_new(folder/'POSTPROCESS_ERROR.json',{'error':str(exc),'safe_resume':'Postprocessing only; never redispatch'})
        receipt={**receipt,'postprocess_error':str(exc)}
    write_new(folder/'RESULT.json',receipt)
    return receipt
