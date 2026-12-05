"""Generic sealed-round Hybrid RAG. Gold is not a function argument or selection feature."""
import json,os,time,math
from pathlib import Path
from dataclasses import asdict
from ..common import checksum,digest
from ..retrieval.bm25 import FrozenBM25,SkillDocument
from ..retrieval.dense import LocalDenseRetriever
from ..retrieval.hybrid import HybridRRF
from ..retrieval.candidate_store import CandidateStore,CandidateRecord,pilot_opaque_skill_id,project_code_state
from ..runtime.experiment import RuntimeConfig
from ..runtime.preflight import verify_model_manifest
from ..voc.features import task_features

def write_new(path,body):
    path=Path(path);path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w') as s:json.dump(body,s,sort_keys=True)

def build(project,protocol,skillret,model,output,emit=lambda _:None):
    project,skillret,model,output=map(Path,(project,skillret,model,output));split=protocol['data_split']
    query_file=skillret/'data/queries'/f'{split}.jsonl';skills_file=skillret/'data/skills'/f'{split}.jsonl'
    for path,role in ((query_file,'queries_'+split),(skills_file,'skills_'+split)):
        if path.resolve()!=path or checksum(path)!=protocol['input_hashes'][role]:raise ValueError('RESEARCH_INPUT_HASH_MISMATCH')
    verify_model_manifest(model,model/'manifest.json')
    wanted=set(protocol['task_ids']);queries={}
    with query_file.open() as s:
        for line in s:
            row=json.loads(line)
            if row['id'] in wanted:queries[row['id']]=row['query'] #discard labels without inspecting them
    if set(queries)!=wanted:raise ValueError('RESEARCH_QUERY_SET_MISMATCH')
    skills={}
    emit({'event':'rag_progress','phase':'load_skills','state':'start'})
    with skills_file.open() as s:
        for row in map(json.loads,s):
            sid=pilot_opaque_skill_id(row['id']);skills[sid]={'name':row['name'],'description':row.get('description') or '',
                'body':row.get('body') or ''}
    if len(skills)!=protocol['skill_count']:raise ValueError('RESEARCH_CORPUS_SIZE_MISMATCH')
    docs=[SkillDocument(sid,row['name'],row['description']) for sid,row in skills.items()]
    emit({'event':'rag_progress','phase':'load_skills','state':'complete'});emit({'event':'rag_progress','phase':'index','state':'start'})
    cfg=RuntimeConfig.load(project);bm=FrozenBM25(docs,k1=1.2,b=.75);dense=LocalDenseRetriever(docs,model,model/'manifest.json',batch_size=32)
    hybrid=HybridRRF(bm,dense,depth=100,rrf_constant=60,config_hash=cfg.retrieval_config_hash)
    store=CandidateStore(output/'cache',{'Hybrid':hybrid},cutoff=20)
    emit({'event':'rag_progress','phase':'index','state':'complete'})
    records=[]
    for tid in protocol['task_ids']:
        start=time.perf_counter();record=store.get('Hybrid',tid,queries[tid]);first=skills[record.ids[0]]
        features=task_features({'provenance':list(record.provenance)},queries[tid],first,first['body'])
        if len(record.ids)!=20 or len(set(record.ids))!=20 or not set(record.ids)<=skills.keys():raise ValueError('B2_RESEARCH_CANDIDATE_CONTRACT')
        records.append({'task_id':tid,'query':queries[tid],'record':asdict(record),'candidate_hash':record.hash,'features':features,'rag_seconds':time.perf_counter()-start})
        emit({'event':'rag_progress','phase':'retrieval','state':'running','completed':len(records),'total':len(wanted)})
    emit({'event':'rag_progress','phase':'retrieval','state':'complete'});emit({'event':'rag_progress','phase':'validation','state':'start'})
    body={'schema':'jev-research-candidates-1','round_id':protocol['round_id'],'code_state':project_code_state(project),
          'protocol_sha256':protocol['protocol_sha256'],'task_sha256':protocol['task_sha256'],'skills_sha256':checksum(skills_file),
          'queries_sha256':checksum(query_file),'model_sha256':checksum(model/'manifest.json'),'records':records,'skill_metadata':skills,
          'gold_used':False,'network':'LOCAL_MODEL_ONLY','corpus_count':len(skills)}
    body['sha256']=digest(body);write_new(output/'candidates.json',body)
    validate(body,protocol,project_code_state(project))
    emit({'event':'rag_progress','phase':'validation','state':'complete'});emit({'event':'rag_progress','phase':'complete','state':'complete'})
    return body

def validate(body,protocol,source):
    if (body['sha256']!=digest({k:v for k,v in body.items() if k!='sha256'}) or body['code_state']!=source
        or body['protocol_sha256']!=protocol['protocol_sha256'] or body['task_sha256']!=protocol['task_sha256']
        or body['round_id']!=protocol['round_id'] or body['gold_used'] is not False
        or len(body['records'])!=protocol['task_count'] or {r['task_id'] for r in body['records']}!=set(protocol['task_ids'])):
        raise ValueError('B2_RESEARCH_SOURCE_OR_TASK_BINDING')
    for row in body['records']:
        rec=CandidateRecord(**row['record'])
        if (rec.hash!=row['candidate_hash'] or rec.task_id!=row['task_id'] or rec.cutoff!=20 or len(rec.ids)!=20
            or len(set(rec.ids))!=20 or len(rec.scores)!=20 or not all(math.isfinite(s) for s in rec.scores) or not set(rec.ids)<=body['skill_metadata'].keys()):raise ValueError('B2_RESEARCH_CANDIDATE_RECORD_CHANGED')
    return True
