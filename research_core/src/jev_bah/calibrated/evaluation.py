"""Frozen routes before outcomes; evaluation of paired observations after selection."""
import time
import numpy as np
from ..voc.controller import UtilityWeights,deployable_decision
from ..voc.statistics import paired_bootstrap,mcnemar_exact,holm,pareto_front
from .models import estimates,SEED
from .protocol import PRIMARY,SCENARIOS

POLICIES=('ALWAYS_RAG','ALWAYS_JEV','AGREEMENT_GATE','MYOPIC_VOC','RISK_AWARE_VOC')

def routes(model,rows,*,scenario=PRIMARY,remaining=40.,request_state='NONE',allow_fake=False):
    start=time.perf_counter();n=len(rows)
    result={'ALWAYS_RAG':['RAG']*n,'ALWAYS_JEV':['JEV']*n,
            'AGREEMENT_GATE':['RAG' if r['features']['bm25_dense_agree_top1'] else 'JEV' for r in rows]}
    prediction=None
    try:prediction=estimates(model,rows,allow_fake=allow_fake) if model else None
    except ValueError:pass
    decisions={}
    for policy,field in (('MYOPIC_VOC','gain'),('RISK_AWARE_VOC','gain_lower')):
        budget=remaining;items=[]
        for i in range(n):
            item=deployable_decision(calibrated=prediction is not None,gain=float(prediction[field][i]) if prediction is not None else None,
                delta_cost_usd=model['expected_cost_usd'] if prediction is not None else None,
                delta_latency_s=model['expected_latency_seconds'] if prediction is not None else None,
                w=UtilityWeights(**scenario),budget_remaining_usd=budget,reservation_usd=.001376256,request_state=request_state)
            if item['route']=='JEV':budget-=.001376256
            items.append(item)
        result[policy]=[d['route'] for d in items];decisions[policy]=items
    return {'routes':result,'decisions':decisions,'predictions':{k:v.tolist() for k,v in prediction.items()} if prediction else None,
            'controller_overhead_seconds_total':time.perf_counter()-start,'scenario':scenario,'outcome_fields_accessed':False}

def permutation_p(diff,resamples=10000):
    x=np.asarray(diff,float);rng=np.random.default_rng(SEED);observed=abs(x.mean());exceed=0
    for _ in range(resamples//250):
        samples=(rng.choice([-1,1],(250,len(x)))*x).mean(1)
        exceed+=int((np.abs(samples)>=observed-1e-15).sum())
    return (1+exceed)/(1+resamples)

def evaluate(rows,decisions,*,classification):
    n=len(rows);weights=decisions['scenario'];V=weights['value_usd'];rt=weights['latency_usd_per_s']
    metrics={};arrays={};overhead=decisions['controller_overhead_seconds_total']/n
    for policy,route in decisions['routes'].items():
        if 'STOP' in route:raise ValueError('UNRECONCILED_POLICY_CANNOT_EVALUATE_AS_SUCCESS')
        use=np.array([s=='JEV' for s in route]);y=np.array([r['jev_correct'] if z else r['rag_correct'] for r,z in zip(rows,use)])
        exact=np.array([r['jev_exact'] if z else r['rag_exact'] for r,z in zip(rows,use)])
        cost=np.array([float(r['jev_usd']) if z else 0 for r,z in zip(rows,use)])
        latency=np.array([r['rag_seconds']+(r['jev_seconds'] if z else 0) for r,z in zip(rows,use)])
        control=overhead if policy in ('MYOPIC_VOC','RISK_AWARE_VOC','AGREEMENT_GATE') else 0
        utility=y-(cost+rt*(latency+control))/V
        metrics[policy]={'n':n,'hit_at_1':float(y.mean()),'required_set_exact':float(exact.mean()),
            'jev_calls':int(use.sum()),'invocation_rate':float(use.mean()),'calls_saved_vs_always_jev':n-int(use.sum()),
            'physical_api_calls':'PAIRED_ACQUISITION_SHARED: '+str(n),'cost_usd_simulated_policy':float(cost.sum()),
            'incremental_cost_usd_vs_rag':float(cost.sum()),'latency_seconds_simulated_mean':float(latency.mean()),
            'controller_overhead_seconds_amortized':control,'utility_mean':float(utility.mean()),
            'input_tokens':sum(r['input_tokens'] for r,z in zip(rows,use) if z),'output_tokens':sum(r['output_tokens'] for r,z in zip(rows,use) if z),
            'candidate_recall_at_20':float(np.mean([r['candidate_recall'] for r in rows]))}
        arrays[policy]={'hit':y,'exact':exact,'utility':utility}
    oracle=np.maximum(arrays['ALWAYS_RAG']['utility'],arrays['ALWAYS_JEV']['utility'])
    comparisons={};pvalues={key:{} for key in ('hit','exact','utility')}
    for policy in POLICIES[2:]:
        for baseline in POLICIES[:2]:
            key=policy+'__'+baseline;row={}
            for metric in ('hit','exact','utility'):
                a,b=arrays[policy][metric],arrays[baseline][metric]
                item=paired_bootstrap(a,b,seed=SEED,resamples=10000)
                item.update(mcnemar_exact(a,b) if metric!='utility' else {'p_value':permutation_p(a-b),'test':'paired sign permutation, two-sided'})
                row[metric]=item;pvalues[metric][key]=item['p_value']
            comparisons[key]=row
    for metric,values in pvalues.items():
        for key,p in holm(values).items():comparisons[key][metric]['holm_p']=p
    for p in POLICIES:metrics[p]['utility_regret_vs_posthoc_oracle']=float(np.mean(oracle-arrays[p]['utility']))
    return {'classification':classification,'n':n,'scenario':weights,'metrics':metrics,'comparisons':comparisons,
            'oracle_utility':float(oracle.mean()),'oracle_deployable':False,
            'policy_latency':'SIMULATED_COMPOSITION_OF_MEASURED_RAG_JEV; not independently executed online paths',
            'superior_to_both':{p:all(comparisons[p+'__'+b]['utility']['holm_p']<.05 and comparisons[p+'__'+b]['utility']['ci_low']>0 for b in POLICIES[:2]) for p in POLICIES[2:]},
            'pareto':pareto_front({p:(m['cost_usd_simulated_policy'],m['hit_at_1']) for p,m in metrics.items()})}
