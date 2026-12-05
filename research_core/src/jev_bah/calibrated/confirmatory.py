"""Preregistered FRESH_1000 analysis (FRESH_1000_PREREGISTRATION_V2.json). Pure functions; no provider, no I/O.

H1 (estimation only; owner option C, 2026-12-01, sealed before any FRESH outcome): online Agreement Gate minus
    Always-Jev on Hit@1 as a paired difference with a two-sided 95% percentile bootstrap interval and exact McNemar,
    plus cost and latency saved and the net change under the protocol's primary utility. No margin, no decision:
    the confirmatory non-inferiority claim of the first preregistration (FRESH_1000_PREREGISTRATION.json) is withdrawn.
H2: stage A skips provider calls: physical stage-A dispatches equal the gate's JEV routes; skip rate with Wilson CI.
H3 (Holm over 3 budgets): batch matched budget B in {228,392,659}; CAL-frozen myopic VOC ranking vs Agreement Gate
    ranking (disagree first, low margin first), exact two-sided McNemar; FINAL_1000 direction: VOC > gate at 392.
H4 (estimation): area under the budget curve, similarity gate minus CAL VOC, task-bootstrap CI conditional on the orders.
H5 (exploratory): FINAL-recalibrated VOC native rule (gain > its frozen threshold): calls, Hit@1, non-inferiority to
    Always-Jev at 0.02; calibration (ECE, Brier) of CAL and recalibrated outcome models on FRESH.
"""
import math
import numpy as np
from scipy.stats import norm
from ..voc.statistics import paired_bootstrap,mcnemar_exact,holm

SEED=20261124
RESAMPLES=10000
DELTA=0.02
ALPHA_ONE_SIDED=0.025
BUDGETS=(228,392,659)

def wilson(k,n,alpha=0.05):
    z=norm.ppf(1-alpha/2);p=k/n;den=1+z*z/n;c=(p+z*z/(2*n))/den;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [c-h,c+h]

def order(score,tie):
    return np.lexsort((np.asarray(tie,float),-np.asarray(score,float)))

def batch_hits(o,rag,jev,B):
    use=np.zeros(len(rag),bool);use[o[:B]]=True
    return np.where(use,jev,rag)

def noninferiority(a,b,delta=DELTA,alpha=ALPHA_ONE_SIDED,seed=SEED):
    d=np.asarray(a,float)-np.asarray(b,float);rng=np.random.default_rng(seed)
    m=d[rng.integers(0,len(d),(RESAMPLES,len(d)))].mean(1);lower=float(np.quantile(m,alpha))
    return {'mean_diff':float(d.mean()),'one_sided_lower_bound':lower,'margin':-delta,'alpha_one_sided':alpha,'non_inferior':lower>-delta,
            'resamples':RESAMPLES,'seed':seed,**mcnemar_exact(a,b)}

def paired_estimate(a,b,seed=SEED):
    """Paired mean difference a-b with a two-sided 95% percentile bootstrap interval; no margin and no decision.
    Same resampling stream as noninferiority(), so ci95[0] equals the first preregistration's one-sided lower bound."""
    d=np.asarray(a,float)-np.asarray(b,float);rng=np.random.default_rng(seed)
    m=d[rng.integers(0,len(d),(RESAMPLES,len(d)))].mean(1);lo,hi=np.quantile(m,[.025,.975])
    return {'mean_diff':float(d.mean()),'ci95':[float(lo),float(hi)],'interval':'two-sided 95% percentile paired bootstrap',
            'resamples':RESAMPLES,'seed':seed,**mcnemar_exact(a,b)}

def cost_quality(records,routed,online,jev,utility=None,seed=SEED):
    """Jev calls, provider cost and Jev latency of the online gate vs Always-Jev, per 1,000 tasks. The online gate pays
    only its stage-A calls; stage-B completion exists only to observe the counterfactual. When every record carries
    jev_usd and jev_seconds and a utility is given, the per-task net change under that utility is estimated too:
    value_usd*(online-jev) + skipped*(jev_usd + latency_usd_per_s*jev_seconds)."""
    n=len(records);k=int(routed.sum());per=1000/n
    def field(name):
        vals=[r.get(name) for r in records]
        return None if any(v is None for v in vals) else np.array([float(v) for v in vals])
    usd,sec=field('jev_usd'),field('jev_seconds')
    out={'tasks':n,'jev_calls_always_jev':n,'jev_calls_online_gate':k,'calls_saved_per_1000':(n-k)*per,
         'hit_change_per_1000':float((np.asarray(online,float)-np.asarray(jev,float)).mean()*1000)}
    if usd is not None:
        out.update({'jev_usd_always_jev':float(usd.sum()),'jev_usd_online_gate':float(usd[routed].sum()),'usd_saved_per_1000':float(usd[~routed].sum()*per)})
    if sec is not None:
        out.update({'jev_seconds_always_jev':float(sec.sum()),'jev_seconds_online_gate':float(sec[routed].sum()),'jev_seconds_saved_per_1000':float(sec[~routed].sum()*per)})
    if usd is not None and sec is not None and utility:
        net=utility['value_usd']*(np.asarray(online,float)-np.asarray(jev,float))+(~routed)*(usd+utility['latency_usd_per_s']*sec)
        rng=np.random.default_rng(seed);m=net[rng.integers(0,n,(RESAMPLES,n))].mean(1);lo,hi=np.quantile(m,[.025,.975])
        out['net_utility_change_usd_per_1000']={'estimate':float(net.mean()*1000),'ci95':[float(lo*1000),float(hi*1000)],'utility':dict(utility)}
    return out

def aubc_difference(oa,ob,rag,jev,seed=SEED):
    n=len(rag);delta=np.asarray(jev,float)-np.asarray(rag,float)
    pa=np.empty(n);pa[oa]=np.arange(1,n+1);pb=np.empty(n);pb[ob]=np.arange(1,n+1)
    contrib=delta*(pb-pa)/(n+1)          #per-task share of AUBC(a)-AUBC(b); mean over tasks equals the difference
    rng=np.random.default_rng(seed);m=contrib[rng.integers(0,n,(RESAMPLES,n))].mean(1)
    lo,hi=np.quantile(m,[.025,.975])
    return {'difference':float(contrib.mean()),'ci_low':float(lo),'ci_high':float(hi),'note':'task bootstrap conditional on the two frozen orders'}

def ece(p,y,bins=10):
    p,y=np.asarray(p,float),np.asarray(y,float);idx=np.minimum((p*bins).astype(int),bins-1)
    return float(sum(abs(p[idx==k].mean()-y[idx==k].mean())*(idx==k).sum() for k in range(bins) if (idx==k).any())/len(p))

def analyze(records,scores,protocol,recal,*,fake=False,stage_a_physical=None):
    tid=[r['task_id'] for r in records]
    if tid!=scores['task_ids']:raise ValueError('FRESH_SCORE_ORDER_MISMATCH')
    n=len(records);rag=np.array([r['rag_correct'] for r in records]);jev=np.array([r['jev_correct'] for r in records])
    online=np.array([r['online_correct'] for r in records]);routed=np.array([r['online_route']=='JEV' for r in records])
    tie=[int(__import__('hashlib').sha256(('jev-bah-e01-tie|'+t).encode()).hexdigest()[:12],16) for t in tid]
    o_ag=order(scores['AGREEMENT_GATE_MARGIN'],tie);o_voc=order(scores['CAL_GAIN'],tie);o_sim=order(scores['SIMILARITY_GATE'],tie)
    out={'schema':'jev-fresh-confirmatory-analysis-1','n':n,'classification':'TESTED_WITH_FAKE_PROVIDER' if fake else 'FRESH_CONFIRMATORY',
         'descriptive':{'always_rag_hit':float(rag.mean()),'always_jev_hit':float(jev.mean()),'online_agreement_gate_hit':float(online.mean()),
                        'matrix':{'both':int(((rag==1)&(jev==1)).sum()),'rag_only':int(((rag==1)&(jev==0)).sum()),'jev_only':int(((rag==0)&(jev==1)).sum()),'neither':int(((rag==0)&(jev==0)).sum())},
                        'oracle_two_action':float(np.maximum(rag,jev).mean())}}
    #h1 estimation only (option c): no margin, no decision
    est=paired_estimate(online,jev)
    h1={'status':'ESTIMATION_ONLY','confirmatory':False,'basis':'owner option C, 2026-12-01: confirmatory non-inferiority claim withdrawn before any FRESH outcome',
        'online_gate_hit':float(online.mean()),'always_jev_hit':float(jev.mean()),**est,
        'hit_change_per_1000_ci95':[est['ci95'][0]*1000,est['ci95'][1]*1000],
        'replay_check':bool(np.array_equal(online,np.where(routed,jev,rag))),
        'cost_quality':cost_quality(records,routed,online,jev,protocol.get('primary_utility'))}
    out['H1_estimation_online_gate_vs_always_jev']=h1
    #h2 online skipping
    k=int(routed.sum());skipped=n-k
    out['H2_online_skipping']={'routed_to_jev':k,'physical_dispatches_stage_a':stage_a_physical,'dispatch_equals_routes':stage_a_physical==k,
                               'skipped':skipped,'skip_rate':skipped/n,'skip_rate_wilson95':wilson(skipped,n),
                               'decision':'CONFIRMED' if stage_a_physical==k and skipped>0 else 'NOT_CONFIRMED'}
    #h3 matched budgets, holm over three
    fam={}
    for B in BUDGETS:
        Bn=min(n,round(B*n/1000));ya=batch_hits(o_ag,rag,jev,Bn);yv=batch_hits(o_voc,rag,jev,Bn)
        fam[str(B)]={'budget_calls':Bn,'voc_hit':float(yv.mean()),'gate_hit':float(ya.mean()),**paired_bootstrap(yv,ya,seed=SEED,resamples=RESAMPLES),**mcnemar_exact(yv,ya)}
    for b,p in holm({b:v['p_value'] for b,v in fam.items()}).items():fam[b]['holm_p']=p
    primary=fam['392'];fam['decision_at_392']=('CONFIRMED_VOC_BETTER' if primary['holm_p']<0.05 and primary['mean_diff']>0
                                               else 'REVERSED_GATE_BETTER' if primary['holm_p']<0.05 else 'NOT_CONFIRMED')
    out['H3_matched_budget_voc_vs_gate']=fam
    #h4 estimation
    out['H4_aubc_similarity_minus_cal_voc']=aubc_difference(o_sim,o_voc,rag,jev)
    #h5 exploratory recalibration
    use=np.array(scores['RECAL_GAIN'])>scores['RECAL_THRESHOLD'];yr=np.where(use,jev,rag)
    h5=noninferiority(yr,jev);h5.update({'calls':int(use.sum()),'hit':float(yr.mean()),'cal_voc_native_calls':int((np.array(scores['CAL_GAIN'])>recal['cal_voc_threshold']).sum())})
    for name,pj,pr in (('CAL',scores['CAL_P_JEV'],scores['CAL_P_RAG']),('RECAL',scores['RECAL_P_JEV'],scores['RECAL_P_RAG'])):
        h5[f'{name}_ece_jev']=ece(pj,jev);h5[f'{name}_ece_rag']=ece(pr,rag)
        h5[f'{name}_brier_jev']=float(np.mean((np.asarray(pj)-jev)**2));h5[f'{name}_mean_pred_gain']=float(np.mean(np.asarray(pj)-np.asarray(pr)))
    h5['observed_gain']=float((jev-rag).mean());h5['status']='EXPLORATORY'
    out['H5_recalibrated_voc_exploratory']=h5
    out['protocol_sha256']=protocol['protocol_sha256'];out['fresh_preregistration_sha256']=protocol.get('fresh_preregistration_sha256')
    return out
