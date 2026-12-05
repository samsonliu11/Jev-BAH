"""Eighteen reproducible figure/data artifacts; absent measurements remain visibly absent."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .evaluation import POLICIES

TITLES=('Accuracy Comparison','Accuracy vs Cost Pareto Frontier','Utility vs Value of Correct Selection','VOC Decision Rate',
'Utility Sensitivity Heatmap','Calibration Reliability Diagram','Accuracy Cost Latency Tradeoff','Per-Task VOC Routing Decisions',
'Paired Accuracy Improvements','Oracle Regret Gap','H2 Remediation Before After','Agreement Gate vs Myopic VOC vs Risk-Aware VOC',
'Calibration Learning Curve','Jev API Calls Saved','Expected Gain vs Actual Gain','Cost Break-Even Threshold','Per-Arm Latency Distribution','FINAL_1000 Statistical Confidence Intervals')

def generate(folder,rows=None,*,model=None,evaluation=None,fake=False,historical=None):
    folder=Path(folder);out=folder/'figures';out.mkdir(parents=True,exist_ok=True);rows=rows or []
    evidence='SYNTHETIC / FAKE PROVIDER — NOT SCIENTIFIC EVIDENCE' if fake else 'Independent paired measurements; frozen policies replayed offline' if evaluation else 'Calibration only; no final independent validation' if rows else 'NOT EXECUTED / NO MEASUREMENTS'
    metrics=evaluation['metrics'] if evaluation else {};index=[]
    for number,title in enumerate(TITLES,1):
        fig,ax=plt.subplots(figsize=(10,6),layout='constrained');data=[];missing=None;unit='NOT_MEASURED'
        fig.get_layout_engine().set(rect=(0,.07,1,.93))  #reserve the footer so tick labels never cover the evidence classification
        if number in (1,2,3,4,5,7,8,9,10,12,14,16,18) and not evaluation:missing='FINAL_1000 has not produced reconciled independent observations.'
        elif number in (6,13,15) and not model:missing='No reconciled CALIBRATION_600 model or out-of-fold predictions.'
        elif number==11 and not historical:missing='H2 remediation is post-hoc R7 evidence; no H2 experiment was run in this round. See inherited H2 report.'
        elif number==17 and not rows:missing='No measured per-task retrieval and Jev selector timing.'
        else:
            if number in (1,4,10,12,14):
                key={1:'hit_at_1',4:'invocation_rate',10:'utility_regret_vs_posthoc_oracle',12:'utility_mean',14:'calls_saved_vs_always_jev'}[number]
                unit={'hit_at_1':'fraction correct','invocation_rate':'fraction tasks calling Jev','utility_mean':'correct-selection units','utility_regret_vs_posthoc_oracle':'utility regret','calls_saved_vs_always_jev':'calls'}[key]
                selected=POLICIES[2:] if number==12 else POLICIES
                data=[{'policy':p,'value':metrics[p][key]} for p in selected];ax.bar([r['policy'] for r in data],[r['value'] for r in data],color='#268bd2');ax.tick_params(axis='x',labelrotation=18)
            elif number in (2,7):
                unit='USD estimated total vs fraction correct'
                for p,m in metrics.items():
                    data.append({'policy':p,'cost_usd':m['cost_usd_simulated_policy'],'accuracy':m['hit_at_1'],'latency_s_simulated':m['latency_seconds_simulated_mean']})
                    ax.scatter(m['cost_usd_simulated_policy'],m['hit_at_1'],label=p,s=30+min(200,m['latency_seconds_simulated_mean']*10))
                ax.set_xlabel('Simulated policy incremental USD');ax.legend(fontsize=8)
            elif number in (3,5):
                unit='utility correct-selection units; frozen primary routes held constant'
                values=(.001,.01,.1,1.);rates=(0.,.00001,.0001)
                for p,m in metrics.items():
                    ys=[]
                    for v in values:
                        u=m['hit_at_1']-(m['cost_usd_simulated_policy']/len(rows)+.00001*m['latency_seconds_simulated_mean'])/v
                        ys.append(u);data.append({'policy':p,'value_usd':v,'latency_value_usd_per_s':.00001,'utility':u})
                    if number==3:ax.plot(values,ys,marker='o',label=p)
                if number==3:ax.set_xscale('log');ax.set_xlabel('Value per correct selection (USD)');ax.legend(fontsize=8)
                else:
                    p='MYOPIC_VOC';m=metrics[p];matrix=[[m['hit_at_1']-(m['cost_usd_simulated_policy']/len(rows)+r*m['latency_seconds_simulated_mean'])/v for v in values] for r in rates]
                    fig.colorbar(ax.imshow(matrix,aspect='auto'),ax=ax,label='Fixed-route utility');ax.set_xticks(range(4),values);ax.set_yticks(range(3),rates);ax.set_xlabel('V USD');ax.set_ylabel('r_t USD/s')
                    data=[{'V':v,'r_t':r,'utility':matrix[i][j],'policy':p} for i,r in enumerate(rates) for j,v in enumerate(values)]
            elif number==6:
                unit='predicted probability vs observed fraction (outer OOF)'
                for kind,m in model['oof'].items():
                    for point in m['diagnostics']['jev']['reliability']:data.append({'model':kind,**point})
                    v=m['diagnostics']['jev']['reliability'];ax.plot([x['mean_predicted'] for x in v],[x['mean_observed'] for x in v],marker='o',label=kind)
                ax.plot([0,1],[0,1],'--',color='gray');ax.legend(fontsize=8)
            elif number==8:
                unit='per-task route: 0 RAG / 1 Jev';routes=json.loads((folder/'frozen_routes.json').read_text())['routes']
                matrix=np.array([[int(routes[p][i]=='JEV') for p in POLICIES] for i in range(len(rows))])
                ax.imshow(matrix,aspect='auto',vmin=0,vmax=1,cmap='Blues');ax.set_xticks(range(5),POLICIES,rotation=18);ax.set_ylabel('Task order')
                data=[{'task_id':row['task_id'],**{p:routes[p][i] for p in POLICIES}} for i,row in enumerate(rows)]
            elif number in (9,18):
                unit='paired accuracy difference, percentile bootstrap 95% CI; Holm p in data'
                for key,c in evaluation['comparisons'].items():data.append({'comparison':key,**c['hit']})
                ax.errorbar([r['mean_diff'] for r in data],range(len(data)),xerr=[[r['mean_diff']-r['ci_low'] for r in data],[r['ci_high']-r['mean_diff'] for r in data]],fmt='o');ax.axvline(0,color='gray');ax.set_yticks(range(len(data)),[r['comparison'] for r in data],fontsize=7)
            elif number==13:
                data=model['learning_curve'];unit='OOF Brier score (Jev probability)';ax.plot([r['n'] for r in data],[r['brier'] for r in data],marker='o');ax.set_xlabel('Calibration subset size')
            elif number==15:
                oof=model['oof'][model['primary_model']]['out_of_fold'];gain=np.array(oof['jev'])-np.array(oof['rag'])
                if len(gain)!=len(rows):missing='Calibration rows are not present in this final run; see calibration figure.'
                else:
                    data=[{'task_id':r['task_id'],'predicted_gain_oof':float(gain[i]),'actual_gain':r['jev_correct']-r['rag_correct']} for i,r in enumerate(rows)]
                    ax.scatter(gain,[r['actual_gain'] for r in data],alpha=.25,s=12);unit='OOF probability difference vs paired observed correctness difference'
            elif number==16:
                unit='USD value threshold; nonpositive gain has no finite break-even'
                for p,m in metrics.items():
                    gain=m['hit_at_1']-metrics['ALWAYS_RAG']['hit_at_1'];value=(m['cost_usd_simulated_policy']/len(rows)+.00001*(m['latency_seconds_simulated_mean']-metrics['ALWAYS_RAG']['latency_seconds_simulated_mean']))/gain if gain>0 else None
                    data.append({'policy':p,'break_even_value_usd':value})
                    if value is not None:ax.scatter(p,value)
                ax.tick_params(axis='x',labelrotation=18)
            elif number==17:
                unit='measured seconds; Jev includes gateway and settlement overhead'
                data=[{'task_id':r['task_id'],'rag_seconds':r['rag_seconds'],'jev_seconds':r['jev_seconds']} for r in rows]
                ax.boxplot([[r['rag_seconds'] for r in rows],[r['jev_seconds'] for r in rows]],tick_labels=['RAG retrieval','Jev selector + gateway'])
        if missing:
            ax.clear();ax.axis('off');ax.text(.5,.55,'NOT MEASURED / NOT EXECUTED',ha='center',va='center',fontsize=17,color='#a33');ax.text(.5,.35,missing,ha='center',va='center',wrap=True,fontsize=10);data=[]
        ax.set_title(title);ax.set_ylabel(unit if len(unit)<70 else 'See metadata for units')
        fig.text(.01,.006,f'{evidence}\nSource: {folder.name}; n={len(rows)}; model jev-1.14.0; no claim of superiority without corrected paired tests.',fontsize=7)
        stem=f'fig{number:02d}';meta={'title':title,'n':len(rows),'unit':unit,'source':str(folder),'classification':evidence,'missing_reason':missing,'independent_live':bool(evaluation and not fake),'posthoc_policy_replay':bool(evaluation),'rows':data}
        for ext in ('png','svg'):fig.savefig(out/f'{stem}.{ext}',dpi=140)
        plt.close(fig)
        (out/f'{stem}.json').write_text(json.dumps(meta,indent=2,sort_keys=True))
        with (out/f'{stem}.csv').open('w',newline='') as f:
            fields=list(data[0]) if data else ['status','reason'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data or [{'status':'NOT_MEASURED','reason':missing}])
        (out/f'{stem}.md').write_text(f'# {number}. {title}\n\n{evidence}. n={len(rows)}. Unit: {unit}.\n\n'+(missing or 'Reproduce from the adjacent JSON/CSV; simulated policy cost/latency is not a new executed path.')+'\n')
        index.append({k:v for k,v in meta.items() if k!='rows'})
    (out/'INDEX.json').write_text(json.dumps(index,indent=2,sort_keys=True));return index
