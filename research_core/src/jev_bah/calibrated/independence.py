"""Label-blind text leakage audit. Never exports query content or outcome fields."""
import hashlib
import re
from itertools import combinations

def normalized(text):return ' '.join(re.findall(r'\w+',text.casefold()))
def shingles(text,n=3):return {text[i:i+n] for i in range(max(1,len(text)-n+1))}
def similarity(a,b):return len(a&b)/len(a|b) if a|b else 1.
def audit_text(groups, source_hashes):
    sets={name:{t:(set(normalized(q).split()),shingles(normalized(q)),normalized(q),re.sub(r'\b\d+\b','<N>',normalized(q))) for t,q in rows.items()} for name,rows in groups.items()}
    clashes=[]
    for a,b in combinations(sets,2):
        for aid,x in sets[a].items():
            for bid,y in sets[b].items():
                token=similarity(x[0],y[0])
                #length bound cheaply skips impossible trigram matches
                char=similarity(x[1],y[1]) if min(len(x[1]),len(y[1]))>=.78*max(len(x[1]),len(y[1])) else 0.
                if token>=.65 or char>=.78 or x[3]==y[3]:
                    clashes.append({'sets':[a,b],'ids':[aid,bid],'token_jaccard':token,'char_trigram_jaccard':char,'numeric_template_equal':x[3]==y[3]})
    return {'status':'PASS' if not clashes else 'BLOCKED_NEAR_DUPLICATE_TASKS','source_sha256':source_hashes,'task_counts':{k:len(v) for k,v in sets.items()},
            'query_sha256':{k:{t:hashlib.sha256(v[2].encode()).hexdigest() for t,v in d.items()} for k,d in sets.items()},
            'cross_split_matches':clashes,'gold_used':False,'retrieval_or_model_outputs_used':False,
            'thresholds':{'token_jaccard':.65,'char_trigram_jaccard':.78,'numeric_template_exact':True},
            'limitations':'Conservative lexical/template audit plus sealed family registry. Does not prove absence of semantic paraphrases or unrecorded human exposure.'}
