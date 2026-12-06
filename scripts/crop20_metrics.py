"""Fixed crop20 descriptive metrics, using only supplied logits and frozen roles."""
import collections
import math


def summarize(logits, truth, labels, *, temperature=1.0, weights=None):
    n=len(truth); k=len(labels); matrix=[[0.0]*k for _ in labels]
    weights=weights or [1.0]*n
    nll=accepted=correct_accepted=correct=total=0.0
    bins=[[0.0,0.0,0.0] for _ in range(10)]; predictions=[]; accepts=[]
    for z,y,w in zip(logits,truth,weights):
        scaled=[v/temperature for v in z]; top=max(scaled)
        ex=[math.exp(v-top) for v in scaled]; p=[v/sum(ex) for v in ex]
        pred=max(range(len(p)),key=p.__getitem__); order=sorted(p,reverse=True)
        accept=order[0]>=.95 and order[0]-order[1]>=.25
        predictions.append(pred);accepts.append(accept);total+=w
        matrix[y][pred]+=w;correct+=w*(pred==y)
        # Stable logsumexp; true new4 may be absent from a16-column head.
        nll+=w*((top+math.log(sum(ex))-scaled[y]) if y<len(z) else float('inf'))
        accepted+=w*accept;correct_accepted+=w*accept*(pred==y)
        b=min(9,int(order[0]*10));bins[b][0]+=w;bins[b][1]+=w*order[0];bins[b][2]+=w*(pred==y)
    per=[]
    for i,label in enumerate(labels):
        support=sum(matrix[i]);tp=matrix[i][i];fp=sum(row[i] for row in matrix)-tp
        recall=tp/support if support else None;precision=tp/(tp+fp) if tp+fp else 0.
        f1=2*tp/(support+tp+fp) if support+tp+fp else 0.
        per.append({'label':label,'support':support,'correct':tp,'errors':support-tp,'precision':precision,'recall':recall,'f1':f1})
    present=[r for r in per if r['support']]
    return {'images':n,'weighted_denominator':total,'accuracy':correct/total if total else None,
            'macro_f1_present':sum(r['f1'] for r in present)/len(present) if present else None,
            'balanced_accuracy':sum(r['recall'] for r in present)/len(present) if present else None,
            'per_class':per,'confusion':matrix,'nll':nll/total if total and math.isfinite(nll) else None,
            'ece10':sum(abs(b[1]-b[2]) for b in bins)/total if total else None,
            'accepted':accepted,'accepted_errors':accepted-correct_accepted,
            'accepted_precision':correct_accepted/accepted if accepted else None,
            'coverage':accepted/total if total else None,'predictions':predictions,'accepts':accepts,
            'temperature':temperature,'threshold':.95,'margin':.25}


def report(all_logits, rows, labels, scene_lists):
    result={'scope':'seen development only; no final or independent-image CI',
            'unknown_false_acceptance':'unmeasured: no separately reviewed unknown cohort in this frozen manifest',
            'organ_scope':'harvested organs for new4; no leaf/whole-plant claim','models':{}}
    ids={r.get('id'):i for i,r in enumerate(rows) if r.get('id')}
    scene_weights={i:1.0 for i,r in enumerate(rows) if r['role']=='rtx_descriptive'}
    for scene in scene_lists:
        group=[ids[v] for v in scene['ids'] if v in ids and rows[ids[v]]['role']=='rtx_descriptive']
        for i in group:scene_weights[i]=1/len(group)
    for name,logits in all_logits.items():
        sections={}
        for role in ('old_val','rtx_descriptive'):
            ii=[i for i,r in enumerate(rows) if r['role']==role]
            y=[labels.index(rows[i]['label']) for i in ii];z=[logits[i] for i in ii]
            sections[role]=summarize(z,y,labels)
            if role=='old_val':
                sections['old16_conditional_argmax']=summarize([v[:16] for v in z],y,labels[:16])
                sections['new_column_steals']=sum(p>=16 for p in sections[role]['predictions'])
            else:
                sections['candidate_scene_sensitivity']=summarize(z,y,labels,weights=[scene_weights[i] for i in ii])
                sections['candidate_scene_sensitivity']['interpretation']='Possible scene-list weighted descriptive sensitivity; not confirmed specimen aggregates.'
        stress=[i for i,r in enumerate(rows) if r['role']=='rtx_stress']
        sections['rtx17_stress']={'images':len(stress),'primary_accuracy':None,'truth':'unadjudicated focal crop; no scoring/calibration/fit',
            'predicted_counts':dict(collections.Counter(labels[max(range(len(logits[i])),key=logits[i].__getitem__)] for i in stress))}
        if name=='B0':
            ii=[i for i,r in enumerate(rows) if r['role']=='old_val']
            sections['original_operational_policy']=summarize([logits[i] for i in ii],[labels.index(rows[i]['label']) for i in ii],labels,temperature=.9)
        result['models'][name]=sections
    base=result['models']['B0']['old_val']
    for name in ('H16','H20'):
        now=result['models'][name]['old_val'];deltas=[]
        for a,b in zip(base['per_class'][:16],now['per_class'][:16]):
            deltas.append({'label':a['label'],'extra_errors':b['errors']-a['errors'],'recall_delta':b['recall']-a['recall']})
        result['models'][name]['retention']={'macro_f1_delta':now['macro_f1_present']-base['macro_f1_present'],
            'per_class_integer_deltas':deltas,'passed_stop_rules':now['macro_f1_present']>=base['macro_f1_present']-.01 and all(x['recall_delta']>=-.05 for x in deltas),
            'not_statistical_noninferiority':True,'small_support_warning':'carrot6/radish9; new eggplant descriptive6',
            'paired_accepted_error_delta':now['accepted_errors']-base['accepted_errors']}
        truth=[labels.index(r['label']) for r in rows if r['role']=='old_val']
        pairs=collections.Counter()
        for y,pa,pb,aa,ab in zip(truth,base['predictions'],now['predictions'],base['accepts'],now['accepts']):
            pairs[str((bool(aa and pa!=y),bool(ab and pb!=y)))]+=1
        result['models'][name]['retention']['paired_accepted_error_table_B0_candidate']=dict(pairs)
    new=result['models']['H20']['rtx_descriptive'];newclasses=[x for x in new['per_class'] if x['support']]
    result['H20_descriptive_warning_only']={'macro_f1_below_080':new['macro_f1_present']<.80,'class_recall_below_070':[x['label'] for x in newclasses if x['recall']<.70],
            'release_eligible':False,'admin_trial_automatically_authorized':False}
    return result
