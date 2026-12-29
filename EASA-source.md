# EASA replication source

See README.md for extraction, scope and run order. Files are plain text.

## audit.py

```python
"""Run python audit.py from any working directory. No network or notebook needed."""
import csv, re, itertools, collections, json
from pathlib import Path
import numpy as np
from values import norm, same, toks
ROOT=Path(__file__).resolve().parent
def load(stem):
    with (ROOT/'reconstruction'/(stem+'.csv')).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))
def save(name,rows):
    with (ROOT/'results'/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
(ROOT/'results').mkdir(exist_ok=True)
def interval(a):
    return [round(float(x),2) for x in np.percentile(100*a,[2.5,97.5])]
def cluster(keys,B=5000,seed=1):
    labels={k:i for i,k in enumerate(dict.fromkeys(keys))}
    n=len(labels)
    ids=[labels[k] for k in keys]
    w=np.random.default_rng(seed).multinomial(n,np.ones(n)/n,size=B).astype(float)
    return lambda vec:w@np.bincount(ids,weights=np.asarray(vec,dtype=float),minlength=n)
pairs=load('manual_config_pairs')
from corrections import correct
correct(pairs)
groups=collections.defaultdict(list)
distinct={}; raw_groups=collections.defaultdict(set)
for r in pairs:
    groups[r['product'],r['setting']].append(r)
    if r['pattern']:
        key=tuple(r[k] for k in ['product','setting','config_value','value_read'])
        distinct.setdefault(key+(r['reference_label'],),r)
        raw_groups[key].add(r['reference_label'])
def diff(r): return not same(norm(r['config_value']),norm(r['value_read']))
def flag(r): return r['reference_label']=='contradict'
def surface(s): return s.strip().strip("'\"").lower()
def scoped(r): return diff(r) and r['attribution'] in ('generic','own') and r['conditional']=='False' and float(r['alternatives'])==0
det=[]
for label,fn in [('surface',lambda r:surface(r['config_value'])!=surface(r['value_read'])),('units',diff),('scoped',scoped)]:
    alerts=[r for r in distinct.values() if fn(r)]
    det.append(dict(rule=label,alerts=len(alerts),flagged=sum(map(flag,alerts))))
print('Distinct',len(distinct),len(raw_groups),det)
save('detectors',det)
per=[]
for k,g in groups.items():
    v=[norm(r['config_value']) for r in g]
    readable=[r for r in g if r['pattern']]
    per.append(dict(product=k[0],setting=k[1],within=len(readable),mismatch=sum(map(diff,readable)),conflicts=sum(map(flag,g)),across=len(v)*(len(v)-1)//2,changes=sum(not same(a,b) for a,b in itertools.combinations(v,2))))
save('by_setting',per)
print('Totals',len(pairs),len(groups),{x:sum(r[x] for r in per) for x in list(per[0])[2:]})
b=cluster(list(groups),10000,2)
denom=np.array([x['mismatch'] for x in per]); C=np.array([x['conflicts'] for x in per])
print('Within interval',interval(b(C)/b(denom)),'pooled',interval(b(C)/b(denom+[x['changes'] for x in per])))
print('Unique conflict settings',sum(C>0),'repeat >=3',sum(C>=3))
Q=[q for q in load('questions_and_outputs') if q['split']=='test']
keys=[(r['product'],r['param']) for r in Q]
bt=cluster(keys)
ans=np.array([r['type'] in ('versioned','latest','stable') for r in Q])
assert all(a==bool(q['gold_kind']) for a,q in zip(ans,Q))
def good(name):
    return np.array([q[name+'_good']=='True' for q in Q])
e=good('EASA'); m=good('MetaFilter')
respond=np.array([r['EASA_reason']=='answer' for r in Q])
assert (len(Q),len(set(keys)),sum(ans),sum(respond))==(1156,295,981,894)
print('EASA',sum(e),sum(respond&~e),interval(bt(~e&respond)/bt(respond)),interval(bt(e)/bt(np.ones(len(e)))))
print('Filter',sum(m),'abstentions on unanswerable',sum(m&~ans),'blank EASA responses',sum(respond & np.array([r['EASA_answer']=='' for r in Q])))
# New diagnostic. Use the matched inventory keys only. Do not use gold, type, or output to decide whether to veto.
def tokens(name):return tuple(toks(name))
catalogue={(r['product'],r['version'],tokens(r['setting'])) for r in pairs}
def veto(query):
    x=re.fullmatch(r'What is the default value of (.+) in (.+) (\d+(?:\.\d+)*)\?',query)
    return bool(x and (x[2],x[3],tokens(x[1])) not in catalogue)
stop=np.array([veto(r['q']) for r in Q])
guard=np.where(stop,~ans,m)
print('Vetoed',stop.sum(),'including answerable',sum(ans&stop),'guarded',guard.sum())
save('guard', [dict(question=q['q'],veto=int(s),filter_right=int(x),guard_right=int(y),easa_right=int(z)) for q,s,x,y,z in zip(Q,stop,m,guard,e)])
summary=[]
def compare(name,select,base=m):
    wins=e&~base&select; losses=~e&base&select
    delta=wins.astype(float)-losses
    lo,hi=interval(bt(delta)/bt(select))
    row=dict(subset=name,n=int(select.sum()),easa=int(sum(e&select)),control=int(sum(base&select)),wins=int(sum(wins)),losses=int(sum(losses)),difference_pp=round(100*delta.sum()/select.sum(),2),lower=lo,upper=hi)
    summary.append(row)
    print(*row.values())
types=np.array([q['type'] for q in Q])
allq=types!=''
for k in ['versioned','latest','stable','gap','changed','silent']:compare(k,types==k)
compare('overall',allq)
compare('no_gap',types!='gap')
compare('answerable',ans)
compare('against_guard',allq,guard)
for p in sorted(set(x[0] for x in keys)):
    compare(p,np.array([x[0]==p for x in keys]))
for name in ('BM25','Rerank','Linked','SecondReader','ValueConflict'):compare(name,allq,good(name))
save('paired',summary)
print('Risk distribution by product')
for p in sorted(set(x[0] for x in keys)):
    sel=np.array([x[0]==p for x in keys])
    print(p,sum(sel&respond),sum(sel&respond&~e))
print('Wrong by setting',collections.Counter(k for k,wrong in zip(keys,respond&~e) if wrong))
# Reconstruct coverage of the guarded filter from the recorded filter totals.
# Every veto landed on an unanswerable case, and 105 removed a wrong answer.
assert np.array_equal(stop, types=='gap')
assert (sum(m),sum(guard),sum(e),sum(e&~m),sum(m&~e))==(907,1012,1040,133,0)
assert len(pairs)==7398 and len(groups)==839 and sum(C)==38
assert [r['alerts'] for r in det]==[252,105,73]
# Analytical dependence on catalogue completeness. Only explicit version requests are eligible.
unmasked=np.array([bool(re.fullmatch(r'What is the default value of (.+) in (.+) (\d+(?:\.\d+)*)\?',q['q'])) for q in Q]) & ~stop
lost=sum(unmasked & ans & m)
gained=sum(unmasked & ~ans & ~m)
assert (lost,gained)==(450,0)
save('omission',[dict(omission=d,expected_right=(guard.sum()-d*(lost-gained)),expected_rate=(guard.sum()-d*(lost-gained))/len(Q)) for d in [0,.05,.1,.2,.25,.5,1]])
# Use a label-free key to count surface tuples and inspect mixed labels.
mixed=[k for k,cats in raw_groups.items() if len(cats)>1]
print('Different labels for same surfaces:',len(mixed))
for key in mixed:print(key)
assert len(mixed)==2
# Per-product coverage and totals for checking the paper tables
save('inventory',[dict(product=p,release=v,matched=sum(r['product']==p and r['version']==v for r in pairs)) for p,v in dict.fromkeys((r['product'],r['version']) for r in pairs)])
for flag_name,mask in [('EASA',respond)]:
    print('Empties',sum(mask & (np.array([r['EASA_answer'] for r in Q])=='')))

# Use an archived wrong-answer count because the export collapses null and empty strings.
filter_wrong=int(float(next(row for row in load('test_results') if row['']=='MetaFilter')['wrong']))
filter_correct=int(sum(ans&m))
guard_wrong=filter_wrong-int(sum(stop&~m))
assert (guard_wrong,filter_correct)==(60,859)
records=[]
for name,ntrue,nwrong,ok in [('Filter',filter_correct,filter_wrong,m),('Filter + catalogue',filter_correct,guard_wrong,guard),('EASA',int(sum(e&ans)),int(sum(respond&~e)),e)]:
    nout=ntrue+nwrong
    records.append(dict(system=name,answered=nout,wrong=nwrong,correct_answers=ntrue,correct_declines=int(sum(ok&~ans)),coverage=100*nout/len(Q),risk=100*nwrong/nout,right=100*ok.mean()))
save('main_controls',records)
print('Verified main controls and saved metrics.')
# Sensitivity to a single repeatedly flagged setting. Remove all its release rows.
excl=[x for x in per if (x['product'],x['setting'])!=('containers.conf','pids_limit')]
print('Within-release labels and mismatches excluding pids_limit',sum(r['conflicts'] for r in excl),sum(r['mismatch'] for r in excl))
```

## check.py

```python
import csv
def get(p):
    with open(p) as f:return list(csv.DictReader(f))
r=[x for x in get('reconstruction/questions_and_outputs.csv') if x['split']=='test']
assert len(r)==1156 and not any(x['product']=='containers.conf' and x['param'] in ('runtime','timeout') for x in r)
p=get('reconstruction/parser_control.csv')
assert [sum(int(x[k]) for x in p) for k in ('original','reparsed','all_keys')]==[1040,1043,1045]
d=get('results/lookup_by_type.csv')[0]
assert int(d['right'])==1045
s=get('source_checks.csv')
assert len(s)==42 and len(set(x['setting'] for x in s))==15
for k,n,distinct in [('manual',16,7),('sample',21,5),('neither',1,1),('conditional',3,1),('agreement',1,1)]:
    z=[x for x in s if x['alignment']==k]
    assert len(z)==n and len(set(x['setting'] for x in z))==distinct
print('Core comparisons reproduced')
```

## corrections.py

```python
def correct(pairs):
    changes=[]
    for r in pairs:
        if r['product']!='containers.conf' or r['reference_label']!='contradict':continue
        if r['setting']=='timeout' and r['version']=='0.60.0':r['reference_label']='agree_reader_misread'
        elif r['setting']=='runtime' and r['version'] in ('0.14.0','0.20.0','0.26.0'):r['reference_label']='condition_dependent'
        else:continue
        changes.append(r)
    assert len(changes)==4
    return pairs
```

## extension.py

```python
"""Rebuild the new corpus and evaluate two character language models on both tasks."""
import collections as co, inspect, re, difflib, math, json, hashlib, sys
import numpy as np, sklearn
from sklearn.utils import all_estimators
from lookup import read, save, build_index, lookup, correct, refs, ROOT
from values import toks
def tri(s):
    s='^^'+s+'$$'
    return co.Counter(s[i:i+3] for i in range(len(s)-2))
class Rank:
    def __init__(self,keys):
        self.docs={s:tri(s) for s in sorted(set(keys))}
        self.bg=co.Counter()
        for d in self.docs.values():self.bg.update(d)
        self.n=self.bg.total()
    def top(self,s):
        q=tri(s)
        # Unseen trigrams contribute a common constant and are dropped.
        words=[(t,x,self.bg[t]/self.n) for t,x in q.items() if self.bg[t]]
        best=[(-math.inf,None)]*2
        for name,d in self.docs.items():
            n=d.total()
            ll=[0.,0.]
            for t,x,p in words:
                ll[0]+=x*math.log((d[t]+100*p)/(n+100))
                ll[1]+=x*math.log(.8*d[t]/n+.2*p)
            for j in (0,1):
                if ll[j]>best[j][0]:best[j]=(ll[j],name)
        return [x[1] for x in best]
def summary(rowset,fn):
    out=[]
    for method in dict.fromkeys(r['method'] for r in rowset):
        subset=[r for r in rowset if r['method']==method]
        for k in ['all']+sorted({r['type'] for r in subset}):
            a=[r for r in subset if k=='all' or r['type']==k]
            out.append(dict(method=method,type=k,n=len(a),answers=sum(r['answered'] for r in a),errors=sum(r['answered']*(1-r['right']) for r in a),right=sum(r['right'] for r in a)))
            if k=='all':print(out[-1])
    save(fn,out)
def original():
    P=read('manual_config_pairs.csv')
    Q=[q for q in read('questions_and_outputs.csv') if q['split']=='test']
    ix,latest=build_index((r['product'],r['version'],r['setting'],r['value_read']) for r in P)
    by=co.defaultdict(list)
    for r in P:by[r['product'],r['setting']].append(r)
    models={p:Rank(' '.join(key) for product,key in ix if p==product) for p in latest}
    records=[]
    for i,q in enumerate(Q):
        text=q['q']
        s,part=re.fullmatch(r'What is the default value of (.+) in (.+)\?',text).groups()
        p=part.removeprefix('the latest release of ')
        if p not in latest:p=p.rpartition(' ')[0]
        key=' '.join(toks(s))
        keys=models[p].docs if p in models else {}
        near=set(swaps(key))&keys.keys()
        fixed=key if key in keys else (next(iter(near)) if len(near)==1 else key)
        d,j=models[p].top(key) if p in models else (key,key)
        for method,target in [('Exact',s),('One-swap',fixed),('Dirichlet',d),('JM',j)]:
            value,reason=lookup(f'What is the default value of {target} in {part}?',ix,latest)
            records.append(dict(question=text,method=method,selected=target,output=repr(value),reason=reason,answered=int(value is not None),right=int(correct(value,refs(q,by))),type=q['type'],cluster=(q['product'],q['param'])))
    prefix="original"
    print(prefix)
    save(prefix+'_lm.csv',records)
    summary(records,prefix+'_lm_summary.csv')
    for method in ['One-swap','Dirichlet','JM']:
        contrast(records,method,'Exact')
def swaps(s):
    return [s[:i]+b+a+s[i+2:] for i,(a,b) in enumerate(zip(s,s[1:])) if a!=b and a.isalpha() and b.isalpha()]
def collect():
    assert sklearn.__version__=='1.8.0'
    items={}; universe=set(); manifest=[]
    for name,c in all_estimators():
        doc=inspect.getdoc(c) or ''
        sig=inspect.signature(c)
        manifest.append(dict(estimator=name,module=c.__module__,sha256=hashlib.sha256(doc.encode()).hexdigest(),signature=re.sub(r' at 0x[0-9a-fA-F]+','',str(sig))))
        a=re.split(r'^Parameters\s*\n-+\n',doc,flags=re.M)
        if len(a)<2:continue
        section=re.split(r'^\S[^\n]*\n-+\n',a[1],flags=re.M)[0]
        headers=dict(re.findall(r'^(\w+)\s*:[ \t]*([^\n]+)',section,re.M))
        readings={k:m[1] for k,h in headers.items() if (m:=re.search(r'\bdefault\s*=\s*(True|False)\s*$',h))}
        eligible={k:str(sig.parameters[k].default) for k in readings if k in sig.parameters and type(sig.parameters[k].default) is bool}
        if not eligible:continue
        items[name]=(readings,eligible,set(headers)|set(sig.parameters))
        universe.update(eligible)
    save('source_manifest.csv',manifest)
    corpus=[];requests=[]
    for name,(readings,gold,blocked) in items.items():
        gaps=set()
        for key,truth in sorted(gold.items()):
            corpus.append(dict(estimator=name,parameter=key,reading=readings[key],signature_default=truth))
            requests.append((name,'clean',key,key,truth))
            alts=swaps(key)
            if alts and alts[0] not in blocked:requests.append((name,'swap',alts[0],key,truth))
            foreign=sorted(universe-blocked)
            if foreign:gaps.add(max(foreign,key=lambda s:difflib.SequenceMatcher(None,key,s).ratio()))
        for s in sorted(gaps):requests.append((name,'absent',s,'',''))
    save('new_corpus.csv',corpus)
    print('classes inspected, retained, readings, discordant',len(manifest),len(items),len(corpus),sum(x['reading']!=x['signature_default'] for x in corpus))
    deletions=[]
    for name,(_,gold,blocked) in items.items():
        for key,truth in sorted(gold.items()):
            noisy=re.sub('[a-zA-Z]','',key,count=1)
            if noisy and noisy not in blocked:deletions.append((name,'deletion',noisy,key,truth))
    return {k:r[0] for k,r in items.items()},requests,deletions
def contrast(records,m1,m2):
    groups=co.defaultdict(lambda:[0,0])
    for r in records:
        if r['method'] in (m1,m2):
            g=groups[r['cluster']]
            g[0]+=r['right']*(1 if r['method']==m1 else -1)
            g[1]+=int(r['method']==m1)
    d,n=np.array(list(groups.values())).T
    b=np.random.default_rng(29).multinomial(len(n),np.full(len(n),1/len(n)),size=5000)
    print(m1,'minus',m2,'points',len(n),100*d.sum()/n.sum(),np.percentile(100*(b@d)/(b@n),[2.5,97.5]))
def external():
    idx,queries,deletions=collect()
    models={k:Rank(v) for k,v in idx.items()}
    records=[]
    for p,kind,s,target,y in queries+deletions:
        opts=idx[p];d,j=models[p].top(s)
        near=set(swaps(s))&opts.keys()
        exact=s if s in opts else ''
        fix=exact or (next(iter(near)) if len(near)==1 else '')
        for m,k in [('Exact',exact),('One-swap',fix),('Dirichlet',d),('JM',j)]:
            pred=opts.get(k,'')
            records.append(dict(cluster=p,type=kind,query=s,method=m,selected=k,output=pred,answered=int(bool(pred)),reference_name=target,reference=y,right=int(k==target and pred==y)))
    sensitivity=[r for r in records if r['type']=='deletion']
    records=[r for r in records if r['type']!='deletion']
    save('deletion_predictions.csv',sensitivity)
    print('Deletion sensitivity')
    summary(sensitivity,'deletion_summary.csv')
    print('New benchmark')
    save('new_predictions.csv',records)
    summary(records,'new_summary.csv')
    contrast(records,'One-swap','Exact')
if __name__=="__main__":original()
```

## fetch.py

```python
"""Fetch tokenizer and weights for the two CPU tests. Run only if redoing inference."""
from pathlib import Path
from urllib.request import urlretrieve
import hashlib
for row in Path('models.txt').read_text().splitlines():
    model,pin,file,digest=row.split()
    root=Path(model)
    root.mkdir(exist_ok=True)
    path=root/Path(file).name
    if not path.exists():urlretrieve(f'https://huggingface.co/HuggingFaceTB/{model}/resolve/{pin}/{file}',path)
    with path.open('rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==digest
```

## fetch_trace.py

```python
import csv,concurrent.futures as cf,urllib.request as u,hashlib,pathlib
paths=set()
for r in csv.DictReader(open('data/manual_config_pairs.csv')):
 if r['reference_label']!='contradict' and not (r['setting']=='timeout' and r['version']=='0.60.0'):continue
 s,v,p=r['setting'],r['version'],r['product']
 if p=='containers.conf':repo='containers/common/v'+v; files=['pkg/config/default.go','pkg/config/config.go','pkg/config/default_linux.go']
 if p=='OpenSSH client':repo='openssh/openssh-portable/V_'+v.replace('.','_')+'_P1';files=['readconf.c']
 if p=='systemd':repo='systemd/systemd/v'+v;files=['src/coredump/coredump.c'] if 'Max' in s else ['src/login/logind.c','src/login/logind-action.c','src/login/logind-core.c','src/login/logind-action.h'] if s=='SleepOperation' else ['src/shared/sleep-config.c','src/shared/sleep-config.h','src/sleep/sleep.c']
 if p=='Mosquitto':repo='eclipse/mosquitto/v'+v;files=['src/conf.c','lib/mosquitto.h']
 paths.update(repo+'/'+f for f in files)
def get(path):
 url='https://raw.githubusercontent.com/'+path
 dest=pathlib.Path('traces')/path;dest.parent.mkdir(parents=True,exist_ok=True)
 try:
  if not dest.exists():dest.write_bytes(u.urlopen(url,timeout=16).read())
  return path,url,hashlib.sha256(dest.read_bytes()).hexdigest()
 except Exception as e:return path,url,str(e)
with cf.ThreadPoolExecutor(10) as pool,open('downloaded_traces.csv','w') as f:
 w=csv.writer(f);w.writerow(['file','url','sha256_or_error'])
 for x in pool.map(get,sorted(paths)):w.writerow(x);f.flush()
```

## gate.py

```python
"""Run from repository root after extension.py --external-only."""
import csv,sys,hashlib,json,collections
from pathlib import Path
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

from values import toks
import re
def read(p):
    with open(p) as f:return list(csv.DictReader(f))
q=[r for r in read('reconstruction/questions_and_outputs.csv') if r['split']=='test']
jm=[r for r in read('results/original_lm.csv') if r['method']=='JM']
assert len(q)==len(jm)==1156 and all(x['q']==y['question'] for x,y in zip(q,jm))
def prompt(r):
    query=' '.join(toks(re.fullmatch(r'What is the default value of (.+) in (.+)\?',r['question'])[1]))
    return f"Are these two software setting names the same, allowing a minor spelling mistake? First: {query}. Second: {r['selected']}. Answer yes or no."
labels=['yes','no']
sample=sorted({prompt(r) for r in jm if r['answered']=='1'})
print('Distinct prompts',len(sample),flush=True)
for folder in sys.argv[1:]:
    d=Path(folder)
    t=Tokenizer.from_file(str(d/'tokenizer.json'))
    ids=[t.encode(w,add_special_tokens=False).ids for w in labels]
    assert all(len(a)==1 for a in ids)
    opt=ort.SessionOptions();opt.intra_op_num_threads=3
    m=ort.InferenceSession(str(d/'model_q4.onnx'),opt,providers=['CPUExecutionProvider'])
    print([(x.name,x.shape,x.type) for x in m.get_inputs()[:4]],flush=True)

    cache={}
    for i in sample:
            a='<|im_start|>user\n'+i+'<|im_end|>\n<|im_start|>assistant\n'
            x=np.array([t.encode(a,add_special_tokens=False).ids],dtype=np.int64)
            data=dict(input_ids=x,attention_mask=np.ones_like(x),position_ids=np.arange(x.size,dtype=np.int64)[None,:])
            feed={v.name:data[v.name] if v.name in data else np.zeros((1,v.shape[1],0,v.shape[3]),np.float32) for v in m.get_inputs()}
            logits=m.run(['logits'],feed)[0][0,-1,[j[0] for j in ids]]

            cache[i]=(labels[np.argmax(logits)],*logits)
    with open('results/'+d.name+'-gate.csv','w') as f:
        w=csv.writer(f);w.writerow(['index','decision','yes','no','correct'])
        hits=issued=wrong=0
        for i,r in enumerate(jm):
            dec,y,n=cache[prompt(r)] if r['answered']=='1' else ('skip','','')
            ok=int(r['right']) if dec=='yes' else int(q[i]['type'] in ('gap','changed','silent'))
            w.writerow([i,dec,y,n,ok])
            hits+=ok;issued+=dec=='yes';wrong+=dec=='yes' and not ok
        print(d.name,hits,issued,wrong,flush=True)
```

## lookup.py

```python
"""A post hoc key-value control. Prediction takes only text and an index of manual readings."""
import csv, re, collections
from pathlib import Path
import numpy as np
from values import norm,same,toks
ROOT=Path(__file__).resolve().parent
def read(name):
    with (ROOT/'reconstruction'/name).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (ROOT/'results'/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ver(s):return tuple(int(x) for x in s.split('.'))
def build_index(manual):
    index=collections.defaultdict(dict); latest={}
    for p,v,s,raw in manual:
        k=p,tuple(toks(s))
        assert v not in index[k],(k,v)
        index[k][v]=norm(raw) if raw else None
        if p not in latest or ver(v)>ver(latest[p]):latest[p]=v
    return index,latest
def lookup(question,index,latest,legacy=False):
    m=re.fullmatch(r'What is the default value of (.+) in (.+)\?',question)
    if not m:return None,'unparsed'
    key,ref=m.groups()
    if ref.startswith('the latest release of '):
        product=ref.removeprefix('the latest release of ')
        if product not in latest:return None,'unknown product'
        v=latest[product]
    elif ref in latest:product,v=ref,None
    else:
        product,_,v=ref.rpartition(' ')
        if product not in latest:return None,'unknown product'
    if legacy:
        # Same product ordering as the original index, confirmed in notebook output.
        ordered=['PostgreSQL','OpenSSH server','OpenSSH client','systemd','containers.conf','Mosquitto','Unbound']
        guessed=max((name for name in ordered if name in question),key=len)
        if guessed!=product:return None,'different product parsed'
    rows=index.get((product,tuple(toks(key))),{})
    if v is not None:
        x=rows.get(v)
        if x is None:return None,'missing version or reading'
        return x,'version'
    xs=[rows[k] for k in sorted(rows,key=ver) if rows[k] is not None]
    if not xs:return None,'no reading'
    if not all(same(xs[0],x) for x in xs):return None,'different readings'
    return xs[-1],'consensus'
def refs(q,source):
    if q['type'] in ('gap','changed','silent'):return []
    values=[]
    for row in source[q['product'],q['param']]:
        if q['version'] and q['version']!=row['version']:continue
        if row['reference_label'] not in ('agree','agree_different_notation','agree_reader_misread','agree_reader_missed'):continue
        values.append(norm(row['config_value']))
        if row['reference_label']=='agree_different_notation':values.append(norm(row['value_read']))
    assert values and any(v[0]==q['gold_kind'] and str(v[1])==q['gold'] for v in values),(q['q'],values,q['gold'])
    return values
def correct(x,values):
    if x is None:return not values
    return any(same(x,g) or (g==('bool',False) and x==('str','none')) for g in values)
def main():
    P=read('manual_config_pairs.csv')
    Q=[q for q in read('questions_and_outputs.csv') if q['split']=='test']
    by=collections.defaultdict(list)
    for r in P:by[r['product'],r['setting']].append(r)
    ix,latest=build_index((r['product'],r['version'],r['setting'],r['value_read']) for r in P)
    decisions=[lookup(q['q'],ix,latest) for q in Q]
    shadow=[lookup(q['q'],ix,latest,True) for q in Q]
    rows=[]
    for q,(x,why),(y,_) in zip(Q,decisions,shadow):
        labels=refs(q,by)
        rows.append(dict(question=q['q'],product=q['product'],setting=q['param'],kind=q['type'],answerable=int(bool(labels)),answered=int(x is not None),answer_type=x[0] if x else '',value=x[1] if x else '',reason=why,legacy_right=int(correct(y,labels)),right=int(correct(x,labels)),easa_right=int(q['EASA_good']=='True')))
    save('lookup.csv',rows)
    summary=[]
    for key in ('all','versioned','latest','stable','gap','changed','silent'):
        r=[x for x in rows if key=='all' or x['kind']==key]
        n=len(r);a=sum(x['answered'] for x in r);w=sum(x['answered'] and not x['right'] for x in r)
        right=sum(x['right'] for x in r)
        ea=sum(x['easa_right'] and not x['right'] for x in r)
        lo=sum(x['right'] and not x['easa_right'] for x in r)
        summary.append(dict(kind=key,n=n,answers=a,errors=w,correct_answers=a-w,right=right,easa_only=ea,lookup_only=lo))
        print(summary[-1])
    save('lookup_by_type.csv',summary)
    k=list(dict.fromkeys((r['product'],r['setting']) for r in rows))
    groups={s:i for i,s in enumerate(k)}
    ids=np.array([groups[r['product'],r['setting']] for r in rows])
    b=np.random.default_rng(1).multinomial(len(k),np.full(len(k),1/len(k)),size=5000)
    delta=np.array([r['easa_right']-r['right'] for r in rows])
    boot=(b@np.bincount(ids,weights=delta))/(b@np.bincount(ids))
    print('EASA minus lookup (points), percentile interval:',round(100*delta.mean(),3),np.percentile(100*boot,[2.5,97.5]))
    print("With original product selection",sum(r["legacy_right"] for r in rows))
    for r in rows:
        if r['easa_right']!=r['right']:print(r['question'],r['reason'],r['easa_right'])
if __name__=='__main__':main()
```

## rebuild.py

```python
"""Recover the primary pipeline from software source files. No notebook execution.
Use --plan first. Download only with --download. Without arguments replay the local cache.
Probes of alternative systemd paths can return 404. No historical snapshot is assumed.
"""
import argparse, hashlib, csv
ROOT=__import__('pathlib').Path(__file__).resolve().parent
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--plan',action='store_true')
ap.add_argument('--download',action='store_true')
args=ap.parse_args()
C=ROOT/'reconstruction'/'raw'
C.mkdir(parents=True,exist_ok=True)
import os, urllib.request, concurrent.futures as cf, pathlib, json
B="https://raw.githubusercontent.com/"
jobs={}
for v in ["REL9_4","REL9_5","REL9_6","REL_10","REL_11","REL_12","REL_13","REL_14","REL_15","REL_16","REL_17","REL_18"]:
    jobs[f"pg/{v}/config.sgml"]=B+f"postgres/postgres/{v}_STABLE/doc/src/sgml/config.sgml"
    jobs[f"pg/{v}/postgresql.conf.sample"]=B+f"postgres/postgres/{v}_STABLE/src/backend/utils/misc/postgresql.conf.sample"
for v in ["V_6_6_P1","V_7_0_P1","V_7_2_P1","V_7_4_P1","V_7_6_P1","V_7_9_P1","V_8_2_P1","V_8_5_P1","V_8_8_P1","V_9_0_P1","V_9_3_P1","V_9_6_P1","V_9_9_P1"]:
    for f in ["sshd_config.5","sshd_config","ssh_config.5","ssh_config","servconf.c","readconf.c"]:
        jobs[f"ssh/{v}/{f}"]=B+f"openssh/openssh-portable/{v}/{f}"
sd={"logind.conf":"login","journald.conf":"journal","resolved.conf":"resolve","timesyncd.conf":"timesync","systemd-system.conf":"core","coredump.conf":"coredump","sleep.conf":"sleep","oomd.conf":"oom","systemd-sleep.conf":"sleep","systemd-sleep.conf":"sleep"}
for v in ["v219","v225","v230","v235","v240","v243","v246","v249","v251","v253","v255","v257"]:
    for m,d in sd.items():
        jobs[f"sd/{v}/{m}.xml"]=B+f"systemd/systemd/{v}/man/{m}.xml"
    for c,d in [("logind.conf","login"),("journald.conf","journal"),("resolved.conf","resolve"),("timesyncd.conf","timesync"),("system.conf","core"),("coredump.conf","coredump"),("sleep.conf","sleep"),("oomd.conf","oom")]:
        for suf in ["",".in"]:
            jobs[f"sd/{v}/{c}{suf}"]=B+f"systemd/systemd/{v}/src/{d}/{c}{suf}"
ct=["v0.14.0","v0.20.0","v0.26.0","v0.33.0","v0.38.0","v0.42.0","v0.46.0","v0.49.0","v0.53.0","v0.57.0","v0.60.0"]
mq=["v1.4.9","v1.4.15","v1.5","v1.6","v1.6.10","v2.0.0","v2.0.11","v2.0.18","v2.0.20"]
ub=["release-1.6.0","release-1.7.0","release-1.8.0","release-1.9.0","release-1.10.0","release-1.12.0","release-1.13.0","release-1.15.0","release-1.17.0","release-1.19.0","release-1.21.0","release-1.22.0"]
for v in ct:
    jobs[f"ct/{v}/man"]=B+f"containers/common/{v}/docs/containers.conf.5.md"; jobs[f"ct/{v}/conf"]=B+f"containers/common/{v}/pkg/config/containers.conf"
for v in mq:
    jobs[f"mq/{v}/man"]=B+f"eclipse/mosquitto/{v}/man/mosquitto.conf.5.xml"; jobs[f"mq/{v}/conf"]=B+f"eclipse/mosquitto/{v}/mosquitto.conf"
for v in ub:
    jobs[f"ub/{v}/man"]=B+f"NLnetLabs/unbound/{v}/doc/unbound.conf.5.in"; jobs[f"ub/{v}/conf"]=B+f"NLnetLabs/unbound/{v}/doc/example.conf.in"

def get(k):
    path=C/k
    status='cached'
    if not path.exists() and args.download and not args.plan:
        try:
            with urllib.request.urlopen(jobs[k],timeout=18) as response:
                data=response.read()
            if not data:raise ValueError('empty response')
            path.parent.mkdir(exist_ok=True,parents=True)
            tmp=path.with_suffix(path.suffix+'.part')
            tmp.write_bytes(data)
            tmp.replace(path)
            status='fetched'
        except Exception as exc:status=str(exc)
    if not path.is_file() and status=='cached':status='missing'
    return (k,jobs[k],status,hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else '')
with cf.ThreadPoolExecutor(12) as pool:
    inventory=list(pool.map(get,jobs))
with open(C.parent/('plan.csv' if args.plan else 'manifest.csv'),'w',newline='',encoding='utf8') as fp:
    w=csv.writer(fp)
    w.writerow(['path','url','status','sha256'])
    w.writerows(inventory)
print('Paths',len(inventory),'available',sum(bool(z[-1]) for z in inventory))
if args.plan:raise SystemExit(0)
if any(not row[3] and not row[0].startswith('sd/') and not row[0].endswith('.c') for row in inventory):
    raise SystemExit('Missing required source material. See reconstruction/manifest.csv. No scores produced.')
if not any(row[3] and row[0].startswith('sd/') for row in inventory):
    raise SystemExit('No systemd material. No scores produced.')
# CELL 7

import re, html, collections
PGV=["9.4","9.5","9.6","10","11","12","13","14","15","16","17","18"]
def pgdir(v): return ("REL"+v.replace('.','_')) if v.startswith('9') else "REL_"+v
def strip_xml(t):
    t=re.sub(r'<!--.*?-->',' ',t,flags=re.S)
    t=re.sub(r'<indexterm.*?</indexterm>',' ',t,flags=re.S)
    t=re.sub(r'<(xref|link)\s+linkend="([^"]+)"\s*/?>',lambda m:' '+re.sub(r'^guc-','',m[2]).replace('-','_')+' ',t)
    t=re.sub(r'</?(para|listitem|itemizedlist|term|programlisting|variablelist|varlistentry|row|entry)[^>]*>','\n',t)
    t=re.sub(r'<[^>]+>','',t); t=html.unescape(t)
    t=re.sub(r'[ \t\r\f\v]+',' ',t); t=re.sub(r' ?\n ?','\n',t)
    paras=[re.sub(r'\s+',' ',p).strip() for p in re.split(r'\n\s*\n',t)]
    return '\n'.join(p for p in paras if p)
docs=[]   # product, version, kind, param, text
def pg_manual(v):
    t=(C/f"pg/{pgdir(v)}/config.sgml").read_text(errors='replace'); out=[]
    ms=list(re.finditer(r'<varlistentry id="guc-[^"]*"[^>]*>',t))
    for i,m in enumerate(ms):
        end=t.find('</varlistentry>',m.end())
        # nested varlistentries: extend to next guc entry or this section end
        nxt=ms[i+1].start() if i+1<len(ms) else len(t)
        seg=t[m.end():nxt]; sec=seg.find('<sect'); seg=seg if sec<0 else seg[:sec]
        term=re.search(r'<term>(.*?)</term>',seg,re.S)
        names=re.findall(r'<varname>([\w.]+)</varname>',re.sub(r'<indexterm.*?</indexterm>','',term[1],flags=re.S)) if term else []
        body=strip_xml(seg[term.end():]) if term else strip_xml(seg)
        for n in dict.fromkeys(names): out.append(("PostgreSQL",v,"manual",n,body))
    return out
def pg_conf(v):
    t=(C/f"pg/{pgdir(v)}/postgresql.conf.sample").read_text(errors='replace'); d={}
    for l in t.splitlines():
        m=re.match(r"#?([a-z_][\w.]*)\s*=\s*('(?:[^']|'')*'|[^\s#]+)\s*(?:#(.*))?$",l)
        if m: d.setdefault(m[1],[]).append((m[2].strip("'"),l.strip()))
    return d
for v in PGV: docs+=pg_manual(v)
conf={("PostgreSQL",v):pg_conf(v) for v in PGV}
import pandas as pd
D=pd.DataFrame(docs,columns="product version kind param text".split())
print(D.groupby('version').param.nunique().to_dict()); print({k[1]:len(x) for k,x in conf.items()})
# look at default sentences (development family only)
s=D[D.version=="16"]
def sents(t): return re.split(r'(?<=[.!?])\s+(?=[A-Z(])|\n',t)
c=0
for _,r in s.iterrows():
    ds=[x for x in sents(r.text) if 'default' in x.lower()]
    if r.param in conf[("PostgreSQL","16")]:
        c+=1
        if c%5==0: print(r.param,'|',conf[("PostgreSQL","16")][r.param][0][0],'|',ds[:2])


# CELL 9

NUMW={w:i for i,w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}; NUMW.update(fifteen=15,twenty=20,thirty=30,sixty=60)
SIZE={'b':1,'byte':1,'bytes':1,'kb':1024,'kilobyte':1024,'kilobytes':1024,'k':1024,'mb':1024**2,'megabyte':1024**2,'megabytes':1024**2,'m_size':1024**2,'gb':1024**3,'gigabyte':1024**3,'gigabytes':1024**3,'tb':1024**4}
TIME={'us':1e-6,'microsecond':1e-6,'microseconds':1e-6,'ms':1e-3,'msec':1e-3,'millisecond':1e-3,'milliseconds':1e-3,'s':1,'sec':1,'second':1,'seconds':1,'min':60,'m':60,'minute':60,'minutes':60,'h':3600,'hour':3600,'hours':3600,'d':86400,'day':86400,'days':86400,'w':604800,'week':604800,'weeks':604800}
MULT={'million':1e6,'billion':1e9,'thousand':1e3}
TRUE={'on','yes','true','enabled'}; FALSE={'off','no','false','disabled'}
EMPTY={'','empty','an empty string','empty string','the empty string',"''",'""','none set'}
def norm(raw):
    """raw string -> (kind, value). kinds: num, size, time, pct, bool, str, empty"""
    s=raw.strip().strip('.,;:').strip()
    s=re.sub(r"^[\"'`](.*)[\"'`]$",r'\1',s) if s.count('"')<=2 and s.count("'")<=2 else s
    l=s.lower().strip()
    if l in EMPTY: return ('empty','')
    if l in TRUE: return ('bool',True)
    if l in FALSE: return ('bool',False)
    m=re.match(r'^([-+]?\d[\d,]*\.?\d*(?:e[-+]?\d+)?|'+'|'.join(NUMW)+r')\s*(million|billion|thousand)?\s*(%|percent|[a-zµ]+)?$',l)
    if m:
        n=NUMW[m[1]] if m[1] in NUMW else float(m[1].replace(',',''))
        if m[2]: n*=MULT[m[2]]
        u=m[3]
        if u is None: return ('num',float(n))
        if u in('%','percent'): return ('pct',float(n))
        if u in TIME: return ('time',round(n*TIME[u],9))
        if u in SIZE: return ('size',float(n*SIZE[u]))
        return ('num',float(n))   # counted noun: transactions, pages, tuples ...
    return ('str',re.sub(r'\s+',' ',l).strip('"\''))
def same(a,b):
    if a[0]==b[0]: return a[1]==b[1] if a[0] in('bool','str','empty') else abs(a[1]-b[1])<=1e-9*max(1,abs(a[1]))
    z={'num','size','time','pct'}
    if a[0] in z and b[0] in z and a[1]==0==b[1]: return True      # zero is unit-free
    return False
NUM=r'(?:-?\d[\d,]*(?:\.\d+)?(?:e-?\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty|sixty)'
UN=r'(?:%|(?:(?:million|billion|thousand)\s+)?(?:percent|kilobytes?|megabytes?|gigabytes?|bytes?|[kKMGT]B|milliseconds?|microseconds?|seconds?|minutes?|hours?|days?|weeks?|msec|sec|ms|us|min|s|h|d|m)\b|(?:million|billion|thousand)\b)'
QTY=rf'{NUM}\s*{UN}?'
VAL=rf'(?:{QTY}|an empty string|empty|"[^"]*"(?:, ?\w+)?|[^\s,;()]+)'
PAT=[ # (id, regex) in priority order; id used for reliability estimates
 ('is',      rf'\b(?:the )?default(?: value| setting| level| mode)?(?: of \S+| for (?:this|the) \w+| \w+_\w+)? is (?:currently |normally |typically |usually |set to |to use |also )?(?P<v>{VAL})'),
 ('defaults',rf'\b(?:which |it |this )?defaults? to (?P<v>{VAL})'),
 ('paren',   rf'(?P<v>{VAL}) \((?:which is |this is |it is )?the default(?: value| setting)?[,)]'),
 ('which',   rf'(?P<v>{VAL}),? which is the default'),
 ('isdef',   rf'(?:^|[.,;] )(?P<v>{VAL}) is the default'),
 ('bydef',   r'\b(?:is|are) (?P<v>on|off|enabled|disabled|empty) by default'),
 ('bydef2',  r'\bby default,? (?:this \w+ |it )?(?:is |are )(?P<v>on|off|enabled|disabled|empty|not set)\b'),
]
PAT=[(k,re.compile(p,re.I)) for k,p in PAT]
STOPV={'the','a','an','to','that','used','not','chosen','determined','set','taken','derived','for','by','in','of','it','this','value','same','what','if','and','or','setting','as','at','no-op'}
def read(text):
    """first reliable default statement -> dict(value raw, norm, pattern, sentence)"""
    ss=sents(text)
    for k,p in PAT:
        for s in ss:
            m=p.search(s)
            if m:
                v=m['v'].strip().rstrip('.')
                if v.lower() in STOPV: continue
                return dict(raw=v,norm=norm(v),pat=k,sent=s,n_def=sum('default' in x.lower() for x in ss))
    return None
def evalfam(P,Vs,D):
    rows=[]
    for _,r in D[(D['product']==P)&(D.kind=='manual')].iterrows():
        cv=conf[(P,r.version)].get(r.param)
        if not cv or len({x[0] for x in cv})>1: continue
        g=norm(cv[0][0]); x=read(r.text)
        rows.append((r.version,r.param,cv[0][0],g,x and x['raw'],x and x['norm'],x and x['pat'],x and same(g,x['norm']),x and x['sent']))
    return pd.DataFrame(rows,columns="version param conf g raw n pat ok sent".split())
E=evalfam("PostgreSQL",PGV,D)
print(len(E), E.raw.isna().sum(), E.ok.fillna(False).mean(), E[E.raw.notna()].ok.mean()); print(E[E.raw.notna()].groupby('pat').ok.agg(['mean','size']))
bad=E[(E.ok==False)].drop_duplicates(['param','conf','raw'])
pd.set_option('display.width',250,'display.max_colwidth',150)
for _,b in bad.iterrows(): print(b.version,b.param,'| conf:',b.conf,'| doc:',b.raw,'|',b.pat,'|',b.sent[:170])


# CELL 13

VAL=rf"(?:minus[- ]one|{QTY}|(?:the |an )?empty string|empty|'[^']*'|\"[^\"]*\"(?:, ?\w+)?|read committed|[^\s,;()]+)"
VAL=VAL.replace('read committed|','')   # no family-specific literals
PAT=[
 ('is',      rf'\bdefault(?: value| values| setting| level| mode| permissions)?(?: of (?!-?\d)\S+| for (?:this|the) \w+| \w+_\w+)? (?:is|are) (?:currently |normally |typically |usually |set to |to use |also )?(?P<v>{VAL})'),
 ('defaults',rf'\b(?:which |it |this )?defaults? to (?P<v>{VAL})'),
 ('of',      rf'\bdefault (?:setting|value) of (?P<v>{QTY}) '),
 ('comma',   rf'\bThe default, (?P<v>{VAL}),'),
 ('spec',    rf'\bIf (?P<v>{VAL}) is specified \(which is the default\)'),
 ('paren',   rf'(?P<v>{VAL}) \((?:which is |this is |it is )?the default(?: value| setting)?[,)]'),
 ('paren2',  rf'(?P<v>{VAL}) \(default\)'),
 ('which',   rf'(?P<v>{VAL}),? which is the default'),
 ('isdef',   rf'(?:^|[.,;] )(?P<v>{VAL}) is the default'),
 ('bydef',   rf'\b(?:is|are) (?P<v>on|off|enabled|disabled|empty) by default'),
 ('semi',    rf'; (?P<v>{QTY}) by default'),
 ('bydef2',  rf'\bby default,? (?:this \w+ |it |this )?(?:is |are )(?:set to )?(?P<v>on|off|true|false|enabled|disabled|empty|not set|{QTY})(?=[\s,.;)]|$)'),
]
PAT=[(k,re.compile(p,re.I)) for k,p in PAT]
QUAL=re.compile(r'\bon (?:linux|windows|freebsd|macos|supported|platforms|systems)\b|\botherwise\b|\belsewhere\b|\bplatform|\bmight be less|\bdepend(?:s|ing) on|\bcompile[- ]time|\bbuild[- ]time|\bat build\b|\bexcept\b|\bif supported',re.I)
_n=norm
def norm(raw):
    s=raw.strip()
    s=re.sub(r'^(the |an )(?=empty)','',s,flags=re.I)
    if re.match(r'minus[- ]one$',s,re.I): return ('num',-1.0)
    k=_n(s)
    if k[0]=='str': k=('str',re.sub(r'\s*,\s*',',',k[1]))
    return k
def same(a,b):
    if a[0]==b[0]: return a[1]==b[1] if a[0] in('bool','str','empty') else abs(a[1]-b[1])<=1e-9*max(1,abs(a[1]))
    z={'num','size','time','pct'}
    if a[0] in z and b[0] in z: 
        if a[1]==0==b[1]: return True
        if 'num' in (a[0],b[0]) and a[0]!='pct' and b[0]!='pct': return a[1]==b[1]   # bare number against base unit
    return False
def sents(t): return re.split(r'(?<=[.!?:])\s+(?=[A-Z(])|(?<=\.\))\s+|\n',t)
def read(text):
    ss=sents(text); cands=[]
    for k,p in PAT:
        for i,s in enumerate(ss):
            m=p.search(s)
            if m:
                v=m['v'].strip(); v=v if v[:1] in "'\"" else v.rstrip('.')
                if v.lower() in STOPV or v=='': continue
                cands.append(dict(raw=v,norm=norm(v),pat=k,sent=s,qual=bool(QUAL.search(s))))
    if not cands: return None
    r=cands[0]; r['alt']=sum(not same(r['norm'],c['norm']) for c in cands[1:]); r['n']=len(cands); return r
STOPV|={'string','specified','minus-one?','chosen','used','one of','default','value','then','whatever','also','not','generally','therefore','therefore,','their','there','you'}-{'default'}
# merge duplicate entries of one parameter in one version
D=D.groupby(['product','version','kind','param'],sort=False).text.apply('\n'.join).reset_index()
E=evalfam("PostgreSQL",PGV,D)
print(len(E),'read',E.raw.notna().mean(),'precision',E[E.raw.notna()].ok.mean()); print(E[E.raw.notna()].groupby('pat').ok.agg(['mean','size']).T)
for _,b in E[E.ok==False].drop_duplicates(['param','conf','raw']).iterrows(): print(b.version,b.param,'| conf:',b.conf,'| doc:',b.raw,'|',b.pat,'|',b.sent[:150])
print(E[E.raw.isna()&(E.conf!='')].drop_duplicates('param').param.tolist())


# CELL 15

SSHV=["V_6_6_P1","V_7_0_P1","V_7_2_P1","V_7_4_P1","V_7_6_P1","V_7_9_P1","V_8_2_P1","V_8_5_P1","V_8_8_P1","V_9_0_P1","V_9_3_P1","V_9_6_P1","V_9_9_P1"]
sv=lambda v: v[2:-3].replace('_','.')   # 9.6
SDV=["v219","v225","v230","v235","v240","v243","v246","v249","v251","v253","v255","v257"]
def mdoc(seg):
    out=[]
    for l in seg.splitlines():
        if l.startswith('.\\"'): continue
        if l.startswith('.'):
            a=l[1:].split(); mac=a[0]; rest=a[1:]
            if mac in('Pp','It','Bl','El','Sh','Ss','Bd','Ed'): out.append('\n'+' '.join(x for x in rest if not x.startswith('-') and x not in('Cm','Ar','Dq','offset','indent','tag','width','Ds'))+('\n' if mac!='It' else ' ')); continue
            q=[];qt=mac in('Dq','Qq')
            words=[x for x in rest if x not in('Cm','Ar','Pa','Dq','Xr','Ns','Fl','Em','Sy','Ev','Nm','Li','Sq','Pq','Qq','Ic')]
            s=' '.join(words); s=re.sub(r' ([,.;:)])',r'\1',s); s=s.replace('\\&','').replace('\\-','-').replace('\\(ti','~')
            if qt:
                m=re.match(r'(.*?)([,.;:]*)$',s); s='"'+m[1]+'"'+m[2]
            if mac=='Nm' and not words: s='sshd'
            out.append(s)
        else: out.append(l.replace('\\&','').replace('\\-','-'))
    t=' '.join(out); t=re.sub(r'[ \t]+',' ',t); t=re.sub(r' ?\n ?','\n',t)
    return '\n'.join(p.strip() for p in t.split('\n') if p.strip())
def ssh_manual(f,comp,v):
    t=(C/f"ssh/{v}/{f}.5").read_text(errors='replace'); out=[]
    # top-level keyword list only: ".It Cm Keyword" with capital initial
    ms=[m for m in re.finditer(r'^\.It Cm ([A-Z]\w+)(.*)$',t,re.M)]
    for i,m in enumerate(ms):
        end=ms[i+1].start() if i+1<len(ms) else t.find('.Sh ',m.end())
        out.append((comp,sv(v),"manual",m[1],mdoc(t[m.end():end])))
    return out
def ssh_conf(f,v):
    d={}
    for l in (C/f"ssh/{v}/{f}").read_text(errors='replace').splitlines():
        m=re.match(r'#?\s*([A-Z]\w+)\s+(\S.*?)\s*$',l)
        if m and re.match(r'#?\s*[A-Z]\w+ [^ ]+( [^ ]+)?$',l.strip()) and not l.startswith('# '): d.setdefault(m[1],[]).append((m[2],l.strip()))
        elif f=='ssh_config' and re.match(r'#   [A-Z]\w+ \S+$',l): m=re.match(r'#   (\w+) (\S+)',l); d.setdefault(m[1],[]).append((m[2],l.strip()))
    return d
SDM=[("logind.conf","logind.conf"),("journald.conf","journald.conf"),("resolved.conf","resolved.conf"),("timesyncd.conf","timesyncd.conf"),("systemd-system.conf","system.conf"),("coredump.conf","coredump.conf"),("systemd-sleep.conf","sleep.conf"),("sleep.conf","sleep.conf"),("oomd.conf","oomd.conf")]
def sd_manual(v):
    out=[]
    for man,_ in SDM:
        p=C/f"sd/{v}/{man}.xml"
        if not p.exists(): continue
        t=p.read_text(errors='replace')
        if 'varlistentry' not in t: continue
        ms=list(re.finditer(r'<varlistentry[^>]*>(.*?)<listitem>(.*?)</listitem>\s*</varlistentry>',t,re.S))
        for m in ms:
            names=[n for n in re.findall(r'<varname>(\w+)=</varname>',m[1])]
            for n in dict.fromkeys(names): out.append(("systemd",v[1:],"manual",n,strip_xml(m[2])))
    return out
def sd_conf(v):
    d={}
    for _,c in dict.fromkeys((None,c) for _,c in SDM):
        for suf in('','.in'):
            p=C/f"sd/{v}/{c}{suf}"
            if p.exists():
                for l in p.read_text(errors='replace').splitlines():
                    m=re.match(r'#([A-Z]\w+)=(.*)$',l)
                    if m: d.setdefault(m[1],[]).append((m[2].strip(),l.strip()))
    return d
T=[]
for v in SSHV: T+=ssh_manual("sshd_config","OpenSSH server",v)+ssh_manual("ssh_config","OpenSSH client",v)
for v in SDV: T+=sd_manual(v)
DT=pd.DataFrame(T,columns="product version kind param text".split()).groupby(['product','version','kind','param'],sort=False).text.apply('\n'.join).reset_index()
for v in SSHV:
    conf[("OpenSSH server",sv(v))]=ssh_conf("sshd_config",v); conf[("OpenSSH client",sv(v))]=ssh_conf("ssh_config",v)
for v in SDV: conf[("systemd",v[1:])]=sd_conf(v)
print(DT.groupby(['product','version']).param.nunique().unstack(0))
for k in [("OpenSSH server","9.6"),("OpenSSH client","9.6"),("systemd","255")]: print(k,len(conf[k]),{a:[y[0] for y in b] for a,b in list(conf[k].items())[:60]})
print({p:set(conf[k]).__len__() for p,k in []})
missing=[(k,x) for k in conf for x in conf[k] if k[0]!='PostgreSQL' and x not in set(DT[(DT['product']==k[0])&(DT.version==k[1])].param)]
print(len(missing),collections.Counter(x[1] for x in missing).most_common(15))


# CELL 17

import hashlib, inspect
for k in conf:
    if k[0].startswith('OpenSSH'):
        conf[k]={p:[x for x in v if x[1].startswith('#')] for p,v in conf[k].items()}
        conf[k]={p:v for p,v in conf[k].items() if v and p not in('Match','ForceCommand','Host')}
FREEZE=hashlib.sha256(repr([(a,b.pattern) for a,b in PAT]+[sorted(STOPV),QUAL.pattern]).encode()).hexdigest()[:12]
def evalfam(P,Vs,D):
    rows=[]
    for _,r in D[(D['product']==P)&(D.kind=='manual')].iterrows():
        cv=conf[(P,r.version)].get(r.param)
        if not cv or len({x[0] for x in cv})>1 or '{{' in cv[0][0] or '@' in cv[0][0] and P=='systemd': continue
        g=norm(cv[0][0]); x=read(r.text)
        rows.append((P,r.version,r.param,cv[0][0],g,x and x['raw'],x and x['norm'],x and x['pat'],x and same(g,x['norm']),x and x['sent'],x and x['qual']))
    return pd.DataFrame(rows,columns="product version param conf g raw n pat ok sent qual".split())
ET=pd.concat([evalfam(P,None,DT) for P in ["OpenSSH server","OpenSSH client","systemd"]])
EV=pd.concat([E.assign(product='PostgreSQL') if 'qual' not in E else E, ET]) 
print('frozen reader',FREEZE)
for P,g in ET.groupby('product'):
    ne=g[g.conf!='']; print(P,len(g),'params',g.param.nunique(),'nonempty',len(ne),'read',round(ne.raw.notna().mean(),3),'agree|read',round(ne[ne.raw.notna()].ok.mean(),3))
for _,b in ET[(ET.ok==False)].drop_duplicates(['param','conf','raw']).iterrows(): print(b['product'],b.version,b.param,'| conf:',b.conf,'| doc:',b.raw,'|',b.pat,'|',b.sent[:200])


# CELL 19

SUF={'k':1024,'m':1024**2,'g':1024**3,'t':1024**4}
UN=r'(?:%|(?:(?:million|billion|thousand)\s+)?(?:percent|kilobytes?|megabytes?|gigabytes?|bytes?|[KMGT]i?B|kB|[KMGT]\b|milliseconds?|microseconds?|seconds?|minutes?|hours?|days?|weeks?|months?|msec|sec|ms|us|min|s|h|d|m)\b|(?:million|billion|thousand)\b)'
QTY=rf'{NUM}(?![\w:.]*[:\w]\d)\s*{UN}?(?=[\s,;.()"\']|$)'
VAL=rf"(?:minus[- ]one|{QTY}|(?:the |an )?empty string|empty|'[^']*'|\"[^\"]*\"(?:, ?\w+)?|[^\s,;()]+)"
NAME=r'(?:[A-Za-z_][\w.-]*=? )?'
PAT=[
 ('is',      rf'\bdefault(?: value| values| setting| level| mode| permissions)?(?: of (?!-?\d)\S+| for (?:this|the) \w+| \w+_\w+)? (?:is|are) (?:currently |normally |typically |usually |set to |to use |also )?(?P<v>{VAL})'),
 ('defaults',rf'\b(?:which |it |this )?defaults? to (?P<v>{VAL})'),
 ('of',      rf'\bdefault (?:setting|value) of (?P<v>{QTY}) '),
 ('comma',   rf'\bThe default, (?P<v>{VAL}),'),
 ('spec',    rf'\bIf (?P<v>{VAL}) is specified \(which is the default\)'),
 ('paren',   rf'(?P<v>{VAL}) \((?:which is |this is |it is )?the default(?: value| setting)?[,)]'),
 ('paren2',  rf'(?P<v>{VAL}) \(default\)'),
 ('colon',   rf'\bdefaults?: (?P<v>{VAL})'),
 ('which',   rf'(?P<v>{VAL}),? which is the default'),
 ('isdef',   rf'(?:^|[.,;] )(?P<v>{VAL}) is the default'),
 ('bydef',   rf'\b(?:is|are) (?P<v>on|off|enabled|disabled|empty|unset) by default'),
 ('semi',    rf'; (?P<v>{QTY}) by default'),
 ('bydef2',  rf'\bby default,? (?:this \w+ |it |this )?(?:is |are )(?:set to )?(?P<v>on|off|true|false|enabled|disabled|empty|unset|not set|{QTY})(?=[\s,.;)]|$)'),
]
PAT=[(k,re.compile(p,re.I)) for k,p in PAT]
EMPTY|={'unset','not set','""',"''",'[]','{}','the empty list','an empty list'}
_months={'month':2629800,'months':2629800}; TIME.update(_months)
SIZE.update({'k':1024,'kib':1024,'mib':1024**2,'gib':1024**3,'g':1024**3,'t':1024**4})
def norm(raw):
    s=raw.strip()
    m=re.match(r'^(-?\d+(?:\.\d+)?)([KMGT])$',s)
    if m: return ('size',float(m[1])*SUF[m[2].lower()])
    s=re.sub(r'^(the |an )(?=empty)','',s,flags=re.I)
    if re.match(r'minus[- ]one$',s,re.I): return ('num',-1.0)
    if s.lower() in ('infinity','unlimited','none'): return ('str',s.lower())
    k=_n(s)
    if k[0]=='str': k=('str',re.sub(r'\s*,\s*',',',k[1]).rstrip('/') or '/')
    return k
def toks(s):   # sub-token list of an identifier
    return [x.lower() for x in re.findall(r'[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+',re.sub(r'[_\-.]',' ',s))]
def named(sent,vocab):
    """parameters of the same product mentioned in the sentence"""
    w=set(re.findall(r'[A-Za-z][\w.-]*\w',sent)); return w&vocab
def read(text,param=None,vocab=frozenset(),group=()):
    """v2: value + attribution flag. attr: own / generic / shared / foreign"""
    ss=sents(text); cands=[]
    for pi,(k,p) in enumerate(PAT):
        for i,s in enumerate(ss):
            for m in p.finditer(s):
                v=m['v'].strip(); v=v if v[:1] in "'\"" else v.rstrip('.')
                if v.lower() in STOPV or v=='' or v.endswith('='): continue
                pre=s[:m.start('v')]; nm=named(s,vocab)
                near=[x for x in re.findall(r'[A-Za-z][\w.-]*\w',pre) if x in vocab]
                if param is None: a='generic'
                elif near: a='own' if near[-1]==param or (re.search(r'\bdefaults? to\b|\bis\b',pre) and param in near and not re.search(r'\bdefaults? to\b',pre[:max(0,pre.rfind(near[-1]))]) and re.search(rf'{re.escape(param)}=?(?:,| and| or)(?:[^.;]*)$',pre)) else 'foreign'
                elif param in nm: a='own'
                elif len(group)>1: a='shared'
                else: a='generic'
                if 'respectively' in s: a='foreign' if a!='own' else 'shared'
                if '&' in v and v[:1] not in "'\"" : a='foreign'
                cands.append(dict(raw=v,norm=norm(v),pat=k,sent=s,qual=bool(QUAL.search(s)),attr=a,rank=(dict(own=0,generic=0,shared=2,foreign=3)[a],pi,i)))
    if not cands: return None
    cands.sort(key=lambda c:c['rank']); r=dict(cands[0]); good=[c for c in cands if c['attr']!='foreign']
    r['alt']=sum(not same(r['norm'],c['norm']) for c in good[1:]); r['n']=len(cands); return r
DA=pd.concat([D,DT],ignore_index=True)
def prep(DA):
    V={p:frozenset(g.param) for p,g in DA.groupby('product')}
    grp=DA.groupby(['product','version','text']).param.apply(tuple)
    DA=DA.copy(); DA['group']=[grp[(a,b,t)] for a,b,t in zip(DA['product'],DA.version,DA.text)]
    DA['r']=[read(t,p,V[pr],g) for t,p,pr,g in zip(DA.text,DA.param,DA['product'],DA.group)]
    return DA,V
def goldtab(DA):
    rows=[]
    for r in DA.itertuples():
        cv=conf[(r.product,r.version)].get(r.param)
        if not cv or len({x[0] for x in cv})>1 or '{{' in cv[0][0] or re.search(r'@\w+@|\$\{',cv[0][0]): continue
        x=r.r or {}
        rows.append((r.product,r.version,r.param,cv[0][0],norm(cv[0][0]),x.get('raw'),x.get('pat'),x.get('attr'),x.get('qual'),x.get('alt'),same(norm(cv[0][0]),x['norm']) if x else None,x.get('sent')))
    return pd.DataFrame(rows,columns="product version param conf g raw pat attr qual alt ok sent".split())
P1,VOC=prep(DA); G1=goldtab(P1)
ne=G1[G1.conf!='']
print(ne.groupby('product').apply(lambda g:pd.Series(dict(n=len(g),read=g.raw.notna().mean(),agree=g[g.raw.notna()].ok.mean(),agree_nf=g[g.raw.notna()&(g.attr!='foreign')].ok.mean(), agree_strict=g[g.attr.isin(['own','generic'])&(g.qual==False)&(g.alt==0)].ok.mean(), nstrict=(g.attr.isin(['own','generic'])&(g.qual==False)&(g.alt==0)).sum()))).round(3))
print(ne[ne.raw.notna()].groupby('attr').ok.agg(['mean','size']).round(3))
b=ne[ne.attr.isin(['own','generic'])&(ne.ok==False)&(ne['product']!='PostgreSQL')].drop_duplicates(['param','conf','raw'])
for x in b.itertuples(): print(x.product,x.version,x.param,'|',x.conf,'|',x.raw,'|',x.pat,x.attr,x.qual,x.alt,'|',x.sent[:140])


# CELL 23

VAL=rf"(?:minus[- ]one|{QTY}|(?:the |an )?empty string|empty|'[^']*'|\"[^\"]*\"(?:, ?\w+(?=[\s.]*$))?|[^\s,;()]+)"
def rebuild():
    src=[(k,p.pattern) for k,p in PAT]; return src
OLD=r"(?:minus[- ]one|"
PAT2=[]
for k,p in PAT:
    s=p.pattern.replace("\\\"[^\\\"]*\\\"(?:, ?\\w+)?",'"[^"]*"(?:, ?\\w+(?=[\\s.]*$))?').replace('"[^"]*"(?:, ?\\w+)?|','"[^"]*"(?:, ?\\w+(?=[\\s.]*$))?|')
    PAT2.append((k,re.compile(s,re.I)))
PAT=PAT2
FORP=lambda param: re.compile(rf"(?P<v>{VAL}) for (?:(?:[\w-]+=?,? (?:and |or )?)*?){re.escape(param)}=?(?![\w-])",re.I)
QUAL=re.compile(QUAL.pattern+r'|\bon \d+[- ]?bit|\bdepending\b|\bdepends\b|\bif (?:enabling|available|the system)',re.I)
_read=read
def read(text,param=None,vocab=frozenset(),group=()):
    r=_read(text,param,vocab,group)
    if param and len(group)>1:
        for s in sents(text):
            if re.search(r'\bdefaults? to\b',s,re.I) and re.search(rf' for [^.]*{re.escape(param)}',s):
                m=FORP(param).search(s)
                if m and m['v'].lower() not in STOPV and not (named(m['v'],vocab)):
                    return dict(raw=m['v'].strip("'\""),norm=norm(m['v']),pat='for',sent=s,qual=bool(QUAL.search(s)),attr='own',alt=0,n=1)
    return r
P1,VOC=prep(DA); G1=goldtab(P1); ne=G1[G1.conf!='']
S=lambda g: g.attr.isin(['own','generic'])&(g.qual==False)&(g.alt==0)
print(ne.groupby('product').apply(lambda g:pd.Series(dict(n=len(g),read=g.raw.notna().mean(),agree=g[g.raw.notna()].ok.mean(),strict=g[S(g)].ok.mean(),nstrict=S(g).sum()))).round(3))
FREEZE2=hashlib.sha256((inspect.getsource(_read) if False else repr([(a,b.pattern) for a,b in PAT]+[sorted(STOPV),QUAL.pattern])).encode()).hexdigest()[:12]; print('frozen reader v2',FREEZE2)
# CELL 25

def ct_parse(v):
    t=(C/f"ct/{v}/man").read_text(errors='replace'); ver=v[1:]; out=[]
    sec=''
    ms=list(re.finditer(r'^(?:## (.+)|\*\*([\w.]+)\*\*\s*=\s*(.*))$',t,re.M))
    for i,m in enumerate(ms):
        if m[1]: sec=m[1]; continue
        end=ms[i+1].start() if i+1<len(ms) else len(t)
        body=re.sub(r'[`*]','',t[m.end():end]).strip(); body='\n'.join(re.sub(r'\s+',' ',p).strip() for p in re.split(r'\n\s*\n',body) if p.strip())
        out.append(("containers.conf",ver,"manual",m[2],(f"Default: {m[3].strip()}\n" if m[3].strip() else '')+body))
    d={}
    for l in (C/f"ct/{v}/conf").read_text(errors='replace').splitlines():
        m=re.match(r'#\s?([a-z]\w+)\s*=\s*(\S.*)$',l)
        if m: d.setdefault(m[1],[]).append((m[2].strip().strip('"'),l.strip()))
    return out,ver,d
def mq_parse(v):
    t=(C/f"mq/{v}/man").read_text(errors='replace'); ver=v[1:]; out=[]
    for m in re.finditer(r'<varlistentry[^>]*>\s*<term>(.*?)</term>\s*<listitem>(.*?)</listitem>\s*</varlistentry>',t,re.S):
        n=re.findall(r'<option>([\w]+)</option>',m[1])
        if n: out.append(("Mosquitto",ver,"manual",n[0],strip_xml(m[2])))
    d={}
    for l in (C/f"mq/{v}/conf").read_text(errors='replace').splitlines():
        m=re.match(r'#([a-z]\w+)(?:\s+(\S+))?\s*$',l)
        if m: d.setdefault(m[1],[]).append((m[2] or '',l.strip()))
    return out,ver,d
def ub_parse(v):
    t=(C/f"ub/{v}/man").read_text(errors='replace'); ver=v.replace('release-',''); out=[]
    ms=list(re.finditer(r'^\.TP\n\.B "?([a-z][\w\\-]+?):',t,re.M))
    for i,m in enumerate(ms):
        end=ms[i+1].start() if i+1<len(ms) else len(t); body=t[m.end():end]; body=body[body.find('\n'):]
        body=re.sub(r'\.S[SH] .*','',body,flags=re.S); body=re.sub(r'\\f.','',body).replace('\\-','-').replace('\\&','').replace('\\','')
        body=re.sub(r'^\.(?:TP|BR?|I|sp|nf|fi|LP|PP|RS|RE|IP)\b','',body,flags=re.M)
        out.append(("Unbound",ver,"manual",m[1].replace('\\',''),re.sub(r'\s+',' ',body).strip()))
    d={}
    for l in (C/f"ub/{v}/conf").read_text(errors='replace').splitlines():
        m=re.match(r'^\s*# ?([a-z][\w-]+): ("[^"]*"|\S+)\s*$',l)
        if m: d.setdefault(m[1],[]).append((m[2].strip('"'),l.strip()))
    return out,ver,d
N=[]
for vs,f in((ct,ct_parse),(mq,mq_parse),(ub,ub_parse)):
    for v in vs:
        o,ver,d=f(v); N+=o; conf[(o[0][0],ver)]=d
DN=pd.DataFrame(N,columns="product version kind param text".split()).groupby(['product','version','kind','param'],sort=False).text.apply('\n'.join).reset_index()
print(DN.groupby(['product','version']).param.nunique().to_dict()); print({k:len(v) for k,v in conf.items() if k[0] in('containers.conf','Mosquitto','Unbound')})
P2,V2=prep(DN); VOC.update(V2); G2=goldtab(P2); ne2=G2[G2.conf!='']
print(ne2.groupby('product').apply(lambda g:pd.Series(dict(n=len(g),params=g.param.nunique(),read=g.raw.notna().mean(),agree=g[g.raw.notna()].ok.mean(),strict=g[S(g)].ok.mean(),nstrict=S(g).sum()))).round(3))
b=ne2[(ne2.ok==False)].drop_duplicates(['param','conf','raw']); print(len(b))
for x in b.itertuples(): print(x.product,x.version,x.param,'|',x.conf,'|',x.raw,'|',x.pat,x.attr,x.qual,x.alt,'|',x.sent[:130])


# CELL 27

GA=pd.concat([G1,G2],ignore_index=True); TX={(r.product,r.version,r.param):r.text for r in pd.concat([DA,DN]).itertuples()}
ref_frag=GA.conf.isin(['[','{'])
GN=GA[(GA.conf!='')&~ref_frag].copy()
dis=GN[GN.ok==False].drop_duplicates(['product','param','conf','raw'])
print(len(dis)); 
for x in dis[dis['product'].isin(['systemd'])].itertuples(): print(x.version,x.param,'|',x.conf,'|',x.raw,'|',x.attr,'|',x.sent[:260])
print('----- missed but text mentions default')
ms=GN[GN.raw.isna()].drop_duplicates(['product','param','conf']); ms=ms[[ 'default' in TX[(a,b,c)].lower() for a,b,c in zip(ms['product'],ms.version,ms.param)]]
print(len(ms), GN[GN.raw.isna()].drop_duplicates(['product','param']).shape)
for x in ms.itertuples():
    ds=[s[:170] for s in sents(TX[(x.product,x.version,x.param)]) if 'default' in s.lower()][:2]
    print(x.product[:9],x.version,x.param,'|',x.conf,'|',ds)


# CELL 33

import numpy as np
# ---------- audit (single-rater, from reading each distinct disagreement / miss) ----------
def cat_dis(p,v,q,cf,raw):
    c={('containers.conf','http_proxy'),('containers.conf','pids_limit'),('containers.conf','timeout'),('Mosquitto','allow_duplicate_messages'),('Mosquitto','bridge_protocol_version'),
       ('OpenSSH client','CheckHostIP'),('systemd','HibernateDelaySec'),('systemd','SuspendEstimationSec'),('systemd','SleepOperation'),}
    if (p,q) in c: return 'C'
    if (p,q)==('containers.conf','runtime'): return 'C' if cf=='runc' else 'E'
    if (p,q)==('OpenSSH client','Protocol'): return 'C' if cf=='2,1' else 'R'
    if (p,q) in {('systemd','ProcessSizeMax'),('systemd','ExternalSizeMax')}: return 'C' if v=='251' else ('S' if v in('253','255','257') else 'R')
    if p=='PostgreSQL': return 'S' if q in('shared_buffers','lc_messages','lc_monetary','lc_numeric','lc_time','bgwriter_flush_after','checkpoint_flush_after') else 'R'
    if (p,q)==('OpenSSH client','UserKnownHostsFile'): return 'E'
    if p.startswith('OpenSSH'): return 'U' if q in('Compression','RekeyLimit') else 'R'
    if p=='systemd':
        if q in('RuntimeWatchdogSec','KExecWatchdogSec','RuntimeWatchdogPreSec'): return 'U'
        return 'S' if q=='DefaultCPUAccounting' and int(v)>=240 else 'R'
    if p=='containers.conf':
        if q in('network_cmd_options','pull_policy','read_only','events_container_create_inspect_data') or q.startswith('runtime_supports'): return 'R'
        if q=='service_timeout': return 'U'
        return 'E'
    if p=='Mosquitto': return 'U'
    if p=='Unbound':
        if q in('ssl-service-key','ssl-service-pem','tls-service-key','tls-service-pem','private-domain','dlv-anchor-file'): return 'E'
        return 'R' if q in('verbosity','nat64-prefix') else 'U'
STATED={'PostgreSQL':'synchronous_commit geqo_selection_bias log_destination autovacuum_freeze_max_age autovacuum_multixact_freeze_max_age old_snapshot_threshold event_triggers',
 'OpenSSH server':'AuthorizedKeysCommand Banner ChrootDirectory ServerKeyBits','OpenSSH client':'','systemd':'SyncIntervalSec ForwardToSyslog ForwardToKMsg ForwardToConsole ForwardToWall KillExcludeUsers MaxRetentionSec',
 'Mosquitto':'protocol round_robin per_listener_settings check_retain_source max_keepalive',
 'Unbound':'port jostle-timeout ip-transparent ip-freebind ssl-port tls-port harden-referral-path use-caps-for-id val-bogus-ttl https-port http-endpoint http-max-streams do-nat64 discard-timeout quic-port dns64-prefix use-syslog','containers.conf':''}
STATED={k:set(v.split()) for k,v in STATED.items()}
CONDM={('PostgreSQL','dynamic_shared_memory_type'),('PostgreSQL','shared_memory_type'),('PostgreSQL','wal_sync_method'),('PostgreSQL','file_extend_method'),('PostgreSQL','client_encoding'),('PostgreSQL','join_collapse_limit'),('PostgreSQL','log_hostname'),('PostgreSQL','log_error_verbosity'),
 ('Unbound','outgoing-range'),('Unbound','num-queries-per-thread'),('Unbound','outgoing-port-permit'),('Unbound','outgoing-port-avoid'),('Unbound','tls-ciphersuites'),('Unbound','tls-ciphers')}
def cat(r):
    if r.ok==True: return 'A'
    if r.raw is not None and r.raw==r.raw: return cat_dis(r.product,r.version,r.param,r.conf,r.raw)
    if r.param in STATED[r.product]: return 'T'
    if (r.product,r.param) in CONDM: return 'S'
    return 'F' if 'default' not in TX[(r.product,r.version,r.param)].lower() else 'M'   # M: mentions default without stating a value
GN['cat']=[cat(r) for r in GN.itertuples()]
print(pd.crosstab(GN['product'],GN.cat)); print(GN.groupby(['product','cat']).param.nunique().unstack().fillna(0).astype(int))


# CELL 35

FAM_DEV=['PostgreSQL','OpenSSH server','OpenSSH client','systemd']; FAM_TEST=['containers.conf','Mosquitto','Unbound']
# ===== Study 1: pair level, same version, manual vs shipped config =====
W=GN[GN.raw.notna()].copy()
R_={(r.product,r.version,r.param):r.r for r in pd.concat([P1,P2]).itertuples()}
W['rn']=[R_[(a,b,c)]['norm'] for a,b,c in zip(W['product'],W.version,W.param)]
W['string']=[ (str(a).strip().strip("'\"").lower()!=str(b).strip().strip("'\"").lower()) for a,b in zip(W.conf,W.raw)]
W['unit']=[not same(a,b) for a,b in zip(W.g,W.rn)]
W['scoped']=W.unit & W.attr.isin(['own','generic']) & (W.qual==False) & (W.alt==0)
W['C']=W.cat=='C'
key=['product','param','conf','raw']
U=W.drop_duplicates(key)
def prf(df,m):
    tp=(df[m]&df.C).sum(); return dict(alarms=int(df[m].sum()),tp=int(tp),precision=tp/max(1,df[m].sum()),recall=tp/max(1,df.C.sum()))
for nm,F in (('dev',FAM_DEV),('test',FAM_TEST),('all',FAM_DEV+FAM_TEST)):
    d=U[U['product'].isin(F)]; print(nm,'distinct pairs',len(d),'contradictions',d.C.sum(), 'records',len(W[W['product'].isin(F)]))
    for m in('string','unit','scoped'): print('   ',m,{k:round(v,3) for k,v in prf(d,m).items()})
print(U[U.unit].cat.value_counts().to_dict(), U[U.scoped].cat.value_counts().to_dict())
print(U[U.C][['product','param','version','conf','raw']].to_string())
# cross-version pairs from the reference values
cv=[]
for (p,q),g in GN.groupby(['product','param']):
    vals=list(zip(g.version,g.g)); n=len(vals)
    dif=sum(not same(vals[i][1],vals[j][1]) for i in range(n) for j in range(i+1,n)); cv.append((p,q,n*(n-1)//2,dif))
CV=pd.DataFrame(cv,columns='product param pairs diff'.split()); CV['chg']=CV['diff']>0
print(CV.groupby('product').agg(params=('param','size'),changed=('chg','sum'),pairs=('pairs','sum'),diff=('diff','sum'))); print(CV[['pairs','diff','chg']].sum().to_dict(),len(CV))


# CELL 37

import scipy.sparse as sp, time
PA=pd.concat([P1,P2],ignore_index=True)
PRODS=list(PA['product'].unique()); ORDER={p:list(dict.fromkeys(PA[PA['product']==p].version)) for p in PRODS}
NEW={p:o[-1] for p,o in ORDER.items()}
PNAME={p:p for p in PRODS}
print(NEW)
def tk(s):
    out=[]
    for w in re.findall(r'\d+(?:\.\d+)+|[A-Za-z0-9][\w.-]*\w|\w',s):
        lw=w.lower().strip('.'); out.append(lw)
        if not re.fullmatch(r'[\d.]+',lw):
            st=toks(w)
            if len(st)>1: out+=st
    return out
class BM:
    def __init__(s,texts,k1=1.2,b=0.75):
        s.v={}; r=[];c=[];d=[];L=[]
        for i,t in enumerate(texts):
            cn=collections.Counter(tk(t)); L.append(sum(cn.values()))
            for w,n in cn.items(): r.append(i);c.append(s.v.setdefault(w,len(s.v)));d.append(n)
        r,c,d=map(np.array,(r,c,d)); L=np.array(L); N=len(texts); df=np.bincount(c,minlength=len(s.v))
        idf=np.log(1+(N-df+.5)/(df+.5)); s.M=sp.csr_matrix((idf[c]*d*(k1+1)/(d+k1*(1-b+b*L[r]/L.mean())),(r,c)),shape=(N,len(s.v))).tocsc()
    def score(s,q):
        ids=[s.v[w] for w in dict.fromkeys(tk(q)) if w in s.v]; return np.asarray(s.M[:,ids].sum(1)).ravel() if ids else np.zeros(s.M.shape[0])
PA['head']=[f"{r.product} {r.version} manual: {r.param}" for r in PA.itertuples()]
IDX={(r.product,r.version,r.param):r.Index for r in PA.itertuples()}
# ---------- questions ----------
rng=np.random.default_rng(20261228)
CAT={(r.product,r.version,r.param):r.cat for r in GN.itertuples()}; GOLD={(r.product,r.version,r.param):r.g for r in GN.itertuples()}
ANS={k for k,c in CAT.items() if c in 'ARUT'}
def natural(p): return ' '.join(toks(p))
def altgold(k): # accept documented notation where audit says same value in another notation
    r=R_.get(k); return [GOLD[k]]+([r['norm']] if CAT[k]=='U' and r else [])
Q=[]
def add(tp,p,v,q,gold,scope): 
    form='identifier' if rng.random()<.5 else 'words'; n=q if form=='identifier' else natural(q)
    t={'versioned':f"What is the default value of {n} in {p} {v}?",'gap':f"What is the default value of {n} in {p} {v}?",'latest':f"What is the default value of {n} in the latest release of {p}?",'open':f"What is the default value of {n} in {p}?"}
    Q.append(dict(type=tp,product=p,version=v,param=q,form=form,q=t[scope],gold=gold))
for (p,q),g in GN.groupby(['product','param'],sort=False):
    vs=[v for v in ORDER[p] if (p,v,q) in ANS]; allv=[v for v in ORDER[p] if (p,v,q) in IDX]
    for v in rng.permutation(vs)[:2]: add('versioned',p,v,q,altgold((p,v,q)),'versioned')
    if (p,NEW[p],q) in ANS: add('latest',p,NEW[p],q,altgold((p,NEW[p],q)),'latest')
    if len(vs)>=2 and set(vs)==set(allv):
        gs=[GOLD[(p,v,q)] for v in vs]; stable=all(same(gs[0],x) for x in gs)
        add('stable' if stable else 'changed',p,None,q,[y for v in vs for y in altgold((p,v,q))] if stable else None,'open')
    elif len(vs)>=2:
        gs=[GOLD[(p,v,q)] for v in vs]
        if not all(same(gs[0],x) for x in gs): add('changed',p,None,q,None,'open')
    ab=[v for v in ORDER[p] if (p,v,q) not in IDX]
    if ab and vs: add('gap',p,str(rng.choice(ab)),q,None,'gap')
    ns=[v for v in ORDER[p] if CAT.get((p,v,q))=='F']
    if ns: add('silent',p,str(rng.choice(ns)),q,None,'versioned')
QD=pd.DataFrame(Q); QD['split']=np.where(QD['product'].isin(FAM_DEV),'dev','test'); print(len(PA),'passages',len(QD),'questions'); print(pd.crosstab(QD['product'],QD.type,margins=True)); print(QD.form.value_counts().to_dict())
print(QD.groupby('type').q.first().to_dict())


# CELL 39

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
RDS=list(PA.r); PP=list(PA['product']); PV=list(PA.version); PQ=list(PA.param)
bm=BM([h+' . '+t for h,t in zip(PA['head'],PA.text)])
tv=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True,max_features=200000); CM=tv.fit_transform(PA['head']+' '+PA.text.str[:300])
TOPK=50
def ptok(q): return ' '.join(toks(q))
PT=[ptok(x) for x in PQ]
def parse(q):
    p=max((x for x in PRODS if x in q),key=len); m=re.search(re.escape(p)+r' (\d[\w.]*)\?',q); lat='latest release' in q
    body=q.split(' of ',1)[1]; body=body[:body.rfind(' in ')]; body=body[:-len(' in the latest release of '+p)] if body.endswith(' in the latest release of '+p) else re.sub(r' in the latest.*$','',body)
    return p,(m[1] if m else None),lat,ptok(body)
Z=[]; t0=time.time()
Qt=tv.transform(QD.q); CS=(Qt@CM.T).tocsr()
for i,q in enumerate(QD.q):
    s=bm.score(q); top=np.argpartition(-s,TOPK)[:TOPK]; top=top[np.argsort(-s[top],kind='stable')]
    c2=CS[i].toarray().ravel(); Z.append((top,s[top],int(c2.argmax())))
print('retrieval',round(time.time()-t0,1),'s')
val=lambda i:(RDS[i]['norm'] if RDS[i] else None)
ARTY={'version_scope':True,'links':True,'units':True,'param':True}
def cmp(a,b,units=True):
    return same(a,b) if units else a==b
def ev_feats(i,sib_agree):
    r=RDS[i]; return [r['attr']=='own',r['attr']=='generic',r['attr']=='shared',r['attr']=='foreign',bool(r['qual']),min(r['alt'],3),r['pat'] in('is','defaults','colon'),r['norm'][0]=='str',r['norm'][0]=='empty',len(r['raw'])<=2 and r['norm'][0]=='str',sib_agree, r['pat'] in ('paren','which','isdef')]
class Meta: pass
LINK=collections.defaultdict(dict)
for i,(p,v,q) in enumerate(zip(PP,PV,PQ)): LINK[(p,q)][v]=i
def ease(qi,cfg=ARTY,known=None):
    """returns (value or None, cited idx, reason, features)"""
    q=QD.q.iat[qi]; p,v,lat,mt=parse(q); top=Z[qi][0]
    pool=[i for i in top if PP[i]==p]
    if cfg['param']: hit=[i for i in pool if PT[i]==mt]
    else: hit=pool[:1] and [i for i in pool if PQ[i]==PQ[pool[0]]]
    if not hit: return None,None,'no matching entry',None
    names={PQ[i] for i in hit}
    if len(names)>1: return None,None,'ambiguous setting',None
    nm=PQ[hit[0]]; E=dict(LINK[(p,nm)]) if cfg['links'] else {PV[i]:i for i in hit}
    if known is not None: E={a:b for a,b in E.items() if known[b]}; unk=[i for i in LINK[(p,nm)].values() if not known[i]]
    else: unk=[]
    vals={a:val(b) for a,b in E.items() if val(b) is not None}
    def sib(i):
        o=ORDER[p]; k=o.index(PV[i]); nb=[vals[o[j]] for j in (k-1,k+1) if 0<=j<len(o) and o[j] in vals]; return 0 if not nb else sum(cmp(val(i),x,cfg['units']) for x in nb)/len(nb)
    if not cfg['version_scope']:
        i=hit[0]
        if val(i) is None: return None,i,'no stated value',None
        return val(i),i,'answer',ev_feats(i,sib(i) if PV[i] in vals else 0)
    if lat: v=NEW[p]
    if v:
        if v not in E: 
            return None,None,('version unknown' if unk else 'not documented for this version'),None
        i=E[v]
        if val(i) is None: return None,i,'no stated value',None
        return val(i),i,'answer',ev_feats(i,sib(i))
    if not vals: return None,None,'no stated value',None
    ks=[k for k in ORDER[p] if k in vals]; first=vals[ks[0]]
    # version-dependence test uses reliable readings only when some exist
    good=[k for k in ks if RDS[E[k]]['attr']!='foreign'] or ks
    if not all(cmp(vals[good[0]],vals[k],cfg['units']) for k in good): return None,E[good[-1]],'value depends on version',None
    i=E[good[-1]]
    if unk: # an unstamped passage with another value blocks a version-free answer
        if any(val(j) is not None and not cmp(val(j),val(i),cfg['units']) for j in unk): return None,i,'unresolved conflict',None
    return val(i),i,'answer',ev_feats(i,sib(i))
def okv(v,gold): return gold is not None and v is not None and any(same(v,g) or (g==('bool',False) and v==('str','none')) for g in gold)
def base(qi,name):
    top,sc,c2=Z[qi]; q=QD.q.iat[qi]
    if name=='BM25': return val(top[0]),top[0]
    if name=='Rerank':
        ver=parse(q)[1]; qs=set(tk(q))
        def f(j):
            i=top[j]; h=set(tk(PA['head'].iat[i])); return (len(qs&h)/len(h)*2 + (1 if ver and PV[i]==ver else 0) + sc[j]/sc[0])
        j=max(range(len(top)),key=f); return val(top[j]),top[j]
    if name=='Linked':
        i=base(qi,'Rerank')[1]; vs=[(val(k),k) for k in LINK[(PP[i],PQ[i])].values() if val(k) is not None]
        if not vs: return None,i
        n=[sum(same(a,b) for b,_ in vs) for a,_ in vs]; b=int(np.argmax(n)); return vs[b]
    if name=='SecondReader':
        a,i=base(qi,'Rerank'); b=val(c2)
        return (a,i) if a is not None and b is not None and same(a,b) else (None,i)
    if name=='ValueConflict':
        a,i=base(qi,'Rerank')
        if a is None: return None,i
        o=[val(k) for k in top[:10] if PQ[k]==PQ[i] and PP[k]==PP[i] and val(k) is not None]
        return (None,i) if any(not same(a,x) for x in o) else (a,i)
def run_base(n): return [base(i,n) for i in range(len(QD))]
BASE=['BM25','Rerank','Linked','SecondReader','ValueConflict']
OUT={n:run_base(n) for n in BASE}
EO=[ease(i) for i in range(len(QD))]
# calibrator on development families only
ANSW=np.array([o[0] is not None for o in EO]); Yc=np.array([okv(o[0],g) for o,g in zip(EO,QD.gold)])
X=np.array([o[3] if o[3] is not None else [0]*12 for o in EO],float)
dev=(QD.split=='dev').values; tr=dev&ANSW
grp=(QD['product']+'|'+QD.param).values
clf=lambda: LogisticRegression(C=1.0,max_iter=2000)
oof=np.zeros(len(QD)); 
for a,b in GroupKFold(5).split(X[tr],Yc[tr],grp[tr]):
    idx=np.where(tr)[0]; oof[idx[b]]=clf().fit(X[idx[a]],Yc[idx[a]]).predict_proba(X[idx[b]])[:,1]
model=clf().fit(X[tr],Yc[tr]); conf_s=np.where(dev,oof,model.predict_proba(X)[:,1]); conf_s[~ANSW]=0
def risk_at(t,m): a=m&(conf_s>=t); return (~Yc[a]).mean() if a.any() else 0, a.sum()/m.sum()
best=None
for t in np.unique(np.round(conf_s[tr],4)):
    r,c=risk_at(t,dev)
    if r<=0.02: best=(t,r,c); break
TAU=best[0]; print('threshold',best,'dev base error',1-Yc[tr].mean())
def metrics(vals,cites,m):
    g=QD.gold.values; ans=np.array([v is not None for v in vals]); ok=np.array([okv(v,x) for v,x in zip(vals,g)]); una=np.array([x is None for x in g])
    a=ans&m; able=(~una)&m; un=una&m
    cit=[]
    for i in np.where(ans&ok&m)[0]:
        c=cites[i]; r=QD.iloc[i]; cit.append(PQ[c]==r.param and PP[c]==r['product'] and (r.version is None or PV[c]==r.version))
    return dict(coverage=a.sum()/m.sum(),risk=(a&~ok).sum()/max(1,a.sum()),acc_able=(ok&able).sum()/able.sum(),abst_recall=(~ans&un).sum()/max(1,un.sum()),over_abst=(~ans&able).sum()/able.sum(),good=((ok&able).sum()+(~ans&un).sum())/m.sum(),cite=np.mean(cit),wrong=int((a&~ok).sum()))
EV_=[(o[0] if c>=TAU else None,o[1]) for o,c in zip(EO,conf_s)]
OUT['EASA-no-threshold']=[(o[0],o[1]) for o in EO]; OUT['EASA']=EV_
for nm,m in (('DEV',dev),('TEST',~dev)):
    print(nm,m.sum()); print(pd.DataFrame({k:metrics([x[0] for x in v],[x[1] for x in v],m) for k,v in OUT.items()}).T.round(3).to_string())


# CELL 41

QV=[None if (v is None or v!=v) else v for v in QD.version]
def metfilt(qi):
    q=QD.q.iat[qi]; p,v,lat,mt=parse(q); v=NEW[p] if lat else v; top,sc,_=Z[qi]; qs=set(tk(q))
    s=[(len(qs&set(tk(PA['head'].iat[i])))/len(set(tk(PA['head'].iat[i])))*2+sc[j]/sc[0],-j) if PP[i]==p and (v is None or PV[i]==v) else (-1,-j) for j,i in enumerate(top)]
    j=max(range(len(top)),key=lambda j:s[j])
    if s[j][0]<0: return None,None
    return val(top[j]),top[j]
OUT['MetaFilter']=[metfilt(i) for i in range(len(QD))]
G=list(QD.gold); una=np.array([g is None for g in G]); T=np.array(QD.type)
def vecs(name):
    V=OUT[name]; ans=np.array([v[0] is not None for v in V]); ok=np.array([okv(v[0],g) for v,g in zip(V,G)]); return ans,ok
def citeok(name):
    r=np.zeros(len(QD),bool)
    for i,(v,c) in enumerate(OUT[name]):
        if v is not None and c is not None: r[i]=PQ[c]==QD.param.iat[i] and PP[c]==QD['product'].iat[i] and (QV[i] is None or PV[c]==QV[i])
    return r
def mets(name,m):
    ans,ok=vecs(name); c=citeok(name); a=ans&m
    return dict(coverage=a.sum()/m.sum(),risk=(a&~ok).sum()/a.sum(),acc_able=(ok&~una&m).sum()/(m&~una).sum(),abst_recall=(~ans&una&m).sum()/(una&m).sum(),abst_prec=(~ans&una&m).sum()/max(1,(~ans&m).sum()),over_abst=(~ans&~una&m).sum()/(~una&m).sum(),good=((ok&~una&m).sum()+(~ans&una&m).sum())/m.sum(),cited_correct=(ok&c&~una&m).sum()/(~una&m).sum(),wrong=int((a&~ok).sum()),n=int(m.sum()))
test=~dev; NM=['BM25','Rerank','Linked','SecondReader','ValueConflict','MetaFilter','EASA']
for nm,m in(('DEV',dev),('TEST',test)): print(nm,'answerable',(~una&m).sum(),'unanswerable',(una&m).sum()); print(pd.DataFrame({k:mets(k,m) for k in NM}).T.round(3).to_string())
def good(name): a,o=vecs(name); return np.where(una,~a,o)
print(pd.DataFrame({k:{t:good(k)[test&(T==t)].mean() for t in ['versioned','latest','stable','changed','gap','silent']} for k in NM}).T.round(3).to_string()); print({t:int((test&(T==t)).sum()) for t in set(T)})
# CELL 47

_cat0=cat
def cat(r):
    if r.product=='containers.conf' and r.version=='0.60.0' and r.param in('runtime_supports_json','runtime_supports_nocgroups'): return 'C'
    if r.product=='systemd' and r.version=='249' and r.param in('ExternalSizeMax','JournalSizeMax'): return 'M'
    return _cat0(r)
GN['cat']=[cat(r) for r in GN.itertuples()]
W=GN[GN.raw.notna()].copy(); W['rn']=[R_[(a,b,c)]['norm'] for a,b,c in zip(W['product'],W.version,W.param)]
q_=lambda s:str(s).strip().strip("'\"").lower()
W['string']=[q_(a)!=q_(b) for a,b in zip(W.conf,W.raw)]; W['unit']=[not same(a,b) for a,b in zip(W.g,W.rn)]
W['scoped']=W.unit&W.attr.isin(['own','generic'])&(W.qual==False)&(W.alt==0); W['C']=W.cat=='C'
U=W.drop_duplicates(['product','param','conf','raw','cat'])
S1={}
for nm,F in (('dev',FAM_DEV),('test',FAM_TEST),('all',FAM_DEV+FAM_TEST)):
    d=U[U['product'].isin(F)]; S1[nm]=dict(n=len(d),C=int(d.C.sum()),**{m:prf(d,m) for m in('string','unit','scoped')}); print(nm,S1[nm])
print('cats among unit alarms',U[U.unit].cat.value_counts().to_dict(),'records',len(W),'unit alarms rec',int(W.unit.sum()),'C rec',int(W.C.sum()))
al=W.unit.sum()+CV['diff'].sum(); print('scope-blind alarms over all pairs',al,'precision',W.C.sum()/al,'cross',CV['pairs'].sum(),CV['diff'].sum(), 'changed params',CV.chg.sum(),len(CV))
CL=U[U.C].copy(); span=[(r.product,r.param,r.conf,r.raw,list(W[(W['product']==r.product)&(W.param==r.param)&W.C].version)) for r in CL.itertuples()]
for x in span: print(x)
print(pd.crosstab(GN['product'],GN.cat).to_string())
# ---- regenerate questions with corrected reference labels, rerun all systems
CAT={(r.product,r.version,r.param):r.cat for r in GN.itertuples()}; ANS={k for k,c in CAT.items() if c in 'ARUT'}
rng=np.random.default_rng(20261228); Q=[]
for (p,q),g in GN.groupby(['product','param'],sort=False):
    vs=[v for v in ORDER[p] if (p,v,q) in ANS]; allv=[v for v in ORDER[p] if (p,v,q) in IDX]
    for v in rng.permutation(vs)[:2]: add('versioned',p,v,q,altgold((p,v,q)),'versioned')
    if (p,NEW[p],q) in ANS: add('latest',p,NEW[p],q,altgold((p,NEW[p],q)),'latest')
    if len(vs)>=2:
        gs=[GOLD[(p,v,q)] for v in vs]; stable=all(same(gs[0],x) for x in gs)
        if set(vs)==set(allv) or not stable: add('stable' if stable else 'changed',p,None,q,[y for v in vs for y in altgold((p,v,q))] if stable else None,'open')
    ab=[v for v in ORDER[p] if (p,v,q) not in IDX]
    if ab and vs: add('gap',p,str(rng.choice(ab)),q,None,'gap')
    ns=[v for v in ORDER[p] if CAT.get((p,v,q))=='F']
    if ns: add('silent',p,str(rng.choice(ns)),q,None,'versioned')
QD=pd.DataFrame(Q); QD['split']=np.where(QD['product'].isin(FAM_DEV),'dev','test')
Z=[]; CS=(tv.transform(QD.q)@CM.T).tocsr()
for i,q in enumerate(QD.q):
    s=bm.score(q); top=np.argpartition(-s,TOPK)[:TOPK]; top=top[np.argsort(-s[top],kind='stable')]; Z.append((top,s[top],int(CS[i].toarray().ravel().argmax())))
OUT={n:run_base(n) for n in BASE}; OUT['MetaFilter']=[metfilt(i) for i in range(len(QD))]
QV=[None if (v is None or v!=v) else v for v in QD.version]; G=list(QD.gold); una=np.array([g is None for g in G]); T=np.array(QD.type)
EO=[ease(i) for i in range(len(QD))]; ANSW=np.array([o[0] is not None for o in EO]); Yc=np.array([okv(o[0],g) for o,g in zip(EO,G)])
X=np.array([o[3] if o[3] is not None else [0]*12 for o in EO],float); dev=(QD.split=='dev').values; test=~dev; tr=dev&ANSW; grp=(QD['product']+'|'+QD.param).values
oof=np.zeros(len(QD))
for a,b in GroupKFold(5).split(X[tr],Yc[tr],grp[tr]):
    ix=np.where(tr)[0]; oof[ix[b]]=clf().fit(X[ix[a]],Yc[ix[a]]).predict_proba(X[ix[b]])[:,1]
model=clf().fit(X[tr],Yc[tr]); conf_s=np.where(dev,oof,model.predict_proba(X)[:,1]); conf_s[~ANSW]=0
best=None
for t in np.unique(np.round(conf_s[tr],4)):
    r,c=risk_at(t,dev)
    if r<=0.02: best=(t,r,c); break
TAU=best[0]; print('tau',best)
OUT['EASA-nt']=[(o[0],o[1]) for o in EO]; OUT['EASA']=[(o[0] if c>=TAU else None,o[1]) for o,c in zip(EO,conf_s)]
NM=['BM25','Rerank','Linked','SecondReader','ValueConflict','MetaFilter','EASA-nt','EASA']
print(pd.crosstab(QD['product'],QD.type,margins=True).to_string(),QD.form.value_counts().to_dict())
RESALL={nm:pd.DataFrame({k:mets(k,m) for k in NM}).T.round(3) for nm,m in(('DEV',dev),('TEST',test))}
for nm in RESALL: print(nm,int((~una&(dev if nm=='DEV' else test)).sum()),int((una&(dev if nm=='DEV' else test)).sum())); print(RESALL[nm].to_string())



o_=str(C.parent)+'/'
NAMES={'A':'agree','C':'contradict','E':'reference_is_example_or_placeholder','S':'condition_dependent','U':'agree_different_notation','R':'agree_reader_misread','T':'agree_reader_missed','F':'manual_states_no_default','M':'mentions_default_without_value'}
P=GN[['product','version','param','conf','raw','pat','attr','qual','alt','sent','cat']].copy(); P['cat']=P.cat.map(NAMES); P.columns='product version setting config_value value_read pattern attribution conditional alternatives manual_sentence reference_label'.split()
P.to_csv(o_+'manual_config_pairs.csv',index=False)
QO=QD.copy(); QO['gold']=[None if g is None else str(g[0][1]) for g in G]; QO['gold_kind']=[None if g is None else g[0][0] for g in G]
for k in ['BM25','Rerank','Linked','SecondReader','ValueConflict','MetaFilter','EASA']:
    QO[k+'_answer']=[None if v[0] is None else str(v[0][1]) for v in OUT[k]]; QO[k+'_good']=good(k)
QO['EASA_reason']=[e[2] for e in EO]; QO.to_csv(o_+'questions_and_outputs.csv',index=False)

RESALL['TEST'].to_csv(o_+'test_results.csv')
RESALL['DEV'].to_csv(o_+'development_results.csv')
PA[['product','version','param','text']].to_csv(o_+'all_manual_entries.csv',index=False)
def loadrows(p):
    with p.open(newline='',encoding='utf8') as f:return list(csv.reader(f))
drift=[]
# Two post hoc controls use exactly the same threshold, reader and versions.
parse_original=parse
def parse_template(q):
    match=re.fullmatch(r'What is the default value of (.+) in (.+)\?',q)
    setting,ref=match.groups()
    latest=ref.startswith('the latest release of ')
    p=ref.removeprefix('the latest release of ')
    v=None
    if p not in PRODS:p,_,v=p.rpartition(' ')
    return p,v,latest,ptok(setting)
parse=parse_template
def judge(o,i):
    x=o[0]
    if x is not None and model.predict_proba([o[3]])[0,1]<TAU:x=None
    return int(x is not None),int(okv(x,G[i]) if x is not None else G[i] is None),repr(x)
records=[]
for i in np.where(test)[0]:
    q=QD.q.iat[i];p,v,l,key=parse(q)
    z=Z[i]
    original=judge(EO[i],i)
    corrected=judge(ease(i),i)
    # Select ALL exact product/name matches (the first match suffices to follow version links).
    full=np.array([j for j in range(len(PP)) if PP[j]==p and PT[j]==key],dtype=int)
    Z[i]=(full,z[1],z[2])
    direct=judge(ease(i),i)
    Z[i]=z
    rank=0
    if len(full):
        scores=bm.score(q)
        rank=int(np.sum(scores>scores[full].max()))+1
    records.append(dict(i=i,question=q,product=p,original_product=parse_original(q)[0],best_rank=rank,top50_hit=bool(set(full)&set(z[0])),original=original[1],reparsed=corrected[1],all_keys=direct[1],original_output=original[2],reparsed_output=corrected[2],all_output=direct[2],reparsed_answers=corrected[0],all_answers=direct[0]))
controls=pd.DataFrame(records)
controls.to_csv(C.parent/'parser_control.csv',index=False)
print('Controls',controls[['original','reparsed','all_keys','reparsed_answers','all_answers']].sum().to_dict())
print(controls[(controls.original!=controls.reparsed)|(controls.reparsed!=controls.all_keys)].to_string(index=False))
if drift:raise SystemExit('Divergence detected. Preserve both versions. Do not replace published results.')
```

## register.py

```python
"""Locate initializers in the version-matched implementation. No execution of upstream code."""
import csv,re,hashlib,collections
from pathlib import Path
from corrections import correct
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
def read(p):
    with open(p) as f:return list(csv.DictReader(f))
manifest={r['file']:r for r in read('trace_manifest.csv')}
def locate(path,pattern,last=False):
    m=manifest[path];p=Path('traces')/path
    assert hashlib.sha256(p.read_bytes()).hexdigest()==m['sha256_or_error'],path
    lines=[i for i,x in enumerate(p.read_text().splitlines(),1) if re.search(pattern,x)]
    if not lines:raise ValueError((path,pattern))
    return 'https://github.com/'+ '/'.join(path.split('/')[:2])+'/blob/'+'/'.join(path.split('/')[2:])+'#L'+str(lines[-1 if last else 0])
def check(r):
    s,v=r['setting'],r['version']
    c='containers/common/v'+v+'/pkg/config/default.go'
    ssh='openssh/openssh-portable/V_'+v.replace('.','_')+'_P1/readconf.c'
    mq='eclipse/mosquitto/v'+v+'/src/conf.c'
    sd='systemd/systemd/v'+v+'/src/'
    tests={
    'Protocol':('manual','2',[(ssh,'protocol = SSH_PROTO_2;')]),
    'CheckHostIP':('manual','no',[(ssh,'check_host_ip = 0;')]),
    'allow_duplicate_messages':('sample','false',[(mq,'allow_duplicate_messages = false')]),
    'bridge_protocol_version':('sample','mqttv311',[(mq,'protocol_version = mosq_p_mqtt311;',True)]),
    'HibernateDelaySec':('manual','2 hours',[(sd+'shared/sleep-config.c','hibernate_delay_sec = 2')]),
    'SuspendEstimationSec':('sample','1 hour',[(sd+'shared/sleep-config.h','define DEFAULT_SUSPEND_ESTIMATION_USEC'),(sd+'shared/sleep-config.c',' = DEFAULT_SUSPEND_ESTIMATION_USEC')]),
    'SleepOperation':('manual','suspend-then-hibernate, suspend, hibernate',[(sd+'login/logind-action.h','define HANDLE_ACTION_SLEEP_MASK_DEFAULT'),(sd+'login/logind-core.c','handle_action_sleep_mask =')]),
    'http_proxy':('manual','false',[(c,'HTTPProxy: +false')]),
    'runtime':('conditional','runc or crun under cgroup v2',[(c,'OCIRuntime = "runc"'),(c,'OCIRuntime = "crun"')]),
    'pids_limit':('sample','2048 at initialization',[(c,'DefaultPidsLimit = 2048'),(c,'PidsLimit: +DefaultPidsLimit')]),
    'runtime_supports_json':('neither','includes ocijail and excludes crun-vm',[(c,'RuntimeSupportsJSON.Set')]),
    'runtime_supports_nocgroups':('sample','crun and krun',[(c,'RuntimeSupportsNoCgroups.Set')]),
    'timeout':('agreement','zero sentinel, 30 second fallback',[(c,'Timeout: uint[(]0'),(c,'PodmanshTimeout = uint[(]30')])}
    for key in ['ExternalSizeMax','ProcessSizeMax']:
        f=sd+'coredump/coredump.c'
        tests[key]=('manual','1 GiB or 32 GiB depending on architecture',[(f,'define PROCESS_SIZE_MAX'),(f,'arg_'+key[:-7].lower()+'_size_max =')])
    verdict,val,tests=tests[s]
    return dict(product=r['product'],setting=s,release=v,alignment=verdict,initializer=val,links=' '.join(locate(*x) for x in tests))
a=read(__import__('sys').argv[1] if len(__import__('sys').argv)>1 else 'reconstruction/manual_config_pairs.csv')
flags=[r for r in a if r['reference_label']=='contradict']
rows=[check(r) for r in flags]
print(collections.Counter(r['alignment'] for r in rows))
with open('source_checks.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
correct(a)
keys=sorted({(r['product'],r['setting']) for r in flags})
versions={p:list(dict.fromkeys(r['version'] for r in a if r['product']==p)) for p,s in keys}
fig,ax=plt.subplots(figsize=(10.2,5.1))
color={'sample':'#056b70','manual':'#24528b','neither':'#974412','conditional':'#684385','agreement':'#684385'}
for i,(p,s) in enumerate(keys):
    z=[r for r in rows if r['setting']==s];k=z[0]['alignment']
    ax.text(0,i,s,va='center',fontsize=10)
    ax.text(4.05,i,k,va='center',color=color[k],weight='bold',fontsize=10)
    ax.text(6.15,i,str(len(z)),ha='center',va='center',fontsize=10)
    ax.text(6.65,i,', '.join(r['release'].removeprefix('0.') if p=='containers.conf' else r['release'] for r in z),va='center',fontsize=9)
    ax.axhline(i+.5,color='#dce5e8',lw=.6)
for x,h in [(0,'Setting'),(4.05,'Code matches'),(6,'N'),(6.65,'Releases (containers.conf omits 0. prefix)')]:ax.text(x,-.85,h,fontsize=9.3,weight='bold',color='#17314a')
ax.set(xlim=(-.1,13.2),ylim=(14.8,-1.4));ax.axis('off');fig.tight_layout(pad=.1);fig.savefig('fig_4.pdf',bbox_inches='tight')
```

## title_test.py

```python
"""Input-format coverage only. Does not assign an answer key."""
import hashlib,csv,html,json,sys,time,urllib.request as u
from pathlib import Path
from lookup import lookup,build_index,read
from collections import defaultdict,Counter
p=read('manual_config_pairs.csv')
ix,latest=build_index((r['product'],r['version'],r['setting'],r['value_read']) for r in p)
groups=defaultdict(list)
for r in csv.DictReader(open('question_sources.csv')):
    site=r['source_url'].split('/')[2].split('.')[0]
    groups[site].append(r['question_id'])
posts={}
if len(sys.argv)>1:
    for path in Path(sys.argv[1]).glob('*.json'):
        if path.stem in ('unbound','podman','mosquitto','postgresql','ssh','systemd','scikit-learn'):
            for d in json.loads(path.read_text()):posts[str(d['question_id'])]=d
else:
    for site,ids in groups.items():
        data=json.load(u.urlopen('https://api.stackexchange.com/2.3/questions/'+';'.join(ids)+'?site='+site,timeout=30))
        for d in data['items']:posts[str(d['question_id'])]=d
        time.sleep(data.get('backoff',1))
out=[]
for site,ids in groups.items():
    for k in ids:
        title=html.unescape(posts[k]['title'])
        result,reason=lookup(title,ix,latest)
        out.append([site,k,hashlib.sha256(title.encode()).hexdigest(),reason])
assert len(out)==20
with open('title_coverage.csv','w') as f:
    w=csv.writer(f);w.writerow(['site','id','title_sha256','lookup_status']);w.writerows(out)
print(Counter(r[-1] for r in out))
```

## values.py

```python
"""Typed comparison rules extracted from the original pilot, excluding notebook state."""
import re
NUMW={w:i for i,w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}; NUMW.update(fifteen=15,twenty=20,thirty=30,sixty=60)
SIZE={'b':1,'byte':1,'bytes':1,'kb':1024,'kilobyte':1024,'kilobytes':1024,'k':1024,'mb':1024**2,'megabyte':1024**2,'megabytes':1024**2,'m_size':1024**2,'gb':1024**3,'gigabyte':1024**3,'gigabytes':1024**3,'tb':1024**4}
TIME={'us':1e-6,'microsecond':1e-6,'microseconds':1e-6,'ms':1e-3,'msec':1e-3,'millisecond':1e-3,'milliseconds':1e-3,'s':1,'sec':1,'second':1,'seconds':1,'min':60,'m':60,'minute':60,'minutes':60,'h':3600,'hour':3600,'hours':3600,'d':86400,'day':86400,'days':86400,'w':604800,'week':604800,'weeks':604800}
MULT={'million':1e6,'billion':1e9,'thousand':1e3}
TRUE={'on','yes','true','enabled'}; FALSE={'off','no','false','disabled'}
EMPTY={'','empty','an empty string','empty string','the empty string',"''",'""','none set'}
def norm(raw):
    """raw string -> (kind, value). kinds: num, size, time, pct, bool, str, empty"""
    s=raw.strip().strip('.,;:').strip()
    s=re.sub(r"^[\"'`](.*)[\"'`]$",r'\1',s) if s.count('"')<=2 and s.count("'")<=2 else s
    l=s.lower().strip()
    if l in EMPTY: return ('empty','')
    if l in TRUE: return ('bool',True)
    if l in FALSE: return ('bool',False)
    m=re.match(r'^([-+]?\d[\d,]*\.?\d*(?:e[-+]?\d+)?|'+'|'.join(NUMW)+r')\s*(million|billion|thousand)?\s*(%|percent|[a-zµ]+)?$',l)
    if m:
        n=NUMW[m[1]] if m[1] in NUMW else float(m[1].replace(',',''))
        if m[2]: n*=MULT[m[2]]
        u=m[3]
        if u is None: return ('num',float(n))
        if u in('%','percent'): return ('pct',float(n))
        if u in TIME: return ('time',round(n*TIME[u],9))
        if u in SIZE: return ('size',float(n*SIZE[u]))
        return ('num',float(n))   # counted noun: transactions, pages, tuples ...
    return ('str',re.sub(r'\s+',' ',l).strip('"\''))
_n=norm
def same(a,b):
    if a[0]==b[0]: return a[1]==b[1] if a[0] in('bool','str','empty') else abs(a[1]-b[1])<=1e-9*max(1,abs(a[1]))
    z={'num','size','time','pct'}
    if a[0] in z and b[0] in z: 
        if a[1]==0==b[1]: return True
        if 'num' in (a[0],b[0]) and a[0]!='pct' and b[0]!='pct': return a[1]==b[1]   # bare number against base unit
    return False
SUF={'k':1024,'m':1024**2,'g':1024**3,'t':1024**4}
EMPTY|={'unset','not set','""',"''",'[]','{}','the empty list','an empty list'}
_months={'month':2629800,'months':2629800}; TIME.update(_months)
SIZE.update({'k':1024,'kib':1024,'mib':1024**2,'gib':1024**3,'g':1024**3,'t':1024**4})
def norm(raw):
    s=raw.strip()
    m=re.match(r'^(-?\d+(?:\.\d+)?)([KMGT])$',s)
    if m: return ('size',float(m[1])*SUF[m[2].lower()])
    s=re.sub(r'^(the |an )(?=empty)','',s,flags=re.I)
    if re.match(r'minus[- ]one$',s,re.I): return ('num',-1.0)
    if s.lower() in ('infinity','unlimited','none'): return ('str',s.lower())
    k=_n(s)
    if k[0]=='str': k=('str',re.sub(r'\s*,\s*',',',k[1]).rstrip('/') or '/')
    return k
def toks(s):   # sub-token list of an identifier
    return [x.lower() for x in re.findall(r'[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+',re.sub(r'[_\-.]',' ',s))]
```

## verify.py

```python
import csv,hashlib
from pathlib import Path
with open('original_manifest.csv') as f: rows=list(csv.DictReader(f))
assert len(rows)==337
for r in rows:
    p=Path('reconstruction')/r['path']
    if hashlib.sha256(p.read_bytes()).hexdigest()!=r['sha256']:raise SystemExit('Snapshot drift in '+str(p))
print('337 source digests matched')
```

## replay_requirements.txt

```text
numpy==2.5.3
scipy==1.18.1
scikit-learn==1.9.1
pandas==3.0.5
narwhals==2.31.0
joblib==1.5.3
threadpoolctl==3.8.0
```

## neural_requirements.txt

```text
onnxruntime==1.23.2
tokenizers==0.22.1
protobuf==6.33.2
flatbuffers==25.9.23
```

## models.txt

```text
SmolLM2-135M-Instruct 12fd25f77366fa6b3b4b768ec3050bf629380bac tokenizer.json 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c
SmolLM2-135M-Instruct 12fd25f77366fa6b3b4b768ec3050bf629380bac onnx/model_q4.onnx 933577110303a2964096d19b6f15d3b4639bef7f99481ac0b61d9f3ad72f392a
SmolLM2-360M-Instruct a10cc1512eabd3dde888204e902eca88bddb4951 tokenizer.json 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c
SmolLM2-360M-Instruct a10cc1512eabd3dde888204e902eca88bddb4951 onnx/model_q4.onnx a4ffda96e65beafc6f6cef0cbcf9fdc1cbdd79c230906bf3897d190547c7a596
```

## trace_manifest.csv

```text
file,url,sha256_or_error
containers/common/v0.14.0/pkg/config/config.go,https://raw.githubusercontent.com/containers/common/v0.14.0/pkg/config/config.go,d96b801ce4a60d00cc846dfde915de250d9e057c514446c59efa6bd22d3073ae
containers/common/v0.14.0/pkg/config/default.go,https://raw.githubusercontent.com/containers/common/v0.14.0/pkg/config/default.go,b40f5b304d684b45507bce899b0c4b5a8591570cff66763a636f2f3bc7556987
containers/common/v0.14.0/pkg/config/default_linux.go,https://raw.githubusercontent.com/containers/common/v0.14.0/pkg/config/default_linux.go,0c9ede16c9bab8fcf0d1eaabb3d112ab2cbf275ead0a2fe275e3a053a286b9e4
containers/common/v0.20.0/pkg/config/config.go,https://raw.githubusercontent.com/containers/common/v0.20.0/pkg/config/config.go,7e3369d20a27a1f4b6212a5874f08e90ef272c63f02c7a973ac599138fcef768
containers/common/v0.20.0/pkg/config/default.go,https://raw.githubusercontent.com/containers/common/v0.20.0/pkg/config/default.go,7af1f533cb9f7a064ae427c41170412929a7caeb924a7e8bc278555d4ef8a3dd
containers/common/v0.20.0/pkg/config/default_linux.go,https://raw.githubusercontent.com/containers/common/v0.20.0/pkg/config/default_linux.go,0c9ede16c9bab8fcf0d1eaabb3d112ab2cbf275ead0a2fe275e3a053a286b9e4
containers/common/v0.26.0/pkg/config/config.go,https://raw.githubusercontent.com/containers/common/v0.26.0/pkg/config/config.go,49d96909cd93b8d9764099aefd78ab49bcbff1733f1f010aa85f5bea11cf3a4b
containers/common/v0.26.0/pkg/config/default.go,https://raw.githubusercontent.com/containers/common/v0.26.0/pkg/config/default.go,f063965b76fcfc7ef60201e5f611482dccce628bf681b0a50a1725157e25b242
containers/common/v0.26.0/pkg/config/default_linux.go,https://raw.githubusercontent.com/containers/common/v0.26.0/pkg/config/default_linux.go,7cb2677f388b68befecbe45bed889cea2636dbbabb336267b1cf6fc9a77d232e
containers/common/v0.33.0/pkg/config/config.go,https://raw.githubusercontent.com/containers/common/v0.33.0/pkg/config/config.go,0e68aa345d8b10e154d7f4f689704db68f060a9172b7d5467943551a4ab5eb20
containers/common/v0.33.0/pkg/config/default.go,https://raw.githubusercontent.com/containers/common/v0.33.0/pkg/config/default.go,419951da1e17115a07db9fd17010b3f8d6451c4fb3d34ffd58e4afe75795d663
containers/common/v0.33.0/pkg/config/default_linux.go,https://raw.githubusercontent.com/containers/common/v0.33.0/pkg/config/default_linux.go,7cb2677f388b68befecbe45bed889cea2636dbbabb336267b1cf6fc9a77d232e
containers/common/v0.38.0/pkg/config/config.go,https://raw.githubusercontent.com/containers/common/v0.38.0/pkg/config/config.go,beca244680b12741863d0c6acd4b9b1e0968fc362df9ff6a9a8dc109840a7abd
containers/common/v0.38.0/pkg/config/default.go,https://raw.githubusercontent.com/containers/common/v0.38.0/pkg/config/default.go,3378eac1c61170d4e3e3c8c5ba2899c9b6a42d65c843065c5009930404a5987b
containers/common/v0.38.0/pkg/config/default_linux.go,https://raw.githubusercontent.com/containers/common/v0.38.0/pkg/config/default_linux.go,7cb2677f388b68befecbe45bed889cea2636dbbabb336267b1cf6fc9a77d232e
containers/common/v0.42.0/pkg/config/config.go,https://raw.githubusercontent.com/containers/common/v0.42.0/pkg/config/config.go,6db0c63d1910e681a85c233afea21ffffa57bb5eb03aa5331e44c51c323a186a
containers/common/v0.42.0/pkg/config/default.go,https://raw.githubusercontent.com/containers/common/v0.42.0/pkg/config/default.go,e4bbf123e4eab3175544ae4938b120ea48b924fec7b33689f8f1ff6fef970c2b
containers/common/v0.42.0/pkg/config/default_linux.go,https://raw.githubusercontent.com/containers/common/v0.42.0/pkg/config/default_linux.go,7cb2677f388b68befecbe45bed889cea2636dbbabb336267b1cf6fc9a77d232e
containers/common/v0.46.0/pkg/config/config.go,https://raw.githubusercontent.com/containers/common/v0.46.0/pkg/config/config.go,62b2f29b0ed37f819ad2b66ded302dcf694eeca78d8a6b2977ace774edbbc60f
containers/common/v0.46.0/pkg/config/default.go,https://raw.githubusercontent.com/containers/common/v0.46.0/pkg/config/default.go,a7a82550a3a5f8db5da43263b1dd06586c44b720267bdcd7b099f43b742747f8
containers/common/v0.46.0/pkg/config/default_linux.go,https://raw.githubusercontent.com/containers/common/v0.46.0/pkg/config/default_linux.go,e316cd1242643899692e1fb0714d6dc4c5733459859342405ec805e377a952e6
containers/common/v0.49.0/pkg/config/config.go,https://raw.githubusercontent.com/containers/common/v0.49.0/pkg/config/config.go,c3a0ef36941f4b8351f267fe7dea73b4e0516db9d0c94a962b4ae621017564fb
containers/common/v0.49.0/pkg/config/default.go,https://raw.githubusercontent.com/containers/common/v0.49.0/pkg/config/default.go,d16e26b6162046bae7d46376119525638dab368210bc7fbaa72769f8d855825c
containers/common/v0.49.0/pkg/config/default_linux.go,https://raw.githubusercontent.com/containers/common/v0.49.0/pkg/config/default_linux.go,b6381a6a4d0ade2bc45275c3ffde0efcb664b7db51f2e60074f48f0653322cf6
containers/common/v0.53.0/pkg/config/config.go,https://raw.githubusercontent.com/containers/common/v0.53.0/pkg/config/config.go,7ed054802d5138b84dfe90b5cf3c716b921983ecf00a0ca1bfc75beb1292b45e
containers/common/v0.53.0/pkg/config/default.go,https://raw.githubusercontent.com/containers/common/v0.53.0/pkg/config/default.go,0a92d09f91397a964a1640a3e7cb38d89a45865f687cbd31904317bc0377d568
containers/common/v0.53.0/pkg/config/default_linux.go,https://raw.githubusercontent.com/containers/common/v0.53.0/pkg/config/default_linux.go,2fe5d0a55ebd2ead2125cb7cd2897f9678df654d2dab8095bb0a25679fe26c7a
containers/common/v0.57.0/pkg/config/config.go,https://raw.githubusercontent.com/containers/common/v0.57.0/pkg/config/config.go,055232d34ee24862e531eca0af26e83020365d2cee3c262b4561e8b810545c8f
containers/common/v0.57.0/pkg/config/default.go,https://raw.githubusercontent.com/containers/common/v0.57.0/pkg/config/default.go,0d8aa66e625e4680c93d303f88a897b940a3f07418efc546e89f99755a538feb
containers/common/v0.57.0/pkg/config/default_linux.go,https://raw.githubusercontent.com/containers/common/v0.57.0/pkg/config/default_linux.go,282d970702ced1cf6a4faa2281272a9d81cbe129492cc6a436e09eea2b325ab5
containers/common/v0.60.0/pkg/config/config.go,https://raw.githubusercontent.com/containers/common/v0.60.0/pkg/config/config.go,c056a3351d0fa79ae922e9ad5d8c3a4f4a616347446e5962c905ecbdd6f39931
containers/common/v0.60.0/pkg/config/default.go,https://raw.githubusercontent.com/containers/common/v0.60.0/pkg/config/default.go,b880f8877b8fc850a0cc6dcc7ea5c78351141068c33bb09821efd7d6d3baa075
containers/common/v0.60.0/pkg/config/default_linux.go,https://raw.githubusercontent.com/containers/common/v0.60.0/pkg/config/default_linux.go,282d970702ced1cf6a4faa2281272a9d81cbe129492cc6a436e09eea2b325ab5
eclipse/mosquitto/v1.4.15/lib/mosquitto.h,https://raw.githubusercontent.com/eclipse/mosquitto/v1.4.15/lib/mosquitto.h,6589e064e592b6a55aff754103394266644cba4423e15e1cb8a928b8402595fc
eclipse/mosquitto/v1.4.15/src/conf.c,https://raw.githubusercontent.com/eclipse/mosquitto/v1.4.15/src/conf.c,68d46de1fbb1cce61c48689f2d63de6b413a8847ee68faa4228dba94f7a2a372
eclipse/mosquitto/v1.4.9/lib/mosquitto.h,https://raw.githubusercontent.com/eclipse/mosquitto/v1.4.9/lib/mosquitto.h,167b3d936d45a384b285846642936ee80aeb8b992ac66bc0a662e65ff76be17c
eclipse/mosquitto/v1.4.9/src/conf.c,https://raw.githubusercontent.com/eclipse/mosquitto/v1.4.9/src/conf.c,02290a636d7b604e59d7d5b34dd7a8d82f59b543eaeda471a160807915886ee5
eclipse/mosquitto/v1.5/lib/mosquitto.h,https://raw.githubusercontent.com/eclipse/mosquitto/v1.5/lib/mosquitto.h,750df409153b841a4acc471c4b33fe4b1206fb05b1fe31c1d0f9a4a3a361918f
eclipse/mosquitto/v1.5/src/conf.c,https://raw.githubusercontent.com/eclipse/mosquitto/v1.5/src/conf.c,a511eb36a8620d6d219dd3ab546c2505d3462847eed781017e28214d150b9d77
eclipse/mosquitto/v1.6.10/lib/mosquitto.h,https://raw.githubusercontent.com/eclipse/mosquitto/v1.6.10/lib/mosquitto.h,da9d745d27d23ae0fb27ff2b5e0893d9893a91a2883a2fabb17130d96644cdd8
eclipse/mosquitto/v1.6.10/src/conf.c,https://raw.githubusercontent.com/eclipse/mosquitto/v1.6.10/src/conf.c,d71748391662e99663c3733cca4ad100937a6120d5b45dd6fd19afef52e89c45
eclipse/mosquitto/v1.6/lib/mosquitto.h,https://raw.githubusercontent.com/eclipse/mosquitto/v1.6/lib/mosquitto.h,79335782e00060fe9a90c5e303e6951bacf85f97fdcee1d68649dd8de8fc221f
eclipse/mosquitto/v1.6/src/conf.c,https://raw.githubusercontent.com/eclipse/mosquitto/v1.6/src/conf.c,385d459d0b5304f2bcbf44e92ba09767805b7bdaa8966d8231e3e09b273b0c94
openssh/openssh-portable/V_6_6_P1/readconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_6_6_P1/readconf.c,fbc59cff9f99ae40ccb36237b70e89c0ee134b3cb35e1221865f4f29ff9e4ba8
openssh/openssh-portable/V_7_0_P1/readconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_0_P1/readconf.c,c55c629e4eaccb92ff8e094ce1a7afd9f102434a883dc7d316a91b90dd39087f
openssh/openssh-portable/V_8_5_P1/readconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_8_5_P1/readconf.c,293a9c01b2b2e51a46b08780b418fa6a3813d52022f3b0cc2f13f6c3c948d88b
openssh/openssh-portable/V_8_8_P1/readconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_8_8_P1/readconf.c,158c014ec9f56296ccb435e37dea665218ebe82796904d3ec90e9d1afbc1db39
openssh/openssh-portable/V_9_0_P1/readconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_0_P1/readconf.c,45364d11032aaa7df4a85bdc9fd9674c3d1aa2a114f595b3675200c0000b1de5
openssh/openssh-portable/V_9_3_P1/readconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_3_P1/readconf.c,81a403737eed476ea85be4ecb46f506f3748fbabdacfe38ca6a885d4d810d3da
systemd/systemd/v243/src/shared/sleep-config.c,https://raw.githubusercontent.com/systemd/systemd/v243/src/shared/sleep-config.c,1fcf7a36148afb097b585a35db3e5dfdd5269cd60327b14cdd65834a17fde085
systemd/systemd/v243/src/shared/sleep-config.h,https://raw.githubusercontent.com/systemd/systemd/v243/src/shared/sleep-config.h,023803eb65e553ddcbde2b56b64d539de49d6cbf9b843835ac1eab1625637818
systemd/systemd/v243/src/sleep/sleep.c,https://raw.githubusercontent.com/systemd/systemd/v243/src/sleep/sleep.c,59d05fed9d5e213ddf62d03fbbe20ad98a5ab6087469fbcf469d088f4255dbb0
systemd/systemd/v246/src/shared/sleep-config.c,https://raw.githubusercontent.com/systemd/systemd/v246/src/shared/sleep-config.c,6c6a096e3a8bcca5598dbc0b89e274f0dd2dc7e273259752f02c666b2b24f298
systemd/systemd/v246/src/shared/sleep-config.h,https://raw.githubusercontent.com/systemd/systemd/v246/src/shared/sleep-config.h,bbdc9a7bf491fed644993e3d0650a470eebabb0955f582accda032df1ffa45bb
systemd/systemd/v246/src/sleep/sleep.c,https://raw.githubusercontent.com/systemd/systemd/v246/src/sleep/sleep.c,22b7390ab3479b4f1643c2facffda108b57f2a7052de43064fa627204e423d83
systemd/systemd/v249/src/shared/sleep-config.c,https://raw.githubusercontent.com/systemd/systemd/v249/src/shared/sleep-config.c,33ea1e3567ccd323b36bb208035ff6c608b2f8f565c61a1949a3ff7389aa7a39
systemd/systemd/v249/src/shared/sleep-config.h,https://raw.githubusercontent.com/systemd/systemd/v249/src/shared/sleep-config.h,092add34d6b46f05e21953713cedd443c8bb43b62fc906b3e6d248b496341c2c
systemd/systemd/v249/src/sleep/sleep.c,https://raw.githubusercontent.com/systemd/systemd/v249/src/sleep/sleep.c,f26f004aac5c0fe87f4ee031d99226bc07773718a1c0b7a69289e9adccab57c7
systemd/systemd/v251/src/coredump/coredump.c,https://raw.githubusercontent.com/systemd/systemd/v251/src/coredump/coredump.c,bb58a4fe41a9df33b007755566ecc6641609483a27602845c52d472979d67210
systemd/systemd/v251/src/shared/sleep-config.c,https://raw.githubusercontent.com/systemd/systemd/v251/src/shared/sleep-config.c,ca6cd38d745d7fdd74e2b3f63daa77c2b5e52225bebcac0cdab40bbeccc330f0
systemd/systemd/v251/src/shared/sleep-config.h,https://raw.githubusercontent.com/systemd/systemd/v251/src/shared/sleep-config.h,092add34d6b46f05e21953713cedd443c8bb43b62fc906b3e6d248b496341c2c
systemd/systemd/v251/src/sleep/sleep.c,https://raw.githubusercontent.com/systemd/systemd/v251/src/sleep/sleep.c,dde65d119abd22224f0d2c851b6d4b3087da825f7c1ac5a9107c183a4da023f5
systemd/systemd/v253/src/shared/sleep-config.c,https://raw.githubusercontent.com/systemd/systemd/v253/src/shared/sleep-config.c,cc445d1e6fd91fc4be60ec246ff80d9b5be29bcd5ea51bd0526389f8c4418e76
systemd/systemd/v253/src/shared/sleep-config.h,https://raw.githubusercontent.com/systemd/systemd/v253/src/shared/sleep-config.h,5cf4179a003700bbdb3c1f49156755a60d4ebb2bef68b68f4d02b607bbcac26d
systemd/systemd/v253/src/sleep/sleep.c,https://raw.githubusercontent.com/systemd/systemd/v253/src/sleep/sleep.c,a1e81d81664382950e47c4257d878139cdba24e0b3f9bc1a28d5808031163354
systemd/systemd/v257/src/login/logind-action.c,https://raw.githubusercontent.com/systemd/systemd/v257/src/login/logind-action.c,587d7393e2298fc7a6bf7fb52f49513c671510c386d41bfc8292d394ebf4a66b
systemd/systemd/v257/src/login/logind-action.h,https://raw.githubusercontent.com/systemd/systemd/v257/src/login/logind-action.h,8f238c278ed77bc40e29797dacbdcd10e6b157c53b0ff9a07b0607d5a9197c4c
systemd/systemd/v257/src/login/logind-core.c,https://raw.githubusercontent.com/systemd/systemd/v257/src/login/logind-core.c,bec796c4402e9f3816c6ba18392e50556636cf1df2a99adeb973661ee86967ce
systemd/systemd/v257/src/login/logind.c,https://raw.githubusercontent.com/systemd/systemd/v257/src/login/logind.c,38dd131cbccf2517c3a96a5f79a1bcca6aae76bcc222c5048772472539663a90
```

## original_manifest.csv

```text
path,source_url,reference_type,saved_utc,bytes,sha256
raw/ct/v0.14.0/conf,https://raw.githubusercontent.com/containers/common/v0.14.0/pkg/config/containers.conf,release tag,2026-12-28T18:11:45Z,13020,56f77edf95461c500159a52e70f529e054affe5094863fd6bbd36e7d527fc68d
raw/ct/v0.14.0/man,https://raw.githubusercontent.com/containers/common/v0.14.0/docs/containers.conf.5.md,release tag,2026-12-28T18:11:45Z,14034,a9cd4502a6c0cba987a6ddb750198f4b26976b3969961543303db75da0d4338d
raw/ct/v0.20.0/conf,https://raw.githubusercontent.com/containers/common/v0.20.0/pkg/config/containers.conf,release tag,2026-12-28T18:11:45Z,14518,c5f3e3048810622bf50c08957c26425fe897b0defaf03d9c049ba70dab9e82a3
raw/ct/v0.20.0/man,https://raw.githubusercontent.com/containers/common/v0.20.0/docs/containers.conf.5.md,release tag,2026-12-28T18:11:44Z,15506,61a643d0e252c409106c8f051529842521c454927b9b80ed8800a57911076545
raw/ct/v0.26.0/conf,https://raw.githubusercontent.com/containers/common/v0.26.0/pkg/config/containers.conf,release tag,2026-12-28T18:11:45Z,14638,670206bb0554ab500987c7d0bd9b556fb583e538da4d8e4fd57dcd7b1619677d
raw/ct/v0.26.0/man,https://raw.githubusercontent.com/containers/common/v0.26.0/docs/containers.conf.5.md,release tag,2026-12-28T18:11:45Z,16060,d8d80a4703665473faa5d9e62723259feabf9daf7b36d93122f778b3210086d0
raw/ct/v0.33.0/conf,https://raw.githubusercontent.com/containers/common/v0.33.0/pkg/config/containers.conf,release tag,2026-12-28T18:11:45Z,15230,b4b4e739c85097762243ca47a008c7445b1e7344f18d0cb7d2b7b95413efa157
raw/ct/v0.33.0/man,https://raw.githubusercontent.com/containers/common/v0.33.0/docs/containers.conf.5.md,release tag,2026-12-28T18:11:45Z,16943,c72cb2de13f9ece98114087428a537ccd132ca7d196e583dcfd976fa6b7330f7
raw/ct/v0.38.0/conf,https://raw.githubusercontent.com/containers/common/v0.38.0/pkg/config/containers.conf,release tag,2026-12-28T18:11:44Z,16329,ea98b8c71e75f227e5496662993982f3254e6fbd62cc5845a9437ebc74906119
raw/ct/v0.38.0/man,https://raw.githubusercontent.com/containers/common/v0.38.0/docs/containers.conf.5.md,release tag,2026-12-28T18:11:44Z,18090,c0f95b989fcda68fe975424f4b918b05ccf5495ed3448b11b595a46fe3d71644
raw/ct/v0.42.0/conf,https://raw.githubusercontent.com/containers/common/v0.42.0/pkg/config/containers.conf,release tag,2026-12-28T18:11:45Z,17065,9baad80a5cd8f5bc0e7f7b02aa2d5992df2eef8dcb9d314d41c5c497096b38e9
raw/ct/v0.42.0/man,https://raw.githubusercontent.com/containers/common/v0.42.0/docs/containers.conf.5.md,release tag,2026-12-28T18:11:45Z,19216,c1be25aa7932730decdb01d21892dfcb0642564bb16188461d0e0b6211a3f622
raw/ct/v0.46.0/conf,https://raw.githubusercontent.com/containers/common/v0.46.0/pkg/config/containers.conf,release tag,2026-12-28T18:11:45Z,17738,3fb2240fa0a8596c144059bb34b9622b3a32b9a29c7e680e800f4abea9ec1afc
raw/ct/v0.46.0/man,https://raw.githubusercontent.com/containers/common/v0.46.0/docs/containers.conf.5.md,release tag,2026-12-28T18:11:45Z,22408,473a6b9af6f95cca2561b0cf9f260e00ab248a0cfc93a7ff4ae08b2716423f97
raw/ct/v0.49.0/conf,https://raw.githubusercontent.com/containers/common/v0.49.0/pkg/config/containers.conf,release tag,2026-12-28T18:11:45Z,23450,ba46c277c54d502b5df2a0dfc32960883fdda9363d01b027dc391623294a34c6
raw/ct/v0.49.0/man,https://raw.githubusercontent.com/containers/common/v0.49.0/docs/containers.conf.5.md,release tag,2026-12-28T18:11:45Z,27450,4fff7f51f025edf5a00f6ba104764e3f0c9e2a48d1247cc044825a2ab88adae3
raw/ct/v0.53.0/conf,https://raw.githubusercontent.com/containers/common/v0.53.0/pkg/config/containers.conf,release tag,2026-12-28T18:11:45Z,25615,95b3768f104bc7139ee382c5d049985aabd7e63c1ef435b72446a66541e45c3d
raw/ct/v0.53.0/man,https://raw.githubusercontent.com/containers/common/v0.53.0/docs/containers.conf.5.md,release tag,2026-12-28T18:11:45Z,30373,d7b993bc1ffbff09634a0ccae1a89c8dacb0611dcc7a2e4ba4090a3300c567dc
raw/ct/v0.57.0/conf,https://raw.githubusercontent.com/containers/common/v0.57.0/pkg/config/containers.conf,release tag,2026-12-28T18:11:46Z,28948,65e1592dd7fbb58d3546bf7b850d22b552765e8eada1a0e5f1923ba157f25ac0
raw/ct/v0.57.0/man,https://raw.githubusercontent.com/containers/common/v0.57.0/docs/containers.conf.5.md,release tag,2026-12-28T18:11:45Z,36261,ad138fb9463b4371719b6e3c296cffd8e27430dc7ec5946d8a80b8cf42d02a70
raw/ct/v0.60.0/conf,https://raw.githubusercontent.com/containers/common/v0.60.0/pkg/config/containers.conf,release tag,2026-12-28T18:11:45Z,31300,1f559ca43027d2556b4b3ed05a3007f5cda89f34af2e758fa93c50c689ef59c6
raw/ct/v0.60.0/man,https://raw.githubusercontent.com/containers/common/v0.60.0/docs/containers.conf.5.md,release tag,2026-12-28T18:11:45Z,38683,931e490366aca1cca0fff2c6a2b1655b98f048947311b42e4757ea9fdb6ed786
raw/mq/v1.4.15/conf,https://raw.githubusercontent.com/eclipse/mosquitto/v1.4.15/mosquitto.conf,release tag,2026-12-28T18:11:45Z,37730,99bb193c5cfdc4ebdbd24c768cf73367e0c37dbd4c760f1f384bc578f2c6cf34
raw/mq/v1.4.15/man,https://raw.githubusercontent.com/eclipse/mosquitto/v1.4.15/man/mosquitto.conf.5.xml,release tag,2026-12-28T18:11:45Z,64235,cba8320309b5f10afde35de496a876010aacd1053ab6e6aeef69eca21ad7f78e
raw/mq/v1.4.9/conf,https://raw.githubusercontent.com/eclipse/mosquitto/v1.4.9/mosquitto.conf,release tag,2026-12-28T18:11:45Z,36806,69627c9f703f54df4f3f148a8ced898bb4559928583fc0b80d7c7fc500221532
raw/mq/v1.4.9/man,https://raw.githubusercontent.com/eclipse/mosquitto/v1.4.9/man/mosquitto.conf.5.xml,release tag,2026-12-28T18:11:45Z,63654,d4ea49a5bb887dafcd14dbdbdb0fa267afa3947e4929ab4458df4d95c5a1bbdd
raw/mq/v1.5/conf,https://raw.githubusercontent.com/eclipse/mosquitto/v1.5/mosquitto.conf,release tag,2026-12-28T18:11:45Z,38659,7a0e4be695a6ef7f23156901ed9c7f868b2c17aebfe47c740328f80a9ff17312
raw/mq/v1.5/man,https://raw.githubusercontent.com/eclipse/mosquitto/v1.5/man/mosquitto.conf.5.xml,release tag,2026-12-28T18:11:45Z,68742,6f35e3fb46850ecd3e79a10aa5efafeeaaf07790ae986a4b4ab5ed7838b10b53
raw/mq/v1.6.10/conf,https://raw.githubusercontent.com/eclipse/mosquitto/v1.6.10/mosquitto.conf,release tag,2026-12-28T18:11:45Z,44555,61b902dd34bbf58b2e5290c734d96f1c0e9bdcc20a7639e3184bd05f48f7223e
raw/mq/v1.6.10/man,https://raw.githubusercontent.com/eclipse/mosquitto/v1.6.10/man/mosquitto.conf.5.xml,release tag,2026-12-28T18:11:45Z,89022,1a96febeb16ac734609b3fe08ae4ff74640b75638519f806a40f10fc921ed342
raw/mq/v1.6/conf,https://raw.githubusercontent.com/eclipse/mosquitto/v1.6/mosquitto.conf,release tag,2026-12-28T18:11:45Z,44515,9f811d92bb14d70365fc9eacafaadb6bd034bc9087ab2b300e67e8b347e8d512
raw/mq/v1.6/man,https://raw.githubusercontent.com/eclipse/mosquitto/v1.6/man/mosquitto.conf.5.xml,release tag,2026-12-28T18:11:45Z,83655,1fc580d1ef863a044868d5ffa039e55902c5cb7125050d45aa5215f1be3ed285
raw/mq/v2.0.0/conf,https://raw.githubusercontent.com/eclipse/mosquitto/v2.0.0/mosquitto.conf,release tag,2026-12-28T18:11:45Z,39346,310f86a4b84ef44c926f4de047b222cadd03f0d24d4a83699fde87f786fef884
raw/mq/v2.0.0/man,https://raw.githubusercontent.com/eclipse/mosquitto/v2.0.0/man/mosquitto.conf.5.xml,release tag,2026-12-28T18:11:45Z,93600,d909068295a1b21b2627cf463fd1ba10c84abe181cd1279ef3b5598df2b550ee
raw/mq/v2.0.11/conf,https://raw.githubusercontent.com/eclipse/mosquitto/v2.0.11/mosquitto.conf,release tag,2026-12-28T18:11:45Z,39196,6abd1f5df211791567ecb539bdfe3e3223a92bd10c6b4e9f65ea1bc0108b7c9e
raw/mq/v2.0.11/man,https://raw.githubusercontent.com/eclipse/mosquitto/v2.0.11/man/mosquitto.conf.5.xml,release tag,2026-12-28T18:11:45Z,94496,9aa82cae04832bfc2a53d69ac8fbed0ec5dc61524697edd8a23adce1e9f8ddd1
raw/mq/v2.0.18/conf,https://raw.githubusercontent.com/eclipse/mosquitto/v2.0.18/mosquitto.conf,release tag,2026-12-28T18:11:45Z,40449,f1663a2287e7731e756944500a80560f428876e765ae0b2e10f09782d1a4e841
raw/mq/v2.0.18/man,https://raw.githubusercontent.com/eclipse/mosquitto/v2.0.18/man/mosquitto.conf.5.xml,release tag,2026-12-28T18:11:45Z,96693,f9939e3a12dcba7048c101bd09c92ead967e5336d669066bb8f75666356a5ae6
raw/mq/v2.0.20/conf,https://raw.githubusercontent.com/eclipse/mosquitto/v2.0.20/mosquitto.conf,release tag,2026-12-28T18:11:46Z,40449,f1663a2287e7731e756944500a80560f428876e765ae0b2e10f09782d1a4e841
raw/mq/v2.0.20/man,https://raw.githubusercontent.com/eclipse/mosquitto/v2.0.20/man/mosquitto.conf.5.xml,release tag,2026-12-28T18:11:46Z,96693,f9939e3a12dcba7048c101bd09c92ead967e5336d669066bb8f75666356a5ae6
raw/pg/REL9_4/config.sgml,https://raw.githubusercontent.com/postgres/postgres/REL9_4_STABLE/doc/src/sgml/config.sgml,moving branch,2026-12-28T18:07:47Z,321462,3103ed3a5b8b2316364161b4f18faa60716347fdb11d58272e3bf0c6319e8c62
raw/pg/REL9_4/postgresql.conf.sample,https://raw.githubusercontent.com/postgres/postgres/REL9_4_STABLE/src/backend/utils/misc/postgresql.conf.sample,moving branch,2026-12-28T18:07:47Z,20947,67130c67f215a04ee207a1025b618cf18047660126ce2f2d8db6b53460c379a5
raw/pg/REL9_5/config.sgml,https://raw.githubusercontent.com/postgres/postgres/REL9_5_STABLE/doc/src/sgml/config.sgml,moving branch,2026-12-28T18:07:46Z,331307,c8b8c2f41d9fdaf40e2d4f3454614410137419fcce6942a87be9b4df99072cf4
raw/pg/REL9_5/postgresql.conf.sample,https://raw.githubusercontent.com/postgres/postgres/REL9_5_STABLE/src/backend/utils/misc/postgresql.conf.sample,moving branch,2026-12-28T18:07:46Z,21488,afe4d88a963c2dde0a943ec8782e9a30d146fe9c84bcecfb937645d85280de09
raw/pg/REL9_6/config.sgml,https://raw.githubusercontent.com/postgres/postgres/REL9_6_STABLE/doc/src/sgml/config.sgml,moving branch,2026-12-28T18:07:46Z,360819,591d5fe0660808fe1b902b7486335ccc75e55145dc4869f99a49d8bc00cb1d48
raw/pg/REL9_6/postgresql.conf.sample,https://raw.githubusercontent.com/postgres/postgres/REL9_6_STABLE/src/backend/utils/misc/postgresql.conf.sample,moving branch,2026-12-28T18:07:46Z,22479,464a81b521b32f470a5636b2c3bd2cddac1f15d9f84610d328e639a5d105919c
raw/pg/REL_10/config.sgml,https://raw.githubusercontent.com/postgres/postgres/REL_10_STABLE/doc/src/sgml/config.sgml,moving branch,2026-12-28T18:07:46Z,375951,d71b55308ed438529322cb08380c4d03952cbb874757e95904e63f06fa5de165
raw/pg/REL_10/postgresql.conf.sample,https://raw.githubusercontent.com/postgres/postgres/REL_10_STABLE/src/backend/utils/misc/postgresql.conf.sample,moving branch,2026-12-28T18:07:46Z,22942,637fb576caace9273abf9be9c6f2aad07aa67b45d9542184123bb665c27fe1bf
raw/pg/REL_11/config.sgml,https://raw.githubusercontent.com/postgres/postgres/REL_11_STABLE/doc/src/sgml/config.sgml,moving branch,2026-12-28T18:07:46Z,406028,b3dcb315c0305d4d9e193ac281ac7450d3cdf99235c6f7f2f874d31e57eb6eb1
raw/pg/REL_11/postgresql.conf.sample,https://raw.githubusercontent.com/postgres/postgres/REL_11_STABLE/src/backend/utils/misc/postgresql.conf.sample,moving branch,2026-12-28T18:07:47Z,23965,863d218b3d9fa47f710fb73db7fa591d99ad0bfc5d05497ed5da1ace850db749
raw/pg/REL_12/config.sgml,https://raw.githubusercontent.com/postgres/postgres/REL_12_STABLE/doc/src/sgml/config.sgml,moving branch,2026-12-28T18:07:47Z,450264,259f23de86be7afbebb99f3ccfe953a1bc976c94326601e9a73caf3813cb3b21
raw/pg/REL_12/postgresql.conf.sample,https://raw.githubusercontent.com/postgres/postgres/REL_12_STABLE/src/backend/utils/misc/postgresql.conf.sample,moving branch,2026-12-28T18:07:47Z,26683,ce0cfae58dd8d21a535ff0cad895337ba0ac708837bf4f27688fe1cceb0d86e5
raw/pg/REL_13/config.sgml,https://raw.githubusercontent.com/postgres/postgres/REL_13_STABLE/doc/src/sgml/config.sgml,moving branch,2026-12-28T18:07:47Z,468676,42ed1bbba2cfb47c74a9a8235f1423912bde628f09920fefb4d12d2a89010c26
raw/pg/REL_13/postgresql.conf.sample,https://raw.githubusercontent.com/postgres/postgres/REL_13_STABLE/src/backend/utils/misc/postgresql.conf.sample,moving branch,2026-12-28T18:07:47Z,28029,cf44fe83ce03c718b87b21edd3871f85b0f8192b493569a2aa984a538eeb24a7
raw/pg/REL_14/config.sgml,https://raw.githubusercontent.com/postgres/postgres/REL_14_STABLE/doc/src/sgml/config.sgml,moving branch,2026-12-28T18:07:47Z,500637,7e295a2ae43cd2a249d9598abba764cb7e96a76fe284e5e7dd22294c25b8f2d3
raw/pg/REL_14/postgresql.conf.sample,https://raw.githubusercontent.com/postgres/postgres/REL_14_STABLE/src/backend/utils/misc/postgresql.conf.sample,moving branch,2026-12-28T18:07:47Z,28802,b4f88df472169e1661b40572683d7f816c56a1dc2a560ab48efbb7eade4942ac
raw/pg/REL_15/config.sgml,https://raw.githubusercontent.com/postgres/postgres/REL_15_STABLE/doc/src/sgml/config.sgml,moving branch,2026-12-28T18:07:47Z,520641,d3fd3170a3e28e4841023429b14b11b79253514ce241c39bf6ec4ce1b79d04bb
raw/pg/REL_15/postgresql.conf.sample,https://raw.githubusercontent.com/postgres/postgres/REL_15_STABLE/src/backend/utils/misc/postgresql.conf.sample,moving branch,2026-12-28T18:07:47Z,29499,22c8dcd78348e45ffb0b0f68d5400d3c67058bce085067db29cb28f3a3f3f3a4
raw/pg/REL_16/config.sgml,https://raw.githubusercontent.com/postgres/postgres/REL_16_STABLE/doc/src/sgml/config.sgml,moving branch,2026-12-28T18:07:47Z,538435,d42af7255d1c8cb370c733efef8c9987ef1f83045110ee7b9928d531b20ba63d
raw/pg/REL_16/postgresql.conf.sample,https://raw.githubusercontent.com/postgres/postgres/REL_16_STABLE/src/backend/utils/misc/postgresql.conf.sample,moving branch,2026-12-28T18:07:47Z,29935,8af873507302fd7559de7a9f13e804f4dd2d5c17f261f88cea5a935b33ee18f8
raw/pg/REL_17/config.sgml,https://raw.githubusercontent.com/postgres/postgres/REL_17_STABLE/doc/src/sgml/config.sgml,moving branch,2026-12-28T18:07:47Z,550957,45cfc1b04cb78b08e2968f60470b32ae0ee247cec1b737a78dcf593c7e822566
raw/pg/REL_17/postgresql.conf.sample,https://raw.githubusercontent.com/postgres/postgres/REL_17_STABLE/src/backend/utils/misc/postgresql.conf.sample,moving branch,2026-12-28T18:07:47Z,30950,db8270fcb2b945840a08c96781576ec13b0b0e5976f047aea92128ea8aadb9f7
raw/pg/REL_18/config.sgml,https://raw.githubusercontent.com/postgres/postgres/REL_18_STABLE/doc/src/sgml/config.sgml,moving branch,2026-12-28T18:07:47Z,584023,167ce9773a9163d156ca499a79e42de1ed2b9468a7d5cab2612c20e0e481fe7d
raw/pg/REL_18/postgresql.conf.sample,https://raw.githubusercontent.com/postgres/postgres/REL_18_STABLE/src/backend/utils/misc/postgresql.conf.sample,moving branch,2026-12-28T18:07:47Z,32652,93e3da1fc8d667ba086ee239e5f053581739648a90566f191666cc63de16357f
raw/sd/v219/coredump.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v219/man/coredump.conf.xml,release tag,2026-12-28T18:07:49Z,5913,4de2ae4bbe8a4a114fd8630ce468e511045f3a35dcb933c628e8837383c2cc48
raw/sd/v219/journald.conf,https://raw.githubusercontent.com/systemd/systemd/v219/src/journal/journald.conf,release tag,2026-12-28T18:07:49Z,915,131f73163bd99a9b8990db4d7a7431e407f276adeb9137f2915fbcc3dbb33823
raw/sd/v219/journald.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v219/man/journald.conf.xml,release tag,2026-12-28T18:07:49Z,17310,9e4ff39cb3e81b1a472ff65a1d04b53f4b4042735f73245defc3af3268ad2ecf
raw/sd/v219/logind.conf,https://raw.githubusercontent.com/systemd/systemd/v219/src/login/logind.conf,release tag,2026-12-28T18:07:49Z,887,f3f22225d3a0e24dc03d68764d446219ee57c6bac76a9cb26f5e9cad2abcb07b
raw/sd/v219/logind.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v219/man/logind.conf.xml,release tag,2026-12-28T18:07:49Z,12804,b1b15a5b3470ed087ab89583d9db313b8e89faaa7615bc60246a8be1ec9c6c0d
raw/sd/v219/resolved.conf.in,https://raw.githubusercontent.com/systemd/systemd/v219/src/resolve/resolved.conf.in,release tag,2026-12-28T18:07:49Z,492,2ddf301e4e14399b4ab27fa7bbc504314a08c070f48a7736722113127809e104
raw/sd/v219/resolved.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v219/man/resolved.conf.xml,release tag,2026-12-28T18:07:49Z,5143,6ea5d024f8de24b5e516c2dc4caf1a5fe1e8cd4474bb6ae0961ac7d062361df7
raw/sd/v219/system.conf,https://raw.githubusercontent.com/systemd/systemd/v219/src/core/system.conf,release tag,2026-12-28T18:07:49Z,1415,e89c7af361bef95e553d9a243b323b4558783fec631cb5feb06973ab730d1b18
raw/sd/v219/systemd-sleep.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v219/man/systemd-sleep.conf.xml,release tag,2026-12-28T18:07:49Z,7180,b045ffd4acf68f7d78b5899d5cb8e31c76e567a947fcdd712cffd49a15792fb7
raw/sd/v219/systemd-system.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v219/man/systemd-system.conf.xml,release tag,2026-12-28T18:07:49Z,16909,0d1fd7ddc183388fe3ff94232e35abc6448cf7f971d7152df5f8eaa4088a5677
raw/sd/v219/timesyncd.conf.in,https://raw.githubusercontent.com/systemd/systemd/v219/src/timesync/timesyncd.conf.in,release tag,2026-12-28T18:07:49Z,480,589b5c2a9778699c84eb621a86be639011e0ec604861038cd477ae509edbb77f
raw/sd/v219/timesyncd.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v219/man/timesyncd.conf.xml,release tag,2026-12-28T18:07:49Z,4093,93ec039e463f72bdbfce7d1a6a7cae373aaa179846c13f2e0a8a8ea0a58c4b70
raw/sd/v225/coredump.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v225/man/coredump.conf.xml,release tag,2026-12-28T18:07:49Z,5929,cf886ec0a3bb1843a5704810e50f8e314af01c070b9e4b68e1ff3334ca6ce174
raw/sd/v225/journald.conf,https://raw.githubusercontent.com/systemd/systemd/v225/src/journal/journald.conf,release tag,2026-12-28T18:07:49Z,969,94d38ca5e70fce5d6f2923c93fb6af51f249337b1ee78114c07a199429826099
raw/sd/v225/journald.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v225/man/journald.conf.xml,release tag,2026-12-28T18:07:49Z,18619,f4f5724ec506e4db6c003cafab0afb9f8db996b3837d2f448ed990cf3cba685d
raw/sd/v225/logind.conf,https://raw.githubusercontent.com/systemd/systemd/v225/src/login/logind.conf,release tag,2026-12-28T18:07:49Z,966,98a44f51eca1ebe012f49074c76b7c35fa66981823f02815e1e7c5c24f909d38
raw/sd/v225/logind.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v225/man/logind.conf.xml,release tag,2026-12-28T18:07:49Z,13542,aa5ee1f80b17adc95f70ca61c597873f9505cc56819fd40c798ae875e0b782da
raw/sd/v225/resolved.conf.in,https://raw.githubusercontent.com/systemd/systemd/v225/src/resolve/resolved.conf.in,release tag,2026-12-28T18:07:49Z,545,d920a28bd23f9fb1dff02325681052ba101991f304c9a2982454c2f5a4c98a3f
raw/sd/v225/resolved.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v225/man/resolved.conf.xml,release tag,2026-12-28T18:07:49Z,5089,02643566a68e29e1a11f3f3febb43c0396cb6ce532f396644bc17ad1f6b0e502
raw/sd/v225/system.conf,https://raw.githubusercontent.com/systemd/systemd/v225/src/core/system.conf,release tag,2026-12-28T18:07:49Z,1471,d27f04249f484254a4b255744046b8b49ec864fa2ce2323dd9cee0561e74e2db
raw/sd/v225/systemd-sleep.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v225/man/systemd-sleep.conf.xml,release tag,2026-12-28T18:07:49Z,7150,c6fd5e15b9b0bd2bfe062ff697c789098d30bcff7f54e570f417e28351943724
raw/sd/v225/systemd-system.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v225/man/systemd-system.conf.xml,release tag,2026-12-28T18:07:49Z,17211,b6c851f30d196540f253bae8dde555335467ddefff00c519c08491e5f7b02f0a
raw/sd/v225/timesyncd.conf.in,https://raw.githubusercontent.com/systemd/systemd/v225/src/timesync/timesyncd.conf.in,release tag,2026-12-28T18:07:49Z,533,2303d1bd4ed541d170f5f534cdd3db37e9d49be3daadc04faec441a72a0bea9e
raw/sd/v225/timesyncd.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v225/man/timesyncd.conf.xml,release tag,2026-12-28T18:07:49Z,4037,754132fd4f7daddd2b054acdf9b11bc3c39ed08ec97edf5104d655955bfc9bba
raw/sd/v230/coredump.conf,https://raw.githubusercontent.com/systemd/systemd/v230/src/coredump/coredump.conf,release tag,2026-12-28T18:07:50Z,615,4032348fa013bb5c24316549716d58619360c0bfbf257c233d767734f3bd6306
raw/sd/v230/coredump.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v230/man/coredump.conf.xml,release tag,2026-12-28T18:07:50Z,6455,eb6e31e4f27f25bfbc95393575d5ad0bcd08e0c8bcfe014e052f57b4541bd13e
raw/sd/v230/journald.conf,https://raw.githubusercontent.com/systemd/systemd/v230/src/journal/journald.conf,release tag,2026-12-28T18:07:50Z,1013,ee899c9ea6cfc2f712feea7d40e80dcf892d6a0488d1ef800510d5e98e797027
raw/sd/v230/journald.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v230/man/journald.conf.xml,release tag,2026-12-28T18:07:49Z,19306,7b4c517a8fe9b0a6f70b624737f8fa6b80571e45b44328231056843849fc17c4
raw/sd/v230/logind.conf.in,https://raw.githubusercontent.com/systemd/systemd/v230/src/login/logind.conf.in,release tag,2026-12-28T18:07:50Z,1043,3e8b358cb1409dab2b3d1dda943470a0e777ec3970efc701df82a543e5da287f
raw/sd/v230/logind.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v230/man/logind.conf.xml,release tag,2026-12-28T18:07:49Z,16156,c485e173b5e9bffd25a81d03e2bffa1c39d2a141031c24b86ebddd48d31b011f
raw/sd/v230/resolved.conf.in,https://raw.githubusercontent.com/systemd/systemd/v230/src/resolve/resolved.conf.in,release tag,2026-12-28T18:07:50Z,585,f8aaad0e465654ae7d40490d0229fbf233b0f0f87a44a349e997649a9224831f
raw/sd/v230/resolved.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v230/man/resolved.conf.xml,release tag,2026-12-28T18:07:49Z,11183,e16b2cc1a9c3324e5697eaabf21f5a8ed9568a1a50c6d7c65748d18094c88375
raw/sd/v230/system.conf,https://raw.githubusercontent.com/systemd/systemd/v230/src/core/system.conf,release tag,2026-12-28T18:07:50Z,1568,e4c7af78a918da68453be7ca1cfa614647df0a265f4d1fd01f96453c8156bc7f
raw/sd/v230/systemd-sleep.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v230/man/systemd-sleep.conf.xml,release tag,2026-12-28T18:07:50Z,7150,c6fd5e15b9b0bd2bfe062ff697c789098d30bcff7f54e570f417e28351943724
raw/sd/v230/systemd-system.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v230/man/systemd-system.conf.xml,release tag,2026-12-28T18:07:50Z,19276,42e61e453392c55308ffec187be1da442e4e109871a0dbdd4ff4bd491c17b8b6
raw/sd/v230/timesyncd.conf.in,https://raw.githubusercontent.com/systemd/systemd/v230/src/timesync/timesyncd.conf.in,release tag,2026-12-28T18:07:50Z,533,2303d1bd4ed541d170f5f534cdd3db37e9d49be3daadc04faec441a72a0bea9e
raw/sd/v230/timesyncd.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v230/man/timesyncd.conf.xml,release tag,2026-12-28T18:07:49Z,4135,e4be4368901c3db1c96130e7bffa47fad60eeb99617ade85f5d47dd8105b63f3
raw/sd/v235/coredump.conf,https://raw.githubusercontent.com/systemd/systemd/v235/src/coredump/coredump.conf,release tag,2026-12-28T18:07:50Z,615,4032348fa013bb5c24316549716d58619360c0bfbf257c233d767734f3bd6306
raw/sd/v235/coredump.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v235/man/coredump.conf.xml,release tag,2026-12-28T18:07:50Z,6376,240ce1ae761147cf1d30c9024f59888949843fcd1c96f8acac2f5b41a04f70ba
raw/sd/v235/journald.conf,https://raw.githubusercontent.com/systemd/systemd/v235/src/journal/journald.conf,release tag,2026-12-28T18:07:50Z,1026,16047558094ce6035d28fab8e0b28f54a326198b31c6c2b430f7a02676635864
raw/sd/v235/journald.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v235/man/journald.conf.xml,release tag,2026-12-28T18:07:50Z,21703,5297eed9c0f4333ff22aa710bce1fca0ef71472f07a98b322f68812b311b4dc4
raw/sd/v235/logind.conf.in,https://raw.githubusercontent.com/systemd/systemd/v235/src/login/logind.conf.in,release tag,2026-12-28T18:07:50Z,1041,8df57bd8edb1e477df3fcdb6819c3f09ef9101eb6504a22968af005f75d62a6d
raw/sd/v235/logind.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v235/man/logind.conf.xml,release tag,2026-12-28T18:07:50Z,17495,76bf4a1d21ad4ea002aa6404b2fce2e675dcb12d5919236ef0319f453fefa79a
raw/sd/v235/resolved.conf.in,https://raw.githubusercontent.com/systemd/systemd/v235/src/resolve/resolved.conf.in,release tag,2026-12-28T18:07:50Z,635,3278ca079e7b38a84892d0b52724c0d982cc3d03756cf1ebd7ae34ba3aff111a
raw/sd/v235/resolved.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v235/man/resolved.conf.xml,release tag,2026-12-28T18:07:50Z,13477,ec67624dca2faf4172f52a9d1adcc199a706e555d1e2a49e9b89cbb715efe6f3
raw/sd/v235/system.conf,https://raw.githubusercontent.com/systemd/systemd/v235/src/core/system.conf,release tag,2026-12-28T18:07:50Z,1661,a14bbef0724d6995272c24ab30104fc04e50588fd4c10035b684d58cbb492e80
raw/sd/v235/systemd-sleep.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v235/man/systemd-sleep.conf.xml,release tag,2026-12-28T18:07:50Z,7150,c6fd5e15b9b0bd2bfe062ff697c789098d30bcff7f54e570f417e28351943724
raw/sd/v235/systemd-system.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v235/man/systemd-system.conf.xml,release tag,2026-12-28T18:07:50Z,19934,01ba1087a41151d8d340f199704408adf4679db219ccb9c16474713ca44cb0c9
raw/sd/v235/timesyncd.conf.in,https://raw.githubusercontent.com/systemd/systemd/v235/src/timesync/timesyncd.conf.in,release tag,2026-12-28T18:07:50Z,533,2303d1bd4ed541d170f5f534cdd3db37e9d49be3daadc04faec441a72a0bea9e
raw/sd/v235/timesyncd.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v235/man/timesyncd.conf.xml,release tag,2026-12-28T18:07:50Z,4423,cfeb75a13c8844073994e8a9cda98f71b926dbb2e31b1550486c165347b6c6aa
raw/sd/v240/coredump.conf,https://raw.githubusercontent.com/systemd/systemd/v240/src/coredump/coredump.conf,release tag,2026-12-28T18:07:51Z,615,4032348fa013bb5c24316549716d58619360c0bfbf257c233d767734f3bd6306
raw/sd/v240/coredump.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v240/man/coredump.conf.xml,release tag,2026-12-28T18:07:50Z,5713,048098a0fb3506ae4631b482caabde522736708c21ffc2f362cf457be1427ded
raw/sd/v240/journald.conf,https://raw.githubusercontent.com/systemd/systemd/v240/src/journal/journald.conf,release tag,2026-12-28T18:07:50Z,1041,02f84a8a34d43f4dff44e608c11e6d8e5e5cebd0f15acf0d33dcc9bdc80c9104
raw/sd/v240/journald.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v240/man/journald.conf.xml,release tag,2026-12-28T18:07:50Z,21815,875085f31b4f9e4e351e52cb5acdc5936d6c752ca70c7a5d7100330f3554f7c7
raw/sd/v240/logind.conf.in,https://raw.githubusercontent.com/systemd/systemd/v240/src/login/logind.conf.in,release tag,2026-12-28T18:07:50Z,1061,0b7065d28796e1810e549deffbe357bf3185fd009de663ce56b2c29beb0995b9
raw/sd/v240/logind.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v240/man/logind.conf.xml,release tag,2026-12-28T18:07:50Z,17378,0e818ecb52efa9d9f76484f0bef816d5b4b8538798c46f056f6705ce520c32a0
raw/sd/v240/resolved.conf.in,https://raw.githubusercontent.com/systemd/systemd/v240/src/resolve/resolved.conf.in,release tag,2026-12-28T18:07:51Z,693,d17fd9c23eb4948c46c86055c148024f8f06b75bbf28f5c4c7f87ca8845c5c28
raw/sd/v240/resolved.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v240/man/resolved.conf.xml,release tag,2026-12-28T18:07:50Z,14545,5d1b6185719758075f2f38e99fcbbcbf098db8c562dee705734bac9ac7636b1b
raw/sd/v240/system.conf.in,https://raw.githubusercontent.com/systemd/systemd/v240/src/core/system.conf.in,release tag,2026-12-28T18:07:51Z,1669,e0a174b5db6462c51a1f088b779a9848212aca2e4be4096836d0775b5c6736ac
raw/sd/v240/systemd-sleep.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v240/man/systemd-sleep.conf.xml,release tag,2026-12-28T18:07:50Z,8564,e898c1487ddd69627abaaf671627c77aba304992d45ca0e673c9ffde82b1b8ca
raw/sd/v240/systemd-system.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v240/man/systemd-system.conf.xml,release tag,2026-12-28T18:07:50Z,20883,e414bea9b53a4d45a447a2f989ee6d87d05ed4e3129327e1871fc1119fff694a
raw/sd/v240/timesyncd.conf.in,https://raw.githubusercontent.com/systemd/systemd/v240/src/timesync/timesyncd.conf.in,release tag,2026-12-28T18:07:51Z,603,a3ae3bc595ec061b19923e648b8b5580bf4194c694af80cd12660c3dd775cf1a
raw/sd/v240/timesyncd.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v240/man/timesyncd.conf.xml,release tag,2026-12-28T18:07:50Z,4570,124f4b7a7a604b0384b6151626bbf58b70ffa1524a11fb3efff72ff8a967bd6e
raw/sd/v243/coredump.conf,https://raw.githubusercontent.com/systemd/systemd/v243/src/coredump/coredump.conf,release tag,2026-12-28T18:07:51Z,615,4032348fa013bb5c24316549716d58619360c0bfbf257c233d767734f3bd6306
raw/sd/v243/coredump.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v243/man/coredump.conf.xml,release tag,2026-12-28T18:07:51Z,5730,bdbd0ba348236bf11bc07320e4f0130f3e78e7323f8a5690577baf68adb9a3b6
raw/sd/v243/journald.conf,https://raw.githubusercontent.com/systemd/systemd/v243/src/journal/journald.conf,release tag,2026-12-28T18:07:51Z,1041,02f84a8a34d43f4dff44e608c11e6d8e5e5cebd0f15acf0d33dcc9bdc80c9104
raw/sd/v243/journald.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v243/man/journald.conf.xml,release tag,2026-12-28T18:07:51Z,22211,0549395906ac6f214374b1e2047fa7b216e33d47debbf5aed599b569f2c89975
raw/sd/v243/logind.conf.in,https://raw.githubusercontent.com/systemd/systemd/v243/src/login/logind.conf.in,release tag,2026-12-28T18:07:51Z,1061,0b7065d28796e1810e549deffbe357bf3185fd009de663ce56b2c29beb0995b9
raw/sd/v243/logind.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v243/man/logind.conf.xml,release tag,2026-12-28T18:07:51Z,17401,09201af575e916bac03bca041a25c68b00fa9f90d45af78c277b97bc80312b12
raw/sd/v243/resolved.conf.in,https://raw.githubusercontent.com/systemd/systemd/v243/src/resolve/resolved.conf.in,release tag,2026-12-28T18:07:51Z,693,d17fd9c23eb4948c46c86055c148024f8f06b75bbf28f5c4c7f87ca8845c5c28
raw/sd/v243/resolved.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v243/man/resolved.conf.xml,release tag,2026-12-28T18:07:51Z,14936,52f5aea5fa6bcc4de2bf177a674834dfa98c51ac5801ca05126c3ef55ca0aeac
raw/sd/v243/sleep.conf,https://raw.githubusercontent.com/systemd/systemd/v243/src/sleep/sleep.conf,release tag,2026-12-28T18:07:51Z,790,7e31316213bfdfa28038188507a53a94696da7699828e85369ec343f9fad17e9
raw/sd/v243/system.conf.in,https://raw.githubusercontent.com/systemd/systemd/v243/src/core/system.conf.in,release tag,2026-12-28T18:07:51Z,1817,6ae3b8b3d7a39c8c8c27993fc720b04c3b67f0033058f6b1908af1ce3f56104a
raw/sd/v243/systemd-sleep.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v243/man/systemd-sleep.conf.xml,release tag,2026-12-28T18:07:51Z,8583,6a2efed33db44308ec7027b47b4fa707d4c8fa02e024cf0fbe48822f8e8cda65
raw/sd/v243/systemd-system.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v243/man/systemd-system.conf.xml,release tag,2026-12-28T18:07:51Z,24430,355d0c459a5eb358fbbd0bd8f06fb6f52a30ce32611d8065d057ac9a23beb210
raw/sd/v243/timesyncd.conf.in,https://raw.githubusercontent.com/systemd/systemd/v243/src/timesync/timesyncd.conf.in,release tag,2026-12-28T18:07:51Z,603,a3ae3bc595ec061b19923e648b8b5580bf4194c694af80cd12660c3dd775cf1a
raw/sd/v243/timesyncd.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v243/man/timesyncd.conf.xml,release tag,2026-12-28T18:07:51Z,4567,33596b686cf456461f043193757d6033c0874e22215ad759bdcb259dea042d60
raw/sd/v246/coredump.conf,https://raw.githubusercontent.com/systemd/systemd/v246/src/coredump/coredump.conf,release tag,2026-12-28T18:07:51Z,615,4032348fa013bb5c24316549716d58619360c0bfbf257c233d767734f3bd6306
raw/sd/v246/coredump.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v246/man/coredump.conf.xml,release tag,2026-12-28T18:07:51Z,5711,f698a1578d6beef28af3dd42ed1a164342cab7eabf97f4a470313c8bc24ff6a4
raw/sd/v246/journald.conf,https://raw.githubusercontent.com/systemd/systemd/v246/src/journal/journald.conf,release tag,2026-12-28T18:07:51Z,1052,b4fa1b54aa769c419a70d94340750f94d0a6918f29985fb2b38d04e056602a80
raw/sd/v246/journald.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v246/man/journald.conf.xml,release tag,2026-12-28T18:07:51Z,25531,f369c4318e0aa9ff42f047f30f478231d866acdf60414df68348483fa53b4b19
raw/sd/v246/logind.conf.in,https://raw.githubusercontent.com/systemd/systemd/v246/src/login/logind.conf.in,release tag,2026-12-28T18:07:51Z,1090,c141812c466eb15be4007085aee4291eb8220b43995e2992163b6b46bd743191
raw/sd/v246/logind.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v246/man/logind.conf.xml,release tag,2026-12-28T18:07:51Z,18035,e4fc5e20383957c737cb92eb5497fda81186c4c02b4e0924be668ae414091e4d
raw/sd/v246/resolved.conf.in,https://raw.githubusercontent.com/systemd/systemd/v246/src/resolve/resolved.conf.in,release tag,2026-12-28T18:07:51Z,756,93004a3c4b799900582a9b047a12e2a5d087d86bc54e1b27d3b1717cb1301d20
raw/sd/v246/resolved.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v246/man/resolved.conf.xml,release tag,2026-12-28T18:07:51Z,17512,bcb3a3b3d0dffad2c2c117fb4f60f54583fe9369c9ad061be4d6ebcf672ed565
raw/sd/v246/sleep.conf,https://raw.githubusercontent.com/systemd/systemd/v246/src/sleep/sleep.conf,release tag,2026-12-28T18:07:52Z,790,7e31316213bfdfa28038188507a53a94696da7699828e85369ec343f9fad17e9
raw/sd/v246/system.conf.in,https://raw.githubusercontent.com/systemd/systemd/v246/src/core/system.conf.in,release tag,2026-12-28T18:07:51Z,1829,c62d01bac5ba876b783f267380fecc379d993ab4d0d198f2c81b2f29b83d276b
raw/sd/v246/systemd-sleep.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v246/man/systemd-sleep.conf.xml,release tag,2026-12-28T18:07:51Z,8564,49df9f0cae37b265c51dcae61ed0edb07fc7a17983965deeca26a339031acb4d
raw/sd/v246/systemd-system.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v246/man/systemd-system.conf.xml,release tag,2026-12-28T18:07:51Z,23433,8dd6e9ae1a518efe8b285e80eddb2e49fbc191b033aff40519ada45b50968f41
raw/sd/v246/timesyncd.conf.in,https://raw.githubusercontent.com/systemd/systemd/v246/src/timesync/timesyncd.conf.in,release tag,2026-12-28T18:07:51Z,603,a3ae3bc595ec061b19923e648b8b5580bf4194c694af80cd12660c3dd775cf1a
raw/sd/v246/timesyncd.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v246/man/timesyncd.conf.xml,release tag,2026-12-28T18:07:51Z,4548,dc4b0c5aead998aaac9d3a7127d44960b580ee0d62e88a466a0298c4e3ba415a
raw/sd/v249/coredump.conf,https://raw.githubusercontent.com/systemd/systemd/v249/src/coredump/coredump.conf,release tag,2026-12-28T18:07:52Z,845,25dd5db2befb4267f1c61ecefe562f5daa9c1b8d0293fce5d570bf6aec29160f
raw/sd/v249/coredump.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v249/man/coredump.conf.xml,release tag,2026-12-28T18:07:52Z,6055,b5b09e6b0ea17061b46a088241d6b83230875be9618c9c2900683409b3bfa474
raw/sd/v249/journald.conf,https://raw.githubusercontent.com/systemd/systemd/v249/src/journal/journald.conf,release tag,2026-12-28T18:07:52Z,1282,b474696adf875adc4747d0cdb3eaae7c0e8867b645e4443764f1342ebabf8fab
raw/sd/v249/journald.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v249/man/journald.conf.xml,release tag,2026-12-28T18:07:52Z,26719,dd1ca0436b74f654a9f235ecda81784b40b6a9405712d7537e64c0f3b9ab40b3
raw/sd/v249/logind.conf.in,https://raw.githubusercontent.com/systemd/systemd/v249/src/login/logind.conf.in,release tag,2026-12-28T18:07:52Z,1413,765627f6bed6bd29557447c85d1fad2084d360fd31eadc47a19f3c973752c73a
raw/sd/v249/logind.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v249/man/logind.conf.xml,release tag,2026-12-28T18:07:52Z,18458,0430cf14d09b744a4472e6ff0cea7526fa1d9ca45d68eb917e0f52594a04e7c8
raw/sd/v249/oomd.conf,https://raw.githubusercontent.com/systemd/systemd/v249/src/oom/oomd.conf,release tag,2026-12-28T18:07:52Z,804,923a58ff9130f139196fe432e7e3a176f9e356fd0fe594bda915b529983c9171
raw/sd/v249/oomd.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v249/man/oomd.conf.xml,release tag,2026-12-28T18:07:52Z,4928,17c699ee9f37eeeaebad0701a6110ebc4a1cd0c4954be9b73a327f461ca08857
raw/sd/v249/resolved.conf.in,https://raw.githubusercontent.com/systemd/systemd/v249/src/resolve/resolved.conf.in,release tag,2026-12-28T18:07:52Z,1516,d818a4322522fbca3de8405b913155604404b50416625bf2d71a8b95ffad3439
raw/sd/v249/resolved.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v249/man/resolved.conf.xml,release tag,2026-12-28T18:07:52Z,19417,25246dff7e761b0b7fcb303ebbda3d2ec4e95fc402b68c7e7b37c6be10d97b64
raw/sd/v249/sleep.conf,https://raw.githubusercontent.com/systemd/systemd/v249/src/sleep/sleep.conf,release tag,2026-12-28T18:07:52Z,931,a1c3961fbaf15a833152b9140545f7b7847d7deb84f6d0cb9b5c6d2b9c98cd2d
raw/sd/v249/system.conf.in,https://raw.githubusercontent.com/systemd/systemd/v249/src/core/system.conf.in,release tag,2026-12-28T18:07:52Z,2079,68759294e6e1b296c65b30beb3bda7ca766953a5f6045d28d995f5cc789d9313
raw/sd/v249/systemd-sleep.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v249/man/systemd-sleep.conf.xml,release tag,2026-12-28T18:07:52Z,8904,dd0c9fc40cc54af1c331f257f47acf3dc112d7ac68b7a0b75672f2466a7f3e11
raw/sd/v249/systemd-system.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v249/man/systemd-system.conf.xml,release tag,2026-12-28T18:07:52Z,28404,2fe6692d7af4f536a20a8822bbeb8f4d2503ad9d1b86de7e4a5db228ab0ff976
raw/sd/v249/timesyncd.conf.in,https://raw.githubusercontent.com/systemd/systemd/v249/src/timesync/timesyncd.conf.in,release tag,2026-12-28T18:07:52Z,749,3d55c533d9e4e315738962f44e91984e1897e505005e89c65f07f08dd1c03bfb
raw/sd/v249/timesyncd.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v249/man/timesyncd.conf.xml,release tag,2026-12-28T18:07:52Z,5741,1405e05d89ce724b61d3c88138157e94246938a747d2e2b1827e80c606f2816d
raw/sd/v251/coredump.conf,https://raw.githubusercontent.com/systemd/systemd/v251/src/coredump/coredump.conf,release tag,2026-12-28T18:07:52Z,845,25dd5db2befb4267f1c61ecefe562f5daa9c1b8d0293fce5d570bf6aec29160f
raw/sd/v251/coredump.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v251/man/coredump.conf.xml,release tag,2026-12-28T18:07:52Z,6289,631a567bb1c203149a896eee44a81fc7c2f5e5b893b95dfc70aba490f84446ff
raw/sd/v251/journald.conf,https://raw.githubusercontent.com/systemd/systemd/v251/src/journal/journald.conf,release tag,2026-12-28T18:07:52Z,1282,b474696adf875adc4747d0cdb3eaae7c0e8867b645e4443764f1342ebabf8fab
raw/sd/v251/journald.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v251/man/journald.conf.xml,release tag,2026-12-28T18:07:52Z,26719,dd1ca0436b74f654a9f235ecda81784b40b6a9405712d7537e64c0f3b9ab40b3
raw/sd/v251/logind.conf.in,https://raw.githubusercontent.com/systemd/systemd/v251/src/login/logind.conf.in,release tag,2026-12-28T18:07:52Z,1552,d59b098ab8f832116e2bbb836f9d76a00fd2cbefedbd61e51a49b6f745e810ac
raw/sd/v251/logind.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v251/man/logind.conf.xml,release tag,2026-12-28T18:07:52Z,19099,0d34af440888af221d7a6fb99e46c770d78e109209a9ca2f643b4c8f970a5218
raw/sd/v251/oomd.conf,https://raw.githubusercontent.com/systemd/systemd/v251/src/oom/oomd.conf,release tag,2026-12-28T18:07:52Z,804,923a58ff9130f139196fe432e7e3a176f9e356fd0fe594bda915b529983c9171
raw/sd/v251/oomd.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v251/man/oomd.conf.xml,release tag,2026-12-28T18:07:52Z,4928,17c699ee9f37eeeaebad0701a6110ebc4a1cd0c4954be9b73a327f461ca08857
raw/sd/v251/resolved.conf.in,https://raw.githubusercontent.com/systemd/systemd/v251/src/resolve/resolved.conf.in,release tag,2026-12-28T18:07:52Z,1516,d818a4322522fbca3de8405b913155604404b50416625bf2d71a8b95ffad3439
raw/sd/v251/resolved.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v251/man/resolved.conf.xml,release tag,2026-12-28T18:07:52Z,19626,1572da44806f14d1f42697019fa29978343efb1ecc17a487c06aca87e4a75f1b
raw/sd/v251/sleep.conf,https://raw.githubusercontent.com/systemd/systemd/v251/src/sleep/sleep.conf,release tag,2026-12-28T18:07:52Z,931,a1c3961fbaf15a833152b9140545f7b7847d7deb84f6d0cb9b5c6d2b9c98cd2d
raw/sd/v251/system.conf.in,https://raw.githubusercontent.com/systemd/systemd/v251/src/core/system.conf.in,release tag,2026-12-28T18:07:52Z,2139,48f1353bbe0109360c51c5f60f2f1e482f96c35167366a8107f75112dbeefc74
raw/sd/v251/systemd-sleep.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v251/man/systemd-sleep.conf.xml,release tag,2026-12-28T18:07:52Z,8904,dd0c9fc40cc54af1c331f257f47acf3dc112d7ac68b7a0b75672f2466a7f3e11
raw/sd/v251/systemd-system.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v251/man/systemd-system.conf.xml,release tag,2026-12-28T18:07:52Z,33325,1d88cc48e2aa9993336820d6f4bcf59304f866193dbfe465af281326b42eadfd
raw/sd/v251/timesyncd.conf.in,https://raw.githubusercontent.com/systemd/systemd/v251/src/timesync/timesyncd.conf.in,release tag,2026-12-28T18:07:52Z,792,109568de5359a54886d45027372e5282fc56b6ee6d3951817fdb270c09ee3b59
raw/sd/v251/timesyncd.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v251/man/timesyncd.conf.xml,release tag,2026-12-28T18:07:52Z,6449,30061ff12e67f9892824b691003c5f274c1309e9826d0f65f87a2e309793b68d
raw/sd/v253/coredump.conf,https://raw.githubusercontent.com/systemd/systemd/v253/src/coredump/coredump.conf,release tag,2026-12-28T18:07:53Z,894,72f8630b657da48549b2bd9ba5e855939e4afec3d4ee60574fc5757cfc767bd6
raw/sd/v253/coredump.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v253/man/coredump.conf.xml,release tag,2026-12-28T18:07:53Z,6289,631a567bb1c203149a896eee44a81fc7c2f5e5b893b95dfc70aba490f84446ff
raw/sd/v253/journald.conf,https://raw.githubusercontent.com/systemd/systemd/v253/src/journal/journald.conf,release tag,2026-12-28T18:07:53Z,1282,b474696adf875adc4747d0cdb3eaae7c0e8867b645e4443764f1342ebabf8fab
raw/sd/v253/journald.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v253/man/journald.conf.xml,release tag,2026-12-28T18:07:53Z,27745,08878fd0e698c9f1d44ebd751b1751a7f060bb3fbf7bfa7f0b917a9ba1a4fa36
raw/sd/v253/logind.conf.in,https://raw.githubusercontent.com/systemd/systemd/v253/src/login/logind.conf.in,release tag,2026-12-28T18:07:53Z,1581,539b3b24e4a7578fedd510e742058c75af9274a2fd924c45d32084db4ab6b481
raw/sd/v253/logind.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v253/man/logind.conf.xml,release tag,2026-12-28T18:07:52Z,19774,3f2c54cea56839933f6fc86d3b81265b7453a9e9e14724fd9257891e0f7dfce2
raw/sd/v253/oomd.conf,https://raw.githubusercontent.com/systemd/systemd/v253/src/oom/oomd.conf,release tag,2026-12-28T18:07:53Z,804,923a58ff9130f139196fe432e7e3a176f9e356fd0fe594bda915b529983c9171
raw/sd/v253/oomd.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v253/man/oomd.conf.xml,release tag,2026-12-28T18:07:53Z,4928,17c699ee9f37eeeaebad0701a6110ebc4a1cd0c4954be9b73a327f461ca08857
raw/sd/v253/resolved.conf.in,https://raw.githubusercontent.com/systemd/systemd/v253/src/resolve/resolved.conf.in,release tag,2026-12-28T18:07:53Z,1516,d818a4322522fbca3de8405b913155604404b50416625bf2d71a8b95ffad3439
raw/sd/v253/resolved.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v253/man/resolved.conf.xml,release tag,2026-12-28T18:07:53Z,19626,1572da44806f14d1f42697019fa29978343efb1ecc17a487c06aca87e4a75f1b
raw/sd/v253/sleep.conf,https://raw.githubusercontent.com/systemd/systemd/v253/src/sleep/sleep.conf,release tag,2026-12-28T18:07:53Z,953,6672726d63d935d0b9937bb7b4705ba7d6c602b7e81f7c31b578c81384c37795
raw/sd/v253/system.conf.in,https://raw.githubusercontent.com/systemd/systemd/v253/src/core/system.conf.in,release tag,2026-12-28T18:07:53Z,2275,a9cee927c158f39e3eb5fab8a866bb566cd5a155927764aeb852e4610043230e
raw/sd/v253/systemd-sleep.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v253/man/systemd-sleep.conf.xml,release tag,2026-12-28T18:07:53Z,10184,939ed33bba36c3c53365d5bd4ae4457ec3ab3b6bd0a9d274d73738cc1c92c6c2
raw/sd/v253/systemd-system.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v253/man/systemd-system.conf.xml,release tag,2026-12-28T18:07:53Z,35571,fc9cb23e22e7f3875f68c397eb8944e39d28f04f78af90b8ad1194e40d7bcd76
raw/sd/v253/timesyncd.conf.in,https://raw.githubusercontent.com/systemd/systemd/v253/src/timesync/timesyncd.conf.in,release tag,2026-12-28T18:07:53Z,792,109568de5359a54886d45027372e5282fc56b6ee6d3951817fdb270c09ee3b59
raw/sd/v253/timesyncd.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v253/man/timesyncd.conf.xml,release tag,2026-12-28T18:07:53Z,6449,30061ff12e67f9892824b691003c5f274c1309e9826d0f65f87a2e309793b68d
raw/sd/v255/coredump.conf,https://raw.githubusercontent.com/systemd/systemd/v255/src/coredump/coredump.conf,release tag,2026-12-28T18:07:53Z,1018,b3b37cd0410053d0a3e2c0a2bcc8c9a2586b9094944e395783defda0b5e0dd81
raw/sd/v255/coredump.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v255/man/coredump.conf.xml,release tag,2026-12-28T18:07:53Z,7348,eaa89d37ac796e772d04bd303b8e030de0826892fc60563c078a18fa2f417d36
raw/sd/v255/journald.conf,https://raw.githubusercontent.com/systemd/systemd/v255/src/journal/journald.conf,release tag,2026-12-28T18:07:53Z,1406,6af661145728f9aa26b8f83a2fb21f6e0ccb871f28dc6250eb13b47d97ccf270
raw/sd/v255/journald.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v255/man/journald.conf.xml,release tag,2026-12-28T18:07:53Z,29441,7a6088c94d4537671860bb213679c72e514c88e3afe163bbe88a3a9e1fafce93
raw/sd/v255/logind.conf.in,https://raw.githubusercontent.com/systemd/systemd/v255/src/login/logind.conf.in,release tag,2026-12-28T18:07:53Z,1705,453301e462b62e2ec0bfc5d570b71cd35c99eaab3e447a933f16bd8aeebbe741
raw/sd/v255/logind.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v255/man/logind.conf.xml,release tag,2026-12-28T18:07:53Z,20593,3937d56c4c15a92b30842e445d99490fb8e17a81443d40fc478c10573e9ad0c0
raw/sd/v255/oomd.conf,https://raw.githubusercontent.com/systemd/systemd/v255/src/oom/oomd.conf,release tag,2026-12-28T18:07:53Z,928,c4aafc5d01251d260a578a4a2bbf345a12aff281902bcfe77413f41e93f6a93c
raw/sd/v255/oomd.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v255/man/oomd.conf.xml,release tag,2026-12-28T18:07:53Z,5117,9cbf877fb07971ce71e4a5aa3b4ad92e6c734a9e36acaa2cba87d72258f3ff73
raw/sd/v255/resolved.conf.in,https://raw.githubusercontent.com/systemd/systemd/v255/src/resolve/resolved.conf.in,release tag,2026-12-28T18:07:53Z,1661,646ba026eaad3788e597e143f106ab248f1cc460c035c782034bb7ce82546e27
raw/sd/v255/resolved.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v255/man/resolved.conf.xml,release tag,2026-12-28T18:07:53Z,22941,5cf6fa93876b52bfd31ad8100637c349975c2bff5ece8e8db442348110fd4382
raw/sd/v255/sleep.conf,https://raw.githubusercontent.com/systemd/systemd/v255/src/sleep/sleep.conf,release tag,2026-12-28T18:07:53Z,1060,aee4fbf6f4a005d6e86e17471cb02eaf42a540a64781fc5fab243bb7df59d2f3
raw/sd/v255/system.conf.in,https://raw.githubusercontent.com/systemd/systemd/v255/src/core/system.conf.in,release tag,2026-12-28T18:07:53Z,2470,79d22bf957b9c29606b5dfe957e88419270c36ebccc418bdc159eaa952a6f023
raw/sd/v255/systemd-sleep.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v255/man/systemd-sleep.conf.xml,release tag,2026-12-28T18:07:53Z,10681,453d41a484e035432763c2d120366e72631f443af26675342bbea01a65cf6f91
raw/sd/v255/systemd-system.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v255/man/systemd-system.conf.xml,release tag,2026-12-28T18:07:53Z,39568,98e2ae439b0d9eb5c1a9988067fa71af1e8942f07839f5e9237debe68b6e56ed
raw/sd/v255/timesyncd.conf.in,https://raw.githubusercontent.com/systemd/systemd/v255/src/timesync/timesyncd.conf.in,release tag,2026-12-28T18:07:53Z,1004,3a3695eb6ba666e0b63a54de7be85561b5ce452fe9da02c11b14f0e7f612522c
raw/sd/v255/timesyncd.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v255/man/timesyncd.conf.xml,release tag,2026-12-28T18:07:53Z,6827,d6aa6c7d3b8dd4763280ce482cf84b72a77f1c7a2822c45750efee52e7c7c879
raw/sd/v257/coredump.conf,https://raw.githubusercontent.com/systemd/systemd/v257/src/coredump/coredump.conf,release tag,2026-12-28T18:07:54Z,1037,5312d42f451c244936ca906f391600d28764372c860f9b6f58b56f70e6024a40
raw/sd/v257/coredump.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v257/man/coredump.conf.xml,release tag,2026-12-28T18:07:53Z,8785,e6b7b535cbd061c9c7d8be168caabda4a8cb1b3cc844eedf3e1bcd34bf5f58da
raw/sd/v257/journald.conf,https://raw.githubusercontent.com/systemd/systemd/v257/src/journal/journald.conf,release tag,2026-12-28T18:07:54Z,1429,b7ab521d85bbd289adc37788c469c6ac6a2021dd056a1eada02107bbe891c650
raw/sd/v257/journald.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v257/man/journald.conf.xml,release tag,2026-12-28T18:07:53Z,32285,529ca663e6ea152d64f69b3f2e88e1956ee62cde693bb6419d0360212459a19b
raw/sd/v257/logind.conf.in,https://raw.githubusercontent.com/systemd/systemd/v257/src/login/logind.conf.in,release tag,2026-12-28T18:07:53Z,1827,50aefa0aeb729988a91b247e9af4ac8450d1611adcbac30a4637f50fa248c32a
raw/sd/v257/logind.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v257/man/logind.conf.xml,release tag,2026-12-28T18:07:53Z,23102,0963750dd543c1d6d7ed5e08afed25df8f578cf342f5e236275784161c88c2d5
raw/sd/v257/oomd.conf,https://raw.githubusercontent.com/systemd/systemd/v257/src/oom/oomd.conf,release tag,2026-12-28T18:07:54Z,928,c4aafc5d01251d260a578a4a2bbf345a12aff281902bcfe77413f41e93f6a93c
raw/sd/v257/oomd.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v257/man/oomd.conf.xml,release tag,2026-12-28T18:07:53Z,5765,5e98b807cb86fede771f59bba5623e0725a664114794d4a6cc81c8951b52131d
raw/sd/v257/resolved.conf.in,https://raw.githubusercontent.com/systemd/systemd/v257/src/resolve/resolved.conf.in,release tag,2026-12-28T18:07:54Z,1661,646ba026eaad3788e597e143f106ab248f1cc460c035c782034bb7ce82546e27
raw/sd/v257/resolved.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v257/man/resolved.conf.xml,release tag,2026-12-28T18:07:53Z,23243,95500271a72a4ad7d16d60bcc62c8165bf255cfbe010b9882bdd79701b16ed90
raw/sd/v257/sleep.conf,https://raw.githubusercontent.com/systemd/systemd/v257/src/sleep/sleep.conf,release tag,2026-12-28T18:07:54Z,1102,bc861767b30e8fd9ef3895dfaec8501e0246a23da7ed1ec8c8abde48a0468bb6
raw/sd/v257/system.conf.in,https://raw.githubusercontent.com/systemd/systemd/v257/src/core/system.conf.in,release tag,2026-12-28T18:07:54Z,2494,bdf0005df35ee3d54d41862ae434328dddf27540f533f6339e5295be3660f389
raw/sd/v257/systemd-sleep.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v257/man/systemd-sleep.conf.xml,release tag,2026-12-28T18:07:53Z,13317,b68cf25db06911961a8541724fbb99e66855bee67cb5639d2dee8517a1a35362
raw/sd/v257/systemd-system.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v257/man/systemd-system.conf.xml,release tag,2026-12-28T18:07:53Z,41716,98e7e90852b484d5825281b512d733048529de45cb7da29160c4d5cab9308547
raw/sd/v257/timesyncd.conf.in,https://raw.githubusercontent.com/systemd/systemd/v257/src/timesync/timesyncd.conf.in,release tag,2026-12-28T18:07:54Z,1004,3a3695eb6ba666e0b63a54de7be85561b5ce452fe9da02c11b14f0e7f612522c
raw/sd/v257/timesyncd.conf.xml,https://raw.githubusercontent.com/systemd/systemd/v257/man/timesyncd.conf.xml,release tag,2026-12-28T18:07:53Z,7308,3d3ea9b1c3e994e1af229b10389db8cd0789e590c040b1e4031685dc9f3fde31
raw/ssh/V_6_6_P1/readconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_6_6_P1/readconf.c,release tag,2026-12-28T18:07:47Z,53449,fbc59cff9f99ae40ccb36237b70e89c0ee134b3cb35e1221865f4f29ff9e4ba8
raw/ssh/V_6_6_P1/servconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_6_6_P1/servconf.c,release tag,2026-12-28T18:07:47Z,62311,2dd07747343de727de4505412b0199eb68a9a4fbf87b20adf7a036da85eca377
raw/ssh/V_6_6_P1/ssh_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_6_6_P1/ssh_config,release tag,2026-12-28T18:07:47Z,1574,97839ad4c996db783155c2f0e078383e8bb078446848917d3e0fe2845e68354e
raw/ssh/V_6_6_P1/ssh_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_6_6_P1/ssh_config.5,release tag,2026-12-28T18:07:47Z,42703,b128fee303ddba57ec06f02f5a124b396ba43f0053c04d0d7f8212432a0807b1
raw/ssh/V_6_6_P1/sshd_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_6_6_P1/sshd_config,release tag,2026-12-28T18:07:47Z,3646,f61e95df2b1b322141bb688aa835828a3b6e915c2e08c197fb3683e02c1c0ed4
raw/ssh/V_6_6_P1/sshd_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_6_6_P1/sshd_config.5,release tag,2026-12-28T18:07:48Z,40326,8f0aade46baac6b364512af95dc9084e70e41113102a6f818fd4bbebb02bc639
raw/ssh/V_7_0_P1/readconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_0_P1/readconf.c,release tag,2026-12-28T18:07:47Z,70481,c55c629e4eaccb92ff8e094ce1a7afd9f102434a883dc7d316a91b90dd39087f
raw/ssh/V_7_0_P1/servconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_0_P1/servconf.c,release tag,2026-12-28T18:07:47Z,71632,0c2c2f450717a6be93e1bf569d2c3dd13309c4903813d93ecb57add51af495f1
raw/ssh/V_7_0_P1/ssh_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_0_P1/ssh_config,release tag,2026-12-28T18:07:47Z,1574,97839ad4c996db783155c2f0e078383e8bb078446848917d3e0fe2845e68354e
raw/ssh/V_7_0_P1/ssh_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_0_P1/ssh_config.5,release tag,2026-12-28T18:07:47Z,48660,1c3c2c24334a28e1f9488e297e0b10ff156ca2a1f77a4196a2cdd0d7e777908d
raw/ssh/V_7_0_P1/sshd_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_0_P1/sshd_config,release tag,2026-12-28T18:07:47Z,3663,a92310b4abe46494a77d1f7285b7fef6e7596e4c7d52ee1282b7ef1ddd7eea80
raw/ssh/V_7_0_P1/sshd_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_0_P1/sshd_config.5,release tag,2026-12-28T18:07:47Z,49021,4e5d29bd0b266f2b349588f81da67ab333d7f0025611ce1c37aeba75b397d1e2
raw/ssh/V_7_2_P1/readconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_2_P1/readconf.c,release tag,2026-12-28T18:07:47Z,72046,811fe041087cefe63fff2f4bdf55899ee34c82ea7eae8467c9d7d457331bb6bd
raw/ssh/V_7_2_P1/servconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_2_P1/servconf.c,release tag,2026-12-28T18:07:47Z,72090,c85a7dc8dbbaa683a2d719d5ab3f8a2c3b800521a9360c8c10ebf2f9155583d6
raw/ssh/V_7_2_P1/ssh_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_2_P1/ssh_config,release tag,2026-12-28T18:07:47Z,1642,2668231c8cf2c7c0b5b8fbfdfb2bc30844e84b62e4c9b76e9df19c53615a1d85
raw/ssh/V_7_2_P1/ssh_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_2_P1/ssh_config.5,release tag,2026-12-28T18:07:47Z,50168,02d90aac668d67d0a55a63304d1c4751d4b18556083150d6532b3ad60a865f45
raw/ssh/V_7_2_P1/sshd_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_2_P1/sshd_config,release tag,2026-12-28T18:07:47Z,3626,1de996d829141c60634a4c10de03074f64d5caa85115f1b0ba97db8354633aa3
raw/ssh/V_7_2_P1/sshd_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_2_P1/sshd_config.5,release tag,2026-12-28T18:07:47Z,49057,ad449065fde5da056fb9abca1c063ce3669c9085426b4609da422c26594d0c8c
raw/ssh/V_7_4_P1/readconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_4_P1/readconf.c,release tag,2026-12-28T18:07:47Z,78700,2deeb60d4c52314316ad758fb41d49b1380c532f7328f177b8ec3652470d01db
raw/ssh/V_7_4_P1/servconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_4_P1/servconf.c,release tag,2026-12-28T18:07:48Z,72020,ba34642e9ca61b66031bc5e297078c95807e0bcf7331a586d1c2493a4547b1be
raw/ssh/V_7_4_P1/ssh_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_4_P1/ssh_config,release tag,2026-12-28T18:07:47Z,1642,2668231c8cf2c7c0b5b8fbfdfb2bc30844e84b62e4c9b76e9df19c53615a1d85
raw/ssh/V_7_4_P1/ssh_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_4_P1/ssh_config.5,release tag,2026-12-28T18:07:47Z,50497,80fbe23848eacbb79a2606e2e1a26ba4fdaa80cde45e0df942902c9f71778d1d
raw/ssh/V_7_4_P1/sshd_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_4_P1/sshd_config,release tag,2026-12-28T18:07:47Z,3205,042c172ac1500e30d8c1a37e7e24789b18b7da0b094b0bfbae974b097c36ff96
raw/ssh/V_7_4_P1/sshd_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_4_P1/sshd_config.5,release tag,2026-12-28T18:07:47Z,47016,b6ce474d63b745e5f8d04d4dfdcec2401c8a5bbd2cf6ff31b354cd3a5ae4b181
raw/ssh/V_7_6_P1/readconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_6_P1/readconf.c,release tag,2026-12-28T18:07:48Z,78288,3889f9d565c1cbbd1afde1778b223102f27931c93e40491c2111195f58dd1a84
raw/ssh/V_7_6_P1/servconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_6_P1/servconf.c,release tag,2026-12-28T18:07:48Z,73858,26e6e45b9193ffe07a4aff9e15e866180c0499d5c656b8cbd9beabfe27bb3760
raw/ssh/V_7_6_P1/ssh_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_6_P1/ssh_config,release tag,2026-12-28T18:07:47Z,1495,830be464f12e6ddfc099646d88bd823141b41c9c6384b4d4c00e8af6fcd9394a
raw/ssh/V_7_6_P1/ssh_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_6_P1/ssh_config.5,release tag,2026-12-28T18:07:47Z,50815,042b5685399e0f8da12730faba439b295d5e2c2841be1390528b46710ef673cb
raw/ssh/V_7_6_P1/sshd_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_6_P1/sshd_config,release tag,2026-12-28T18:07:47Z,3171,0777e0c747fab3c4c2eb7df58f284353da80a90e0399a9aaa727d3d29b1dc11c
raw/ssh/V_7_6_P1/sshd_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_6_P1/sshd_config.5,release tag,2026-12-28T18:07:47Z,47649,0eac497d4ecebfe8abe214b6174695ee1342930dbf33984a295738d18fae3124
raw/ssh/V_7_9_P1/readconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_9_P1/readconf.c,release tag,2026-12-28T18:07:48Z,81332,879bab648a9b799e9c3f2a1c15f39c11b9e47a8cd3ec35267c118e7bb9287afa
raw/ssh/V_7_9_P1/servconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_9_P1/servconf.c,release tag,2026-12-28T18:07:48Z,80792,24fd9a30226d4fce04720c48f2d15ee00c386394abb679931bf2a260c2277bb8
raw/ssh/V_7_9_P1/ssh_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_9_P1/ssh_config,release tag,2026-12-28T18:07:48Z,1495,830be464f12e6ddfc099646d88bd823141b41c9c6384b4d4c00e8af6fcd9394a
raw/ssh/V_7_9_P1/ssh_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_9_P1/ssh_config.5,release tag,2026-12-28T18:07:48Z,52360,9c360688bb612d9780704a9dd618560148e598ba5fabfb3e4d96a6b649ddbb9c
raw/ssh/V_7_9_P1/sshd_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_9_P1/sshd_config,release tag,2026-12-28T18:07:48Z,3122,116c73f5154635bb3122b423e3fe9a982b1d181f040f91f8d477c0ca8bd20c68
raw/ssh/V_7_9_P1/sshd_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_7_9_P1/sshd_config.5,release tag,2026-12-28T18:07:48Z,51254,fa617fb7c284f12254e7bd3356ee3f0682fad402f0a2bc6f2286d65bae4403e0
raw/ssh/V_8_2_P1/readconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_8_2_P1/readconf.c,release tag,2026-12-28T18:07:48Z,84335,69f922f95e641eef1c699a558ec3f1191bc4b331a8d4eaaba1957fa80b215054
raw/ssh/V_8_2_P1/servconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_8_2_P1/servconf.c,release tag,2026-12-28T18:07:48Z,87526,365b033897841b3a3edaecd23532e86e1cd63f682b05ebc46d5553d142bdc93e
raw/ssh/V_8_2_P1/ssh_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_8_2_P1/ssh_config,release tag,2026-12-28T18:07:48Z,1484,0df9fb673e053844cd2cbcd39bfe83c4c9aa249d02a51fecc1eb357465d800ef
raw/ssh/V_8_2_P1/ssh_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_8_2_P1/ssh_config.5,release tag,2026-12-28T18:07:48Z,55090,5df15a1f0bd4185b38d9fdad52f17239ac63645d3289fdf7100de41551f2ba21
raw/ssh/V_8_2_P1/sshd_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_8_2_P1/sshd_config,release tag,2026-12-28T18:07:48Z,3122,116c73f5154635bb3122b423e3fe9a982b1d181f040f91f8d477c0ca8bd20c68
raw/ssh/V_8_2_P1/sshd_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_8_2_P1/sshd_config.5,release tag,2026-12-28T18:07:48Z,53645,0bbd6ea830ddcea1240481cb90967ddf5c8fe8def3e3dbc356823d3c7bed4b99
raw/ssh/V_8_5_P1/readconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_8_5_P1/readconf.c,release tag,2026-12-28T18:07:48Z,94170,293a9c01b2b2e51a46b08780b418fa6a3813d52022f3b0cc2f13f6c3c948d88b
raw/ssh/V_8_5_P1/servconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_8_5_P1/servconf.c,release tag,2026-12-28T18:07:48Z,90867,4ab2b491d2c7c187dcbf47ae7423a02b4a3c1c0cd3a55b45da7061a93fe38ce0
raw/ssh/V_8_5_P1/ssh_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_8_5_P1/ssh_config,release tag,2026-12-28T18:07:48Z,1531,3ec85d2829d9fb50db013c691d80f5342063210a639a1082bc31bdacec8f0dca
raw/ssh/V_8_5_P1/ssh_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_8_5_P1/ssh_config.5,release tag,2026-12-28T18:07:48Z,60497,3675d0ba3233c5ca1188b52bb057f7e5c284267ec69c8cc30b78bf275f2c9ba2
raw/ssh/V_8_5_P1/sshd_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_8_5_P1/sshd_config,release tag,2026-12-28T18:07:48Z,3122,116c73f5154635bb3122b423e3fe9a982b1d181f040f91f8d477c0ca8bd20c68
raw/ssh/V_8_5_P1/sshd_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_8_5_P1/sshd_config.5,release tag,2026-12-28T18:07:48Z,55369,3a9cb8313e83d02416e1f5f97902837f0ce488b85e7c9b5ec970a339b2dc4f8f
raw/ssh/V_8_8_P1/readconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_8_8_P1/readconf.c,release tag,2026-12-28T18:07:48Z,99057,158c014ec9f56296ccb435e37dea665218ebe82796904d3ec90e9d1afbc1db39
raw/ssh/V_8_8_P1/servconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_8_8_P1/servconf.c,release tag,2026-12-28T18:07:48Z,92000,c092cfccf55729367bafbdf7137c716978e6a01cf20ceed10ad33f6b5b5d0761
raw/ssh/V_8_8_P1/ssh_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_8_8_P1/ssh_config,release tag,2026-12-28T18:07:48Z,1531,3ec85d2829d9fb50db013c691d80f5342063210a639a1082bc31bdacec8f0dca
raw/ssh/V_8_8_P1/ssh_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_8_8_P1/ssh_config.5,release tag,2026-12-28T18:07:48Z,62441,f4d8b01182a8c30ddf20248e95e881da463e0e53b7c4d6ada8d2fd43dc94e75f
raw/ssh/V_8_8_P1/sshd_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_8_8_P1/sshd_config,release tag,2026-12-28T18:07:48Z,3115,d587509976fcc84bb2abf4fa3f3064942c30df308628776ae19c9a8a0699feb2
raw/ssh/V_8_8_P1/sshd_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_8_8_P1/sshd_config.5,release tag,2026-12-28T18:07:48Z,55839,e3e48e211d415bdda680a1853e149be8c82527942260978363740241bc81112c
raw/ssh/V_9_0_P1/readconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_0_P1/readconf.c,release tag,2026-12-28T18:07:48Z,99484,45364d11032aaa7df4a85bdc9fd9674c3d1aa2a114f595b3675200c0000b1de5
raw/ssh/V_9_0_P1/servconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_0_P1/servconf.c,release tag,2026-12-28T18:07:48Z,91919,72c1c9eb0f38d647b0e0e0f3c07b55e0ee0864ca1f4cd49f0b1ba0744b5b0f7c
raw/ssh/V_9_0_P1/ssh_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_0_P1/ssh_config,release tag,2026-12-28T18:07:48Z,1531,3ec85d2829d9fb50db013c691d80f5342063210a639a1082bc31bdacec8f0dca
raw/ssh/V_9_0_P1/ssh_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_0_P1/ssh_config.5,release tag,2026-12-28T18:07:48Z,62714,a19d59749fba68279208f1b112356d38165ee83744c87576e1c276b7ad046896
raw/ssh/V_9_0_P1/sshd_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_0_P1/sshd_config,release tag,2026-12-28T18:07:48Z,3115,d587509976fcc84bb2abf4fa3f3064942c30df308628776ae19c9a8a0699feb2
raw/ssh/V_9_0_P1/sshd_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_0_P1/sshd_config.5,release tag,2026-12-28T18:07:48Z,55829,ec2eede13d171c3a4c12a22e70bf29ea6ed06f71c14554197fa1d63c62c72cde
raw/ssh/V_9_3_P1/readconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_3_P1/readconf.c,release tag,2026-12-28T18:07:48Z,99965,81a403737eed476ea85be4ecb46f506f3748fbabdacfe38ca6a885d4d810d3da
raw/ssh/V_9_3_P1/servconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_3_P1/servconf.c,release tag,2026-12-28T18:07:48Z,95673,79f2fc97ccaad776fa1813621ce5713be8638d7fc8d20ec90c9dd9e003f6e125
raw/ssh/V_9_3_P1/ssh_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_3_P1/ssh_config,release tag,2026-12-28T18:07:48Z,1531,3ec85d2829d9fb50db013c691d80f5342063210a639a1082bc31bdacec8f0dca
raw/ssh/V_9_3_P1/ssh_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_3_P1/ssh_config.5,release tag,2026-12-28T18:07:48Z,63535,f5f37bc390d1d6a80d77b542a6b5be780b24ce9ef411aa95cea23796786a54e2
raw/ssh/V_9_3_P1/sshd_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_3_P1/sshd_config,release tag,2026-12-28T18:07:48Z,3116,fb8466de9f364cd663efd019be854eb72b2c2c70872455a36de21e0c918b970c
raw/ssh/V_9_3_P1/sshd_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_3_P1/sshd_config.5,release tag,2026-12-28T18:07:48Z,59696,0489ce9db3c4b3393cafd790ce2c8c174da046965473ae2029e7e3bec919d3cf
raw/ssh/V_9_6_P1/readconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_6_P1/readconf.c,release tag,2026-12-28T18:07:48Z,105722,78fba978e13ce5baa0ce12aa137b44bbc6990e7adba09d10b8ff4e4946080f9a
raw/ssh/V_9_6_P1/servconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_6_P1/servconf.c,release tag,2026-12-28T18:07:48Z,97137,4fcd7160ec2e3a68d051e7e1aaa83a8ea6f56b40a0afe5614356214f3d0ebabf
raw/ssh/V_9_6_P1/ssh_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_6_P1/ssh_config,release tag,2026-12-28T18:07:48Z,1526,d12f4f223cd089cc47121cdfcd10463965db41e63c425c68e9a2bbf7b3e26a3f
raw/ssh/V_9_6_P1/ssh_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_6_P1/ssh_config.5,release tag,2026-12-28T18:07:48Z,67796,1ec372ea86d7a727b33d2bdaa361aa22ddec4e1140273e24ad2907045caf6173
raw/ssh/V_9_6_P1/sshd_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_6_P1/sshd_config,release tag,2026-12-28T18:07:48Z,3116,fb8466de9f364cd663efd019be854eb72b2c2c70872455a36de21e0c918b970c
raw/ssh/V_9_6_P1/sshd_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_6_P1/sshd_config.5,release tag,2026-12-28T18:07:48Z,59874,d904fec9e2afc780fd17f78598c6f9381125938f2ff5e7211228600f7f310edb
raw/ssh/V_9_9_P1/readconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_9_P1/readconf.c,release tag,2026-12-28T18:07:48Z,107810,04f8c0650b726e2dc58a73931396c9507692021ac11040f8a3a5c3a0b9fd2ec5
raw/ssh/V_9_9_P1/servconf.c,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_9_P1/servconf.c,release tag,2026-12-28T18:07:48Z,104365,620b0286c41c1a70150d405c3a19139373b3c33b1f01d219480e759a7e65447b
raw/ssh/V_9_9_P1/ssh_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_9_P1/ssh_config,release tag,2026-12-28T18:07:48Z,1526,d12f4f223cd089cc47121cdfcd10463965db41e63c425c68e9a2bbf7b3e26a3f
raw/ssh/V_9_9_P1/ssh_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_9_P1/ssh_config.5,release tag,2026-12-28T18:07:48Z,68452,f67123f0950df8cd305b982d58bc8d6f18102d8fa8ee4c3daa3a633eda691c86
raw/ssh/V_9_9_P1/sshd_config,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_9_P1/sshd_config,release tag,2026-12-28T18:07:48Z,3116,fb8466de9f364cd663efd019be854eb72b2c2c70872455a36de21e0c918b970c
raw/ssh/V_9_9_P1/sshd_config.5,https://raw.githubusercontent.com/openssh/openssh-portable/V_9_9_P1/sshd_config.5,release tag,2026-12-28T18:07:48Z,64738,353f040722c97de308b98aeb4aa2338b0deffe202ebd667c36f96aca4f24debd
raw/ub/release-1.10.0/conf,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.10.0/doc/example.conf.in,release tag,2026-12-28T18:11:46Z,41533,d8584761d64072988f2aaf0a84d33fd2f83dae66931388cd4a834fb32ab07d12
raw/ub/release-1.10.0/man,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.10.0/doc/unbound.conf.5.in,release tag,2026-12-28T18:11:46Z,108129,6ffa31c550e045552e4a8214d0a848c4a5f46b497f4b752feeea1f034fc24cfd
raw/ub/release-1.12.0/conf,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.12.0/doc/example.conf.in,release tag,2026-12-28T18:11:46Z,44341,eb7068b73d863d8f9354a361bde82302fb77febe4294b72777e548bedeee7709
raw/ub/release-1.12.0/man,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.12.0/doc/unbound.conf.5.in,release tag,2026-12-28T18:11:46Z,116142,f2845a43eb16a0f9149c13f1877758b66435fb8e68424fc32f1c28b2a1794cfa
raw/ub/release-1.13.0/conf,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.13.0/doc/example.conf.in,release tag,2026-12-28T18:11:46Z,44597,248733bde453b4eea7d4f3b5677acaa648156e00a912a07a18bb247ae17f4c33
raw/ub/release-1.13.0/man,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.13.0/doc/unbound.conf.5.in,release tag,2026-12-28T18:11:46Z,116861,4e6327adbcfa6db851f125de9e790981dd2cef94c001ddbc5a706a89a34bf515
raw/ub/release-1.15.0/conf,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.15.0/doc/example.conf.in,release tag,2026-12-28T18:11:46Z,47129,f19e554e498189c99c95e554950ab126dbfe1cd9f9970b762ebd980615329e39
raw/ub/release-1.15.0/man,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.15.0/doc/unbound.conf.5.in,release tag,2026-12-28T18:11:46Z,131684,1681355fc6a853c7f97490e22bd88ece3911da087658a452e11f14aa631c5e82
raw/ub/release-1.17.0/conf,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.17.0/doc/example.conf.in,release tag,2026-12-28T18:11:46Z,50496,336133f5358b1ceca1201def3d6ed12fe76554549274707cf5899f120d04c179
raw/ub/release-1.17.0/man,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.17.0/doc/unbound.conf.5.in,release tag,2026-12-28T18:11:46Z,136891,9a76d19b08a352204d1254bf5309ab07b2def780fd71adee60db664d647bc1d1
raw/ub/release-1.19.0/conf,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.19.0/doc/example.conf.in,release tag,2026-12-28T18:11:46Z,52588,c93097211e30f7bfb68872849e3458b69d8af73d8b64839167dfabbcfb1c6f86
raw/ub/release-1.19.0/man,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.19.0/doc/unbound.conf.5.in,release tag,2026-12-28T18:11:46Z,144515,7769bbcb056a812200f9e8eb0a275995b7325b65aab8358b5532403b4c8b566e
raw/ub/release-1.21.0/conf,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.21.0/doc/example.conf.in,release tag,2026-12-28T18:11:46Z,54687,ed3fedb0fa3151034cf06008e630d42d7521c8b4216a836e9481d66b39c624bc
raw/ub/release-1.21.0/man,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.21.0/doc/unbound.conf.5.in,release tag,2026-12-28T18:11:46Z,148530,182b92ea64e9e5c0bb59c7d82ff77269b86108ebb76c8bb30650b26a3350b98e
raw/ub/release-1.22.0/conf,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.22.0/doc/example.conf.in,release tag,2026-12-28T18:11:46Z,55492,d29f7a5bdaa91fc7349a47a6c8e6fbf3e7b8301cea333b4e8c55d4ba0516d44a
raw/ub/release-1.22.0/man,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.22.0/doc/unbound.conf.5.in,release tag,2026-12-28T18:11:46Z,150899,1bd562ba7594a6c2c6f7a197990978805eded6f89f55abe999f631fe21c9370b
raw/ub/release-1.6.0/conf,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.6.0/doc/example.conf.in,release tag,2026-12-28T18:11:46Z,30589,3eb5e33e26316b15d9970c924b736bd39302906ac7a6bde6bd87d2fda6e24b40
raw/ub/release-1.6.0/man,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.6.0/doc/unbound.conf.5.in,release tag,2026-12-28T18:11:46Z,68712,2dafbb9bdc0a21ad26996e01f8a21d035d42d68f26b050d262dfaba876e6caf7
raw/ub/release-1.7.0/conf,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.7.0/doc/example.conf.in,release tag,2026-12-28T18:11:46Z,35435,6ea3154ca843afdff07d13d893eb96ff3b6eb0aed60d0d31ca26fe6015fb240a
raw/ub/release-1.7.0/man,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.7.0/doc/unbound.conf.5.in,release tag,2026-12-28T18:11:46Z,87827,dc27d853439f57f58a3fdcd0b3d5eb80d8a3a39d9ef66cceb7dd977eab2b5353
raw/ub/release-1.8.0/conf,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.8.0/doc/example.conf.in,release tag,2026-12-28T18:11:46Z,37651,c1043349b638fd42a8729a3946ea6684b685984f496de6b84a767ef35ef27306
raw/ub/release-1.8.0/man,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.8.0/doc/unbound.conf.5.in,release tag,2026-12-28T18:11:46Z,97562,c623a50d502c440c27245888cca6ee7737e5ac74ede1fd136ba548cdebaeaeea
raw/ub/release-1.9.0/conf,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.9.0/doc/example.conf.in,release tag,2026-12-28T18:11:46Z,39581,85dc63d2f31fd42024044d05d35bb39e5d6bf50d6b60a167073899d5f66e9c63
raw/ub/release-1.9.0/man,https://raw.githubusercontent.com/NLnetLabs/unbound/release-1.9.0/doc/unbound.conf.5.in,release tag,2026-12-28T18:11:46Z,101488,870822989011935cd632260691c8baf05f667df31e63d5770ca52f6c4f4f30be
```

## question_sources.csv

```text
tag,question_id,original_post_date_utc,source_url,screening_paraphrase,source_license
mosquitto,73859238,2022-09-26,https://stackoverflow.com/questions/73859238/can-i-use-any-other-port-than-the-default-for-mqtt-with-tls-authentication,Can MQTT with TLS authentication use another port?,CC BY-SA 4.0
podman,76979352,2023-08-25,https://stackoverflow.com/questions/76979352/podman-cli-always-defaults-to-local-instead-of-the-default-remote-connection,Why is the Podman CLI choosing a local connection over the configured remote?,CC BY-SA 4.0
podman,77575742,2023-11-30,https://stackoverflow.com/questions/77575742/selecting-a-default-repository-when-pulling-images-from-podman-or-docker,Can I choose which registry is used by default for pulls?,CC BY-SA 4.0
podman,77621429,2023-12-07,https://stackoverflow.com/questions/77621429/how-to-change-the-default-podman-machine-ex-from-podman-machine-default-to,How do I choose a different default Podman machine?,CC BY-SA 4.0
postgresql,151341,2016-10-03,https://dba.stackexchange.com/questions/151341/understanding-max-wal-size-and-min-wal-size-parameters-default-values-from-p,How are the default limits for min_wal_size and max_wal_size determined?,CC BY-SA 4.0
postgresql,171855,2017-04-24,https://dba.stackexchange.com/questions/171855/how-to-set-a-search-path-default-on-a-psql-cmd-execution,Can psql start with a different search_path?,CC BY-SA 3.0
postgresql,71597,2014-07-15,https://dba.stackexchange.com/questions/71597/postgresql-set-default-psql-client-encoding,How can I change the default psql client encoding?,CC BY-SA 3.0
postgresql,200136,2018-03-13,https://dba.stackexchange.com/questions/200136/postgresql-what-the-default-statistics-target-value-really-means,What does default_statistics_target control?,CC BY-SA 4.0
scikit-learn,19984957,2013-11-14,https://stackoverflow.com/questions/19984957/scikit-learn-predict-default-threshold,What decision threshold does predict use by default?,CC BY-SA 4.0
scikit-learn,31417487,2015-07-14,https://stackoverflow.com/questions/31417487/sklearn-logisticregression-and-changing-the-default-threshold-for-classification,How can the classification threshold of LogisticRegression be changed?,CC BY-SA 4.0
scikit-learn,61325314,2020-04-20,https://stackoverflow.com/questions/61325314/how-to-change-plot-confusion-matrix-default-figure-size-in-sklearn-metrics-packa,How can I override the standard confusion matrix figure size?,CC BY-SA 4.0
scikit-learn,18503010,2013-08-29,https://stackoverflow.com/questions/18503010/why-is-the-default-value-for-max-features-in-randomforestclassifier-different-th,Why does RandomForestClassifier use that default for max_features?,CC BY-SA 3.0
scikit-learn,32889929,2015-10-01,https://stackoverflow.com/questions/32889929/gridsearchcv-scoring-parameter-using-scoring-f1-or-scoring-none-by-default-u,How does GridSearchCV score candidates when scoring is None?,CC BY-SA 3.0
scikit-learn,59660939,2020-01-09,https://stackoverflow.com/questions/59660939/default-value-of-gamma-svc-sklearn,What gamma value does SVC select when it is omitted?,CC BY-SA 4.0
ssh,189282,2010-10-09,https://serverfault.com/questions/189282/why-change-default-ssh-port,What is the reason for changing the standard SSH port?,see post
ssh,717129,2015-08-27,https://serverfault.com/questions/717129/how-to-show-the-host-configured-default-ssh-configuration,How can I inspect the effective SSH configuration including defaults?,CC BY-SA 4.0
ssh,126055,2010-03-25,https://serverfault.com/questions/126055/why-would-sshd-allow-root-logins-by-default,Why would a default SSH server configuration permit root login?,CC BY-SA 2.5
ssh,586594,2014-04-04,https://serverfault.com/questions/586594/how-to-programatically-find-default-ssh-key,How can a program identify the SSH key chosen by default?,CC BY-SA 3.0
systemd,927286,2018-08-21,https://serverfault.com/questions/927286/why-is-systemds-default-target-is-graphical-on-aws-stock-image,Why is the graphical target selected by default on this AWS image?,CC BY-SA 4.0
systemd,1044152,2020-11-27,https://serverfault.com/questions/1044152/deactivate-default-ports-of-systemd-socket-activation,How can I disable the ports used by default for socket activation?,CC BY-SA 4.0
```

## title_coverage.csv

```text
site,id,title_sha256,lookup_status
stackoverflow,73859238,ad1a74985b06cd6916fdc68424baebbdc8c7f5a5ce0b792f67d5e55a22542a6d,unparsed
stackoverflow,76979352,900112b0b2b0c4e4ffc9760a87e14ee8707737188177a75421210822eced6ecf,unparsed
stackoverflow,77575742,ddb7e9e65208898ae823e22aad475a2dabae9fd4a536c4af3db940f6a5772968,unparsed
stackoverflow,77621429,45822f41770741e65df5ac80769d3a76bd8ab458bb6f3317a24b392be95ebf3e,unparsed
stackoverflow,19984957,e2a07a7fe43e390a2e878c215547afb438ec29fa26f9af01862d43fc5231aebc,unparsed
stackoverflow,31417487,49e70f256d1db4924fe8d2ce0ece3e16cb58cc78e8ee4e20d34b744095d48705,unparsed
stackoverflow,61325314,cd3c34093f68c4243a9fec5213d54a220285b37cbb0ec9205481ed84df5dd07b,unparsed
stackoverflow,18503010,2d2bd42bae9b79047fa5c86b0bfa59b26da02ce37322e87dcdb10b3f035b1847,unparsed
stackoverflow,32889929,f12e8cef728b7f22056eabfd4d12658d68f21999013b5e12bf71d6b079546adc,unparsed
stackoverflow,59660939,b942cd027f85d93dee785bd3e59dec0ef4f5c7bc37ef35b52b95fedc87fc729c,unparsed
dba,151341,a2981679e82df5465b287de330d0731375dca674e0816b55d31d2820f9eb0ff8,unparsed
dba,171855,87ca0d7eab067ec4146dbf814609bdab3a088de5580338b0fec0eadc38852722,unparsed
dba,71597,14ad3ae519e4e67708d7930f489e82d412b0a9e6c18af1b499c589ac9363aceb,unparsed
dba,200136,fa3a2422a95e9fa63bf9d2af7e8817dd934cd27ac209d50dc69dabd4940038d0,unparsed
serverfault,189282,2bf54e0d053d8f3a067725ab2103bc2f47d70bd30c8594a01561574937a4931b,unparsed
serverfault,717129,ba9d60a470d627382f4e1dde1f893b7d70df85902e68d3020b4110d1fb8b2e27,unparsed
serverfault,126055,0ca936298197b04cfa6daa822f908431d4822ecaf026d1d67855b6ad032bc271,unparsed
serverfault,586594,62a837bf0cdcbf9ef1d7c1a0134563f052acbc6222467d05befb6151e926edf1,unparsed
serverfault,927286,496c6ab9bdc5210dfa54dce7dbb4a9c11a47d047b4ead7137e5e949c931dda8e,unparsed
serverfault,1044152,79e7091e5a514eb52986f3609f1a49eaff7d9161ea713f299583cab96e07b2fb,unparsed
```

## source_checks.csv

```text
product,setting,release,alignment,initializer,links
OpenSSH client,Protocol,6.6,manual,2,https://github.com/openssh/openssh-portable/blob/V_6_6_P1/readconf.c#L1657
OpenSSH client,Protocol,7.0,manual,2,https://github.com/openssh/openssh-portable/blob/V_7_0_P1/readconf.c#L1767
OpenSSH client,CheckHostIP,8.5,manual,no,https://github.com/openssh/openssh-portable/blob/V_8_5_P1/readconf.c#L2352
OpenSSH client,CheckHostIP,8.8,manual,no,https://github.com/openssh/openssh-portable/blob/V_8_8_P1/readconf.c#L2504
OpenSSH client,CheckHostIP,9.0,manual,no,https://github.com/openssh/openssh-portable/blob/V_9_0_P1/readconf.c#L2513
OpenSSH client,CheckHostIP,9.3,manual,no,https://github.com/openssh/openssh-portable/blob/V_9_3_P1/readconf.c#L2513
systemd,HibernateDelaySec,243,manual,2 hours,https://github.com/systemd/systemd/blob/v243/src/shared/sleep-config.c#L85
systemd,HibernateDelaySec,246,manual,2 hours,https://github.com/systemd/systemd/blob/v246/src/shared/sleep-config.c#L90
systemd,HibernateDelaySec,249,manual,2 hours,https://github.com/systemd/systemd/blob/v249/src/shared/sleep-config.c#L93
systemd,ProcessSizeMax,251,manual,1 GiB or 32 GiB depending on architecture,https://github.com/systemd/systemd/blob/v251/src/coredump/coredump.c#L53 https://github.com/systemd/systemd/blob/v251/src/coredump/coredump.c#L150
systemd,ExternalSizeMax,251,manual,1 GiB or 32 GiB depending on architecture,https://github.com/systemd/systemd/blob/v251/src/coredump/coredump.c#L53 https://github.com/systemd/systemd/blob/v251/src/coredump/coredump.c#L151
systemd,HibernateDelaySec,251,manual,2 hours,https://github.com/systemd/systemd/blob/v251/src/shared/sleep-config.c#L93
systemd,SuspendEstimationSec,253,sample,1 hour,https://github.com/systemd/systemd/blob/v253/src/shared/sleep-config.h#L9 https://github.com/systemd/systemd/blob/v253/src/shared/sleep-config.c#L123
systemd,SleepOperation,257,manual,"suspend-then-hibernate, suspend, hibernate",https://github.com/systemd/systemd/blob/v257/src/login/logind-action.h#L42 https://github.com/systemd/systemd/blob/v257/src/login/logind-core.c#L43
containers.conf,http_proxy,0.14.0,manual,false,https://github.com/containers/common/blob/v0.14.0/pkg/config/default.go#L182
containers.conf,pids_limit,0.14.0,sample,2048 at initialization,https://github.com/containers/common/blob/v0.14.0/pkg/config/default.go#L111 https://github.com/containers/common/blob/v0.14.0/pkg/config/default.go#L190
containers.conf,runtime,0.14.0,conditional,runc or crun under cgroup v2,https://github.com/containers/common/blob/v0.14.0/pkg/config/default.go#L234 https://github.com/containers/common/blob/v0.14.0/pkg/config/default.go#L237
containers.conf,http_proxy,0.20.0,manual,false,https://github.com/containers/common/blob/v0.20.0/pkg/config/default.go#L187
containers.conf,pids_limit,0.20.0,sample,2048 at initialization,https://github.com/containers/common/blob/v0.20.0/pkg/config/default.go#L113 https://github.com/containers/common/blob/v0.20.0/pkg/config/default.go#L195
containers.conf,runtime,0.20.0,conditional,runc or crun under cgroup v2,https://github.com/containers/common/blob/v0.20.0/pkg/config/default.go#L241 https://github.com/containers/common/blob/v0.20.0/pkg/config/default.go#L244
containers.conf,http_proxy,0.26.0,manual,false,https://github.com/containers/common/blob/v0.26.0/pkg/config/default.go#L188
containers.conf,pids_limit,0.26.0,sample,2048 at initialization,https://github.com/containers/common/blob/v0.26.0/pkg/config/default.go#L113 https://github.com/containers/common/blob/v0.26.0/pkg/config/default.go#L196
containers.conf,runtime,0.26.0,conditional,runc or crun under cgroup v2,https://github.com/containers/common/blob/v0.26.0/pkg/config/default.go#L248 https://github.com/containers/common/blob/v0.26.0/pkg/config/default.go#L251
containers.conf,pids_limit,0.33.0,sample,2048 at initialization,https://github.com/containers/common/blob/v0.33.0/pkg/config/default.go#L111 https://github.com/containers/common/blob/v0.33.0/pkg/config/default.go#L195
containers.conf,pids_limit,0.38.0,sample,2048 at initialization,https://github.com/containers/common/blob/v0.38.0/pkg/config/default.go#L111 https://github.com/containers/common/blob/v0.38.0/pkg/config/default.go#L198
containers.conf,pids_limit,0.42.0,sample,2048 at initialization,https://github.com/containers/common/blob/v0.42.0/pkg/config/default.go#L115 https://github.com/containers/common/blob/v0.42.0/pkg/config/default.go#L198
containers.conf,pids_limit,0.46.0,sample,2048 at initialization,https://github.com/containers/common/blob/v0.46.0/pkg/config/default.go#L111 https://github.com/containers/common/blob/v0.46.0/pkg/config/default.go#L194
containers.conf,pids_limit,0.49.0,sample,2048 at initialization,https://github.com/containers/common/blob/v0.49.0/pkg/config/default.go#L140 https://github.com/containers/common/blob/v0.49.0/pkg/config/default.go#L221
containers.conf,pids_limit,0.53.0,sample,2048 at initialization,https://github.com/containers/common/blob/v0.53.0/pkg/config/default.go#L128 https://github.com/containers/common/blob/v0.53.0/pkg/config/default.go#L209
containers.conf,pids_limit,0.57.0,sample,2048 at initialization,https://github.com/containers/common/blob/v0.57.0/pkg/config/default.go#L165 https://github.com/containers/common/blob/v0.57.0/pkg/config/default.go#L246
containers.conf,pids_limit,0.60.0,sample,2048 at initialization,https://github.com/containers/common/blob/v0.60.0/pkg/config/default.go#L167 https://github.com/containers/common/blob/v0.60.0/pkg/config/default.go#L250
containers.conf,runtime_supports_json,0.60.0,neither,includes ocijail and excludes crun-vm,https://github.com/containers/common/blob/v0.60.0/pkg/config/default.go#L483
containers.conf,runtime_supports_nocgroups,0.60.0,sample,crun and krun,https://github.com/containers/common/blob/v0.60.0/pkg/config/default.go#L492
containers.conf,timeout,0.60.0,agreement,"zero sentinel, 30 second fallback",https://github.com/containers/common/blob/v0.60.0/pkg/config/default.go#L319 https://github.com/containers/common/blob/v0.60.0/pkg/config/default.go#L376
Mosquitto,allow_duplicate_messages,1.4.9,sample,false,https://github.com/eclipse/mosquitto/blob/v1.4.9/src/conf.c#L110
Mosquitto,allow_duplicate_messages,1.4.15,sample,false,https://github.com/eclipse/mosquitto/blob/v1.4.15/src/conf.c#L139
Mosquitto,allow_duplicate_messages,1.5,sample,false,https://github.com/eclipse/mosquitto/blob/v1.5/src/conf.c#L167
Mosquitto,bridge_protocol_version,1.5,sample,mqttv311,https://github.com/eclipse/mosquitto/blob/v1.5/src/conf.c#L1150
Mosquitto,allow_duplicate_messages,1.6,sample,false,https://github.com/eclipse/mosquitto/blob/v1.6/src/conf.c#L168
Mosquitto,bridge_protocol_version,1.6,sample,mqttv311,https://github.com/eclipse/mosquitto/blob/v1.6/src/conf.c#L1256
Mosquitto,allow_duplicate_messages,1.6.10,sample,false,https://github.com/eclipse/mosquitto/blob/v1.6.10/src/conf.c#L140
Mosquitto,bridge_protocol_version,1.6.10,sample,mqttv311,https://github.com/eclipse/mosquitto/blob/v1.6.10/src/conf.c#L1243
```

## requirements.txt

```text
numpy==2.3.5
matplotlib==3.10.8
scikit-learn==1.8.0
scipy==1.17.0
pandas==2.2.3
```

## modern.py

```python
"""Run from repository root after extension.py --external-only."""
import csv,sys,hashlib,json,collections
from pathlib import Path
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer
def rows(name):
    with open('results/new_'+name+'.csv',encoding='utf8') as f:return list(csv.DictReader(f))
docs=collections.defaultdict(list)
for r in rows('corpus'):docs[r['estimator']].append(r['parameter']+'='+r['reading'])
q=[r for r in rows('predictions') if r['method']=='Exact']
def prompt(r):
    name=r['cluster']
    return 'Software settings in '+name+': '+', '.join(sorted(docs[name]))+'. What is the default value of '+r['query']+'? Allow a spelling mistake. If absent answer unknown. Answer true, false or unknown.'
sample=[i for k in ('clean','swap','absent') for i in sorted([j for j,r in enumerate(q) if r['type']==k],key=lambda j:hashlib.sha256(prompt(q[j]).encode()).digest())[:30]]
assert len(sample)==90
labels=['true','false','unknown']
for folder in sys.argv[1:]:
    d=Path(folder)
    t=Tokenizer.from_file(str(d/'tokenizer.json'))
    ids=[t.encode(w,add_special_tokens=False).ids for w in labels]
    assert all(len(a)==1 for a in ids)
    opt=ort.SessionOptions();opt.intra_op_num_threads=3
    m=ort.InferenceSession(str(d/'model_q4.onnx'),opt,providers=['CPUExecutionProvider'])
    print([(x.name,x.shape,x.type) for x in m.get_inputs()[:4]],flush=True)
    with open('results/'+d.name+'.csv','w') as f:
        w=csv.writer(f);w.writerow(['index','type','decision','true_logit','false_logit','unknown_logit'])
        for i in sample:
            a='<|im_start|>user\n'+prompt(q[i])+'<|im_end|>\n<|im_start|>assistant\n'
            x=np.array([t.encode(a,add_special_tokens=False).ids],dtype=np.int64)
            data=dict(input_ids=x,attention_mask=np.ones_like(x),position_ids=np.arange(x.size,dtype=np.int64)[None,:])
            feed={v.name:data[v.name] if v.name in data else np.zeros((1,v.shape[1],0,v.shape[3]),np.float32) for v in m.get_inputs()}
            logits=m.run(['logits'],feed)[0][0,-1,[j[0] for j in ids]]
            w.writerow([i,q[i]['type'],labels[np.argmax(logits)],*logits]);f.flush()
```

## scikit.py

```python
"""Rebuild the new corpus and evaluate two character language models on both tasks."""
import collections as co, inspect, re, difflib, math, json, hashlib, sys
import numpy as np, sklearn
from sklearn.utils import all_estimators
from lookup import read, save, build_index, lookup, correct, refs, ROOT
from values import toks
def tri(s):
    s='^^'+s+'$$'
    return co.Counter(s[i:i+3] for i in range(len(s)-2))
class Rank:
    def __init__(self,keys):
        self.docs={s:tri(s) for s in sorted(set(keys))}
        self.bg=co.Counter()
        for d in self.docs.values():self.bg.update(d)
        self.n=self.bg.total()
    def top(self,s):
        q=tri(s)
        # Unseen trigrams contribute a common constant and are dropped.
        words=[(t,x,self.bg[t]/self.n) for t,x in q.items() if self.bg[t]]
        best=[(-math.inf,None)]*2
        for name,d in self.docs.items():
            n=d.total()
            ll=[0.,0.]
            for t,x,p in words:
                ll[0]+=x*math.log((d[t]+100*p)/(n+100))
                ll[1]+=x*math.log(.8*d[t]/n+.2*p)
            for j in (0,1):
                if ll[j]>best[j][0]:best[j]=(ll[j],name)
        return [x[1] for x in best]
def summary(rowset,fn):
    out=[]
    for method in dict.fromkeys(r['method'] for r in rowset):
        subset=[r for r in rowset if r['method']==method]
        for k in ['all']+sorted({r['type'] for r in subset}):
            a=[r for r in subset if k=='all' or r['type']==k]
            out.append(dict(method=method,type=k,n=len(a),answers=sum(r['answered'] for r in a),errors=sum(r['answered']*(1-r['right']) for r in a),right=sum(r['right'] for r in a)))
            if k=='all':print(out[-1])
    save(fn,out)
def original(variant=False):
    P=read('manual_config_pairs.csv')
    Q=[q for q in read('questions_and_outputs.csv') if q['split']=='test']
    ix,latest=build_index((r['product'],r['version'],r['setting'],r['value_read']) for r in P)
    variants=[r['q'] for r in read('question_variants.csv') if r['set']=='misspelled']
    assert [r['q'] for r in read('question_variants.csv') if r['set']=='original']==[r['q'] for r in Q]
    by=co.defaultdict(list)
    for r in P:by[r['product'],r['setting']].append(r)
    models={p:Rank(' '.join(key) for product,key in ix if p==product) for p in latest}
    records=[]
    for i,q in enumerate(Q):
        text=variants[i] if variant else q['q']
        s,part=re.fullmatch(r'What is the default value of (.+) in (.+)\?',text).groups()
        p=part.removeprefix('the latest release of ')
        if p not in latest:p=p.rpartition(' ')[0]
        key=' '.join(toks(s))
        keys=models[p].docs if p in models else {}
        near=set(swaps(key))&keys.keys()
        fixed=key if key in keys else (next(iter(near)) if len(near)==1 else key)
        d,j=models[p].top(key) if p in models else (key,key)
        for method,target in [('Exact',s),('One-swap',fixed),('Dirichlet',d),('JM',j)]:
            value,reason=lookup(f'What is the default value of {target} in {part}?',ix,latest)
            records.append(dict(question=text,method=method,selected=target,output=repr(value),reason=reason,answered=int(value is not None),right=int(correct(value,refs(q,by))),type=q['type'],cluster=(q['product'],q['param'])))
    prefix='misspelled' if variant else 'original'
    print(prefix)
    save(prefix+'_lm.csv',records)
    summary(records,prefix+'_lm_summary.csv')
    for method in ['One-swap','Dirichlet','JM']:
        contrast(records,method,'Exact')
def swaps(s):
    return [s[:i]+b+a+s[i+2:] for i,(a,b) in enumerate(zip(s,s[1:])) if a!=b and a.isalpha() and b.isalpha()]
def collect():
    assert sklearn.__version__=='1.8.0'
    items={}; universe=set(); manifest=[]
    for name,c in all_estimators():
        doc=inspect.getdoc(c) or ''
        sig=inspect.signature(c)
        manifest.append(dict(estimator=name,module=c.__module__,sha256=hashlib.sha256(doc.encode()).hexdigest(),signature=re.sub(r' at 0x[0-9a-fA-F]+','',str(sig))))
        a=re.split(r'^Parameters\s*\n-+\n',doc,flags=re.M)
        if len(a)<2:continue
        section=re.split(r'^\S[^\n]*\n-+\n',a[1],flags=re.M)[0]
        headers=dict(re.findall(r'^(\w+)\s*:[ \t]*([^\n]+)',section,re.M))
        readings={k:m[1] for k,h in headers.items() if (m:=re.search(r'\bdefault\s*=\s*(True|False)\s*$',h))}
        eligible={k:str(sig.parameters[k].default) for k in readings if k in sig.parameters and type(sig.parameters[k].default) is bool}
        if not eligible:continue
        items[name]=(readings,eligible,set(headers)|set(sig.parameters))
        universe.update(eligible)
    save('source_manifest.csv',manifest)
    corpus=[];requests=[]
    for name,(readings,gold,blocked) in items.items():
        gaps=set()
        for key,truth in sorted(gold.items()):
            corpus.append(dict(estimator=name,parameter=key,reading=readings[key],signature_default=truth))
            requests.append((name,'clean',key,key,truth))
            alts=swaps(key)
            if alts and alts[0] not in blocked:requests.append((name,'swap',alts[0],key,truth))
            foreign=sorted(universe-blocked)
            if foreign:gaps.add(max(foreign,key=lambda s:difflib.SequenceMatcher(None,key,s).ratio()))
        for s in sorted(gaps):requests.append((name,'absent',s,'',''))
    save('new_corpus.csv',corpus)
    print('classes inspected, retained, readings, discordant',len(manifest),len(items),len(corpus),sum(x['reading']!=x['signature_default'] for x in corpus))
    deletions=[]
    for name,(_,gold,blocked) in items.items():
        for key,truth in sorted(gold.items()):
            noisy=re.sub('[a-zA-Z]','',key,count=1)
            if noisy and noisy not in blocked:deletions.append((name,'deletion',noisy,key,truth))
    return {k:r[0] for k,r in items.items()},requests,deletions
def contrast(records,m1,m2):
    groups=co.defaultdict(lambda:[0,0])
    for r in records:
        if r['method'] in (m1,m2):
            g=groups[r['cluster']]
            g[0]+=r['right']*(1 if r['method']==m1 else -1)
            g[1]+=int(r['method']==m1)
    d,n=np.array(list(groups.values())).T
    b=np.random.default_rng(29).multinomial(len(n),np.full(len(n),1/len(n)),size=5000)
    print(m1,'minus',m2,'points',len(n),100*d.sum()/n.sum(),np.percentile(100*(b@d)/(b@n),[2.5,97.5]))
def external():
    idx,queries,deletions=collect()
    models={k:Rank(v) for k,v in idx.items()}
    records=[]
    for p,kind,s,target,y in queries+deletions:
        opts=idx[p];d,j=models[p].top(s)
        near=set(swaps(s))&opts.keys()
        exact=s if s in opts else ''
        fix=exact or (next(iter(near)) if len(near)==1 else '')
        for m,k in [('Exact',exact),('One-swap',fix),('Dirichlet',d),('JM',j)]:
            pred=opts.get(k,'')
            records.append(dict(cluster=p,type=kind,query=s,method=m,selected=k,output=pred,answered=int(bool(pred)),reference_name=target,reference=y,right=int(k==target and pred==y)))
    sensitivity=[r for r in records if r['type']=='deletion']
    records=[r for r in records if r['type']!='deletion']
    save('deletion_predictions.csv',sensitivity)
    print('Deletion sensitivity')
    summary(sensitivity,'deletion_summary.csv')
    print('New benchmark')
    save('new_predictions.csv',records)
    summary(records,'new_summary.csv')
    contrast(records,'One-swap','Exact')
if __name__=='__main__':
    (ROOT/"results").mkdir(exist_ok=True)
    external()
    if '--external-only' not in sys.argv:
        original()
        original(True)
```

End of EASA replication source.
