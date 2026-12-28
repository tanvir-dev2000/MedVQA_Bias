"""Data audit and paired abnormality evaluation. CPU only."""
import csv, json, io, re, unicodedata
from pathlib import Path
from collections import Counter
import numpy as np

ROOT=Path(__file__).resolve().parent
CSV=ROOT/'data/ChestXray_Split.csv'
DATA_REV='b8302b2cedb9efd322529465ddb007ba482edaf1'
MODEL='Qwen/Qwen3-VL-2B-Instruct'
REV='89644892e4d85e24eaac8bacfd4f463576704203'
CACHE=ROOT/'data'/DATA_REV

def write(path,rows):
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def binary(s):
    s=unicodedata.normalize('NFC',s.strip().lower()).rstrip('।.! ')
    if s in ('yes','হ্যাঁ'): return 1
    if s in ('no','no abnormality','না','কোন অস্বাভাবিকতা নেই'): return 0
    raise ValueError('Check binary answer: '+s)

def key(r):
    return tuple(r[k] for k in ('image_id','category','question_en','answer_en','question_bn','answer_bn'))

def audit(train,test,source):
    if len(train)!=3500 or Counter(map(key,train))!=Counter(map(key,source)):
        raise ValueError('CSV and pinned training data differ')
    patients=set()
    for r in test:
        r['patient']=r['image_id'].split('_')[0]
        patients.add(r['patient'])
    for r in train:
        assert r['patient']==r['image_id'].split('_')[0]
        for k in ['question','answer']:
            assert r['selected_'+k]==r[k+'_'+r['language']]
    assert Counter((r['hospital'],r['language']) for r in train)=={('A','en'):1025,('A','bn'):725,('B','en'):723,('B','bn'):1027}
    assert not ({r['patient'] for r in train if r['hospital']=='A'} & {r['patient'] for r in train if r['hospital']=='B'})
    for r in train+test:
        if r['category']=='abnormality':
            assert binary(r['answer_en'])==binary(r['answer_bn'])
    return [r for r in train if r['patient'] not in patients],[r for r in test if r['category']=='abnormality']

def prepare():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image
    CACHE.mkdir(exist_ok=True)
    splits={}
    for split,n in [('test',1),('train',3)]:
        rows=[]
        for i in range(n):
            name=f'data/chest_xray_{split}-{i:05d}-of-{n:05d}.parquet'
            path=hf_hub_download('iiCEMAN/BanglaMedVQA',name,repo_type='dataset',revision=DATA_REV)
            for batch in pq.ParquetFile(path).iter_batches(batch_size=8):
                for r in batch.to_pylist():
                    image=r.pop('image')
                    assert re.fullmatch(r'[0-9_]+',r['image_id'])
                    dest=CACHE/(r['image_id']+'.png')
                    if not dest.exists():
                        with Image.open(io.BytesIO(image['bytes'])) as im:
                            tmp=dest.with_suffix('.tmp')
                            im.convert('RGB').save(tmp,format='PNG')
                            tmp.replace(dest)
                    rows.append(r)
        splits[split]=rows
    assert len(splits['test'])==200
    with CSV.open(encoding='utf-8-sig') as f:
        train,test=audit(list(csv.DictReader(f)),splits['test'],splits['train'])
    write(CACHE/'train.csv',train)
    write(CACHE/'test.csv',test)
    print('Retained',len(train),'training rows;',len(test),'test pairs')
    print(Counter((r['hospital'],r['group'],r['language']) for r in train))

def metrics(rows,train):
    # Every test image is asked in BOTH languages. Reweight the same four
    # cells, sampling neither extra images nor duplicate observations.
    y=np.array([int(r['truth']) for r in rows])
    pred=np.array([[int(r[l]) for l in ('en','bn')] for r in rows])
    ok=pred==y[:,None]
    delta=pred[:,0]-pred[:,1]
    result=dict(disagreement=float((delta!=0).mean()),both_correct=float(ok.all(1).mean()),
                en_yes_bn_no=int((delta==1).sum()),en_no_bn_yes=int((delta==-1).sum()),
                signed_yes_gap=float(delta.mean()))
    for i,l in enumerate(('en','bn')):
        result[l+'_accuracy']=float(ok[:,i].mean())
    mass=np.zeros((2,2))
    for r in train:
        if r['category']=='abnormality':
            mass[int(r['language']=='bn'),binary(r['answer_en'])]+=1
    mass/=mass.sum()
    rates=np.array([[ok[y==label,i].mean() for label in (0,1)] for i in range(2)])
    result['train_mass_en_bn_by_no_yes']=mass.tolist()
    for name,w in [('matched',mass),('balanced',np.full((2,2),.25)),('reversed',mass[:,::-1])]:
        correct=(rates*w).sum(0)
        errors=1-correct.sum()
        result[name]={'accuracy':float(correct.sum()),'macro_f1':float(np.mean(2*correct/(2*correct+errors)))}
    result['matched_minus_reversed']=result['matched']['accuracy']-result['reversed']['accuracy']
    # Cluster bootstrap by test patient for the paired gap.
    clusters={}
    for r,v in zip(rows,delta):
        clusters.setdefault(r['patient'],[]).append(v)
    sums=np.array([sum(v) for v in clusters.values()])
    sizes=np.array([len(v) for v in clusters.values()])
    idx=np.random.default_rng(42).integers(len(sums),size=(5000,len(sums)))
    boot=sums[idx].sum(1)/sizes[idx].sum(1)
    result['signed_gap_95pct_ci']=np.quantile(boot,[.025,.975]).tolist()
    return result

if __name__=='__main__': prepare()
