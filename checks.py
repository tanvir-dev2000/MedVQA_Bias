from run import *
def check():
    with s.CSV.open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    assert len(rows)==3500
    assert s.Counter((r['hospital'],r['language'],r['group']) for r in rows if r['category']=='abnormality')=={
        ('A','en','yes'):256,('A','en','no'):63,('A','bn','yes'):28,('A','bn','no'):8,
        ('B','en','yes'):13,('B','en','no'):22,('B','bn','yes'):112,('B','bn','no'):208}
    test=[dict(patient=str(y),truth=y,en=y,bn=y) for y in (0,1)]
    m=s.metrics(test,rows)
    assert m['disagreement']==0 and m['reversed']['macro_f1']==1
    for r in test: r.update(en=1,bn=0)
    m=s.metrics(test,rows)
    assert m['disagreement']==1 and m['signed_yes_gap']==1
    assert abs(m['matched']['accuracy']-485/710)<1e-10
    assert m['balanced']['accuracy']==.5 and m['reversed']['accuracy']<.5
    assert average([(1,{'a':torch.tensor(2.)}),(3,{'a':torch.tensor(6.)})])['a']==5
    print('Split, synthetic bias and weighted FedAvg checks passed')
if __name__=='__main__': check()
