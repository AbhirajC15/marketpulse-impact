import json, sys, numpy as np
sys.path.insert(0,'.')
import joblib
m=joblib.load('model_v2.joblib')
f=m.named_steps['features']; clf=m.named_steps['clf']
def vec(v):
    inv=sorted(v.items(), key=lambda kv: kv[1])
    return [k for k,_ in inv]
out={
 "word":{"vocab":{k:int(v) for k,v in f.word_.vocabulary_.items()},"idf":f.word_.idf_.round(8).tolist()},
 "char":{"vocab":{k:int(v) for k,v in f.char_.vocabulary_.items()},"idf":f.char_.idf_.round(8).tolist()},
 "coef":clf.coef_.round(8).tolist(),"intercept":clf.intercept_.round(8).tolist(),
 "classes":[int(c) for c in clf.classes_]}
json.dump(out,open('static/model_v2.json','w'),separators=(',',':'))
import os; print(os.path.getsize('static/model_v2.json')//1024,'KB', len(out['word']['vocab']), len(out['char']['vocab']), np.array(out['coef']).shape)
