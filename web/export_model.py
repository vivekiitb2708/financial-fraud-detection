"""Regenerate the public synthetic logistic model and reference scores."""
import json
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import generate, split_masks, FEATURES, select_threshold
def export():
    X,y,days=generate()
    tr,va,_=split_masks(days)
    p=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=2708))
    p.fit(X[tr],y[tr])
    s,lr=p[0],p[1]
    threshold=select_threshold(y[va],p.predict_proba(X[va])[:,1])['threshold']
    model=dict(kind='logistic_regression',synthetic=True,seed=2708,threshold=threshold,feature_names=FEATURES,mean=s.mean_.tolist(),scale=s.scale_.tolist(),coef=lr.coef_[0].tolist(),intercept=float(lr.intercept_[0]))
    return p,model
if __name__=='__main__':
    p,model=export()
    if '--write' in sys.argv:
        Path(__file__).with_name('model.json').write_text(json.dumps(model,indent=2)+'\n',encoding='utf-8')
    else:
        rows=json.load(sys.stdin)
        x=[[np.log1p(r['amount']),r['hour'],r['distance'],r['velocity'],r['device'],r['age']] for r in rows]
        print(json.dumps(dict(model=model,scores=p.predict_proba(x)[:,1].tolist())))
