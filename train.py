"""Reproduce the Readmission Threshold Lab. Python >=3.10; numpy only.
Run from the project root: python scripts/train.py
An existing data/diabetic_data.csv is used; otherwise the official UCI ZIP is downloaded.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
import argparse, csv, hashlib, io, json, platform, urllib.request, zipfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
FEATURES = ['time_in_hospital', 'num_lab_procedures', 'num_procedures',
            'num_medications', 'number_outpatient', 'number_emergency',
            'number_inpatient', 'number_diagnoses']
SOURCE = 'https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip'
SEED = 42

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))

def loss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1-y) * np.log(1-p)))

def counts(y, p, t):
    flag = p >= t
    return {'tp': int(np.sum(flag & (y == 1))), 'fp': int(np.sum(flag & (y == 0))),
            'fn': int(np.sum(~flag & (y == 1))), 'tn': int(np.sum(~flag & (y == 0)))}

def threshold_metrics(y, p, t):
    c = counts(y, p, t)
    tp, fp, fn, tn = [c[k] for k in ('tp','fp','fn','tn')]
    return dict(c, threshold=float(t), sensitivity=tp/(tp+fn), specificity=tn/(tn+fp),
                precision=tp/(tp+fp) if tp+fp else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,
                accuracy=(tp+tn)/len(y), flagged=tp+fp, workload=(tp+fp)/len(y))

def ranking_metrics(y, p):
    # Threshold-grouped integration handles tied scores correctly, including the constant baseline.
    order = np.argsort(-p, kind='stable')
    sy, sp = y[order], p[order]
    ends = np.r_[np.where(np.diff(sp) != 0)[0], len(y)-1]
    tp = np.r_[0, np.cumsum(sy)[ends]].astype(float)
    fp = np.r_[0, (ends+1)-np.cumsum(sy)[ends]].astype(float)
    tpr, fpr = tp/y.sum(), fp/(len(y)-y.sum())
    auc = float(np.sum(np.diff(fpr)*(tpr[1:]+tpr[:-1])/2))
    ap = float(np.sum(np.diff(tpr)*tp[1:]/(tp[1:]+fp[1:])))
    return {'auroc': auc, 'average_precision': ap, 'log_loss': loss(y,p),
            'brier': float(np.mean((y-p)**2))}

def forward(x, w):
    h1 = np.maximum(0, x @ w[0] + w[1])
    h2 = np.maximum(0, h1 @ w[2] + w[3])
    return h1, h2, sigmoid(h2 @ w[4] + w[5]).ravel()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=ROOT/'data'/'diabetic_data.csv')
    args = parser.parse_args()
    args.data.parent.mkdir(parents=True, exist_ok=True)
    if not args.data.exists():
        print('Downloading official UCI dataset...', flush=True)
        archive = urllib.request.urlopen(SOURCE, timeout=90).read()
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            name = next(n for n in z.namelist() if n.endswith('diabetic_data.csv'))
            args.data.write_bytes(z.read(name))
    raw = args.data.read_bytes()
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    assert len(rows) == 101766, 'Expected the complete UCI dataset.'
    assert all(r['readmitted'] in ('<30','>30','NO') for r in rows)
    xraw = np.array([[float(r[f]) for f in FEATURES] for r in rows])
    assert np.isfinite(xraw).all() and (xraw >= 0).all()
    y = np.array([r['readmitted'] == '<30' for r in rows], dtype=float)
    groups = np.array([r['patient_nbr'] for r in rows])
    rng = np.random.default_rng(SEED)
    unique = np.unique(groups)
    rng.shuffle(unique)
    n1, n2 = int(.6*len(unique)), int(.8*len(unique))
    group_sets = [unique[:n1], unique[n1:n2], unique[n2:]]
    masks = [np.isin(groups, g) for g in group_sets]
    assert not (set(group_sets[0]) & set(group_sets[1]) or set(group_sets[0]) & set(group_sets[2]) or set(group_sets[1]) & set(group_sets[2]))
    tr, va, te = masks
    # Fit all transformations on training data alone. No resampling or class weights.
    transformed = np.log1p(xraw)
    mean, scale = transformed[tr].mean(0), transformed[tr].std(0)
    scale[scale == 0] = 1
    x = (transformed-mean)/scale
    xt, yt, xv, yv = x[tr], y[tr], x[va], y[va]
    w = [rng.normal(0, np.sqrt(2/8), (8,16)), np.zeros(16),
         rng.normal(0, np.sqrt(2/16), (16,8)), np.zeros(8),
         rng.normal(0, np.sqrt(1/8), (8,1)), np.array([np.log(yt.mean()/(1-yt.mean()))])]
    m, v = [np.zeros_like(a) for a in w], [np.zeros_like(a) for a in w]
    step, best_loss, best_epoch, stale = 0, float('inf'), 0, 0
    history, best = [], None
    for epoch in range(1,121):
        order = rng.permutation(len(yt))
        for start in range(0,len(yt),512):
            idx = order[start:start+512]
            xb, yb = xt[idx], yt[idx]
            h1,h2,p = forward(xb,w)
            dz = ((p-yb)/len(idx))[:,None]
            d2 = (dz @ w[4].T)*(h2>0)
            d1 = (d2 @ w[2].T)*(h1>0)
            grads = [xb.T@d1 + 1e-4*w[0], d1.sum(0), h1.T@d2 + 1e-4*w[2],
                     d2.sum(0), h2.T@dz + 1e-4*w[4], dz.sum(0)]
            step += 1
            for j,g in enumerate(grads):
                m[j] = .9*m[j]+.1*g
                v[j] = .999*v[j]+.001*g*g
                w[j] -= .001*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        tl, vl = loss(yt,forward(xt,w)[2]), loss(yv,forward(xv,w)[2])
        history.append({'epoch':epoch,'training_loss':tl,'validation_loss':vl})
        if vl < best_loss-1e-5:
            best_loss,best_epoch,stale,best = vl,epoch,0,[a.copy() for a in w]
        else:
            stale += 1
        if epoch % 10 == 0:
            print(f'Epoch {epoch}: training {tl:.5f}, validation {vl:.5f}',flush=True)
        if stale >= 15:
            break
    w = best
    vp = forward(xv,w)[2]
    grid = np.arange(1,100)/100
    selected = max((threshold_metrics(yv,vp,t) for t in grid),key=lambda r:r['f1'])['threshold']
    p = forward(x[te],w)[2]
    test_y = y[te]
    constant = np.full(len(test_y),yt.mean())
    summary = {
      'title':'Readmission Threshold Lab', 'authors':['Serban Negoita','Max Codex Kieffer'],
      'source':SOURCE, 'source_sha256':hashlib.sha256(raw).hexdigest(),
      'seed':SEED,'python':platform.python_version(),'numpy':np.__version__,
      'features':FEATURES,'total_encounters':len(rows),'total_patients':len(unique),
      'splits':{name:{'encounters':int(mask.sum()),'patients':len(gs),'positives':int(y[mask].sum()),'prevalence':float(y[mask].mean())}
        for name,mask,gs in zip(['train','validation','test'],masks,group_sets)},
      'architecture':[8,16,8,1],'activation':'ReLU / ReLU / sigmoid','parameters':sum(a.size for a in w),
      'optimizer':'Adam','learning_rate':.001,'batch_size':512,'l2':.0001,
      'max_epochs':120,'patience':15,'epochs_run':epoch,'selected_epoch':best_epoch,
      'selected_threshold':selected,'selection':'Maximum validation F1 on thresholds 0.01–0.99; first (lowest) threshold wins ties.',
      'test':dict(ranking_metrics(test_y,p),**threshold_metrics(test_y,p,selected)),
      'validation':dict(ranking_metrics(yv,vp),**threshold_metrics(yv,vp,selected)),
      'baseline':dict(ranking_metrics(test_y,constant),**threshold_metrics(test_y,constant,.5)),
      'baseline_probability':float(yt.mean()),'history':history,
      'patient_overlap':0,'cohort':'All 101,766 encounters; no exclusions. Includes deaths and other discharge dispositions.',
      'limitation':'Historical 1999–2008 data; eight numeric predictors; no external, temporal, subgroup or prospective validation. Repeated encounters within the test set are correlated. Readmissions outside the source systems may be unobserved. This is an educational exhibit, not a clinical decision tool.'
    }
    out = ROOT/'data'; out.mkdir(exist_ok=True)
    downloads = ROOT/'downloads'; downloads.mkdir(exist_ok=True)
    # Anonymous encounter labels replace source encounter and patient identifiers in public exports.
    records = [[round(float(prob),9),int(target),*[int(v) for v in features]]
               for prob,target,features in zip(p,test_y,xraw[te])]
    bundle = {'summary':summary,'predictions':records}
    (out/'results.json').write_text(json.dumps(bundle,separators=(',',':')),encoding='utf-8')
    (out/'results.js').write_text('window.LAB_DATA = '+json.dumps(bundle,separators=(',',':'))+';\n',encoding='utf-8')
    (downloads/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    with (downloads/'held-out-predictions.csv').open('w',newline='') as f:
        writer = csv.writer(f); writer.writerow(['example_id','probability','readmitted_within_30_days']+FEATURES)
        for i,r in enumerate(records): writer.writerow([f'H{i+1:05d}']+r)
    model = {'features':FEATURES,'transform':'log1p_then_standardize','mean':mean.tolist(),
             'scale':scale.tolist(),'weights':[a.tolist() for a in w],'architecture':[8,16,8,1]}
    (downloads/'trained-model.json').write_text(json.dumps(model),encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ['splits','selected_epoch','selected_threshold','test','baseline']},indent=2),flush=True)

if __name__ == '__main__': main()
