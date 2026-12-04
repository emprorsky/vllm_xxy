from pathlib import Path
p=Path('evidence_figures.py');s=p.read_text();s=s.replace('import matplotlib\n',"sys.path.append('/root/miniconda3/lib/python3.12/site-packages')\nimport matplotlib\n");p.write_text(s)
p=Path('empirical_cost_fit.py');s=p.read_text();s=s.replace('from scipy.optimize import nnls',"""def nnls(X,y):
    # Seven independent terms: enumerate active sets, solve each least-squares system.
    best=float('inf');coef=np.zeros(X.shape[1])
    for mask in range(1,1 << X.shape[1]):
        pos=[i for i in range(X.shape[1]) if mask >> i & 1]
        weights=np.linalg.lstsq(X[:,pos],y,rcond=None)[0]
        if np.min(weights)<-1e-9:continue
        trial=np.zeros(X.shape[1]);trial[pos]=np.maximum(weights,0)
        err=np.linalg.norm(X@trial-y)
        if err<best:best,coef=err,trial
    return coef,best""");p.write_text(s)

