import json, sys, time, warnings, itertools
import numpy as np
from scipy.stats import spearmanr
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score
import shap
from lime.lime_tabular import LimeTabularExplainer
warnings.filterwarnings("ignore")
import logging; logging.getLogger("shap").setLevel(logging.ERROR)

SEED = 42
N_INST, N_REP, TOPK = 50, 20, 5

def setup(name):
    if name == "breast_cancer":
        d = load_breast_cancer(); X, y = d.data, d.target
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)
        m = RandomForestClassifier(n_estimators=100, random_state=SEED).fit(Xtr, ytr)
        f = lambda A: m.predict_proba(A)[:, 1]
        perf = ("accuracy", accuracy_score(yte, m.predict(Xte)))
    else:
        d = load_diabetes(); X, y = d.data, d.target
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED)
        m = GradientBoostingRegressor(random_state=SEED).fit(Xtr, ytr)
        f = m.predict
        perf = ("R2", r2_score(yte, m.predict(Xte)))
    rng = np.random.RandomState(SEED)
    bg = Xtr[rng.choice(len(Xtr), 50, replace=False)]
    idx = rng.choice(len(Xte), N_INST, replace=False)
    return dict(name=name, m=m, f=f, Xtr=Xtr, Xte=Xte, bg=bg, inst=Xte[idx], perf=perf,
                M=X.shape[1], names=list(d.feature_names))

def lime_explain(S, x, seed, n=5000, kw=None):
    ex = LimeTabularExplainer(S["Xtr"], mode="regression", random_state=seed, kernel_width=kw)
    e = ex.explain_instance(x, S["f"], num_features=S["M"], num_samples=n)
    w = np.zeros(S["M"])
    for j, v in e.local_exp[1]: w[j] = v
    return w, float(e.intercept[1]), float(e.local_pred[0]), float(e.score)

def kshap_explain(S, x, seed, n="auto"):
    np.random.seed(seed)
    ex = shap.KernelExplainer(S["f"], S["bg"])
    sv = np.asarray(ex.shap_values(x, nsamples=n, silent=True)).ravel()
    return sv, float(np.ravel(ex.expected_value)[0])

def tshap_explain(S, x):
    ex = S.setdefault("_tx", shap.TreeExplainer(S["m"], data=S["bg"], feature_perturbation="interventional"))
    sv = np.asarray(ex.shap_values(x.reshape(1, -1), check_additivity=False))
    ev = np.ravel(ex.expected_value)
    if sv.ndim == 3: sv, ev = sv[0, :, 1], ev[1]
    else: sv, ev = sv[0], ev[0]
    return sv, float(ev)

def topk(a, k=TOPK): return set(np.argsort(-np.abs(a))[:k].tolist())
def jacc(a, b, k=TOPK):
    A, B = topk(a, k), topk(b, k); return len(A & B) / len(A | B)
def pairwise(runs, fn):
    return float(np.mean([fn(a, b) for a, b in itertools.combinations(runs, 2)]))
def spear(a, b):
    r = spearmanr(a, b)[0]; return 0.0 if np.isnan(r) else float(r)
def signagree(ref, a, k=TOPK):
    t = list(topk(ref, k)); return float(np.mean(np.sign(ref[t]) == np.sign(a[t])))
def deletion(S, x, order, kmax):
    mu = S["Xtr"].mean(0); f0 = S["f"](x.reshape(1, -1))[0]; out = [0.0]; z = x.copy()
    for j in order[:kmax]:
        z[j] = mu[j]; out.append(abs(f0 - S["f"](z.reshape(1, -1))[0]))
    return out

def main_experiment(S):
    M = S["M"]; kmax = min(M, 10); rng = np.random.RandomState(SEED)
    R = {k: [] for k in ["lae_lime","lae_ks","lae_ts","jac_lime","jac_ks","sp_lime","sp_ks",
                         "t_lime","t_ks","t_ts","ag_sp_lime","ag_jac_lime","ag_sign_lime",
                         "ag_sp_ks","ag_jac_ks","ks_mae","r2_lime"]}
    D = {k: [] for k in ["lime","ks","ts","rand"]}
    for i, x in enumerate(S["inst"]):
        fx = S["f"](x.reshape(1, -1))[0]
        t = time.perf_counter(); ts, ev = tshap_explain(S, x); R["t_ts"].append(time.perf_counter() - t)
        R["lae_ts"].append(abs(fx - (ev + ts.sum())))
        L, K = [], []
        for r in range(N_REP):
            t = time.perf_counter(); w, b0, lp, sc = lime_explain(S, x, 1000 + r); R["t_lime"].append(time.perf_counter() - t)
            R["lae_lime"].append(abs(fx - lp)); R["r2_lime"].append(sc); L.append(w)
            t = time.perf_counter(); sv, e2 = kshap_explain(S, x, 1000 + r); R["t_ks"].append(time.perf_counter() - t)
            R["lae_ks"].append(abs(fx - (e2 + sv.sum()))); R["ks_mae"].append(float(np.mean(np.abs(sv - ts)))); K.append(sv)
        R["jac_lime"].append(pairwise(L, jacc)); R["jac_ks"].append(pairwise(K, jacc))
        R["sp_lime"].append(pairwise(L, spear)); R["sp_ks"].append(pairwise(K, spear))
        R["ag_sp_lime"].append(np.mean([spear(ts, w) for w in L])); R["ag_jac_lime"].append(np.mean([jacc(ts, w) for w in L]))
        R["ag_sign_lime"].append(np.mean([signagree(ts, w) for w in L]))
        R["ag_sp_ks"].append(np.mean([spear(ts, w) for w in K])); R["ag_jac_ks"].append(np.mean([jacc(ts, w) for w in K]))
        D["lime"].append(deletion(S, x, np.argsort(-np.abs(L[0])), kmax))
        D["ks"].append(deletion(S, x, np.argsort(-np.abs(K[0])), kmax))
        D["ts"].append(deletion(S, x, np.argsort(-np.abs(ts)), kmax))
        D["rand"].append(np.mean([deletion(S, x, rng.permutation(M), kmax) for _ in range(20)], 0).tolist())
        if i == 0: S["example"] = dict(fx=float(fx), ev=ev, ts=ts.tolist(), lime=L[0].tolist(), lime_all=[w.tolist() for w in L], x=x.tolist())
        print(S["name"], "inst", i, flush=True)
    fr = S["f"](S["Xte"])
    return dict(metrics={k: [float(np.mean(v)), float(np.std(v))] for k, v in R.items()},
                deletion={k: np.mean(v, 0).tolist() for k, v in D.items()},
                pred_std=float(fr.std()), pred_range=float(fr.max() - fr.min()), example=S["example"])

def sweep_samples(S, n_inst=10, n_rep=10):
    out = {"lime": {}, "ks": {}}
    for n in [100, 500, 1000, 5000]:
        j = [pairwise([lime_explain(S, x, 2000 + r, n=n)[0] for r in range(n_rep)], jacc) for x in S["inst"][:n_inst]]
        out["lime"][n] = [float(np.mean(j)), float(np.std(j))]; print("sweep lime", n, flush=True)
    for n in [100, 500, 1000, 2 * S["M"] + 2048]:
        j = [pairwise([kshap_explain(S, x, 2000 + r, n=n)[0] for r in range(n_rep)], jacc) for x in S["inst"][:n_inst]]
        out["ks"][n] = [float(np.mean(j)), float(np.std(j))]; print("sweep ks", n, flush=True)
    return out

def sweep_kernel(S, n_inst=20, n_rep=5):
    out = {}
    for c in [0.25, 0.5, 0.75, 1.5, 3.0]:
        kw = c * np.sqrt(S["M"]); r2, lae, jc, ag, top1 = [], [], [], [], []
        for x in S["inst"][:n_inst]:
            fx = S["f"](x.reshape(1, -1))[0]; ts, _ = tshap_explain(S, x); runs = []
            for r in range(n_rep):
                w, b0, lp, sc = lime_explain(S, x, 3000 + r, kw=kw)
                runs.append(w); r2.append(sc); lae.append(abs(fx - lp)); ag.append(spear(ts, w))
            jc.append(pairwise(runs, jacc)); top1.append(float(np.max(np.abs(np.mean(runs, 0)))))
        out[c] = dict(r2=float(np.mean(r2)), lae=float(np.mean(lae)), jac=float(np.mean(jc)),
                      sp_ts=float(np.mean(ag)), top1=float(np.mean(top1)))
        print("kernel", c, flush=True)
    return out

if __name__ == "__main__":
    name = sys.argv[1]; S = setup(name)
    res = dict(dataset=name, M=S["M"], perf=S["perf"], names=S["names"], n_inst=N_INST, n_rep=N_REP)
    res["main"] = main_experiment(S); json.dump(res, open(f"res_{name}.json", "w"), indent=1)
    res["sweep_samples"] = sweep_samples(S); json.dump(res, open(f"res_{name}.json", "w"), indent=1)
    res["sweep_kernel"] = sweep_kernel(S); json.dump(res, open(f"res_{name}.json", "w"), indent=1)
    print("DONE", flush=True)
