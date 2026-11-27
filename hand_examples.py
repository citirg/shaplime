import itertools, math, json
import numpy as np

out = {}
# interaction game
def f(z):
    x1, x2, x3 = z
    return 2*x1 + x2 + 4*x1*x2 + 6*x1*x2*x3
M = 3
Z = np.array(list(itertools.product([0, 1], repeat=M)))
y = np.array([f(z) for z in Z], float)
out['coalitions'] = [(z.tolist(), float(v)) for z, v in zip(Z, y)]

# exact Shapley by permutations
phi = np.zeros(M); perm_rows = []
for p in itertools.permutations(range(M)):
    z = np.zeros(M, int); prev = f(z); row = [0]*M
    for j in p:
        z[j] = 1; cur = f(z); row[j] = cur - prev; prev = cur
    perm_rows.append(([i+1 for i in p], row)); phi += row
phi /= math.factorial(M)
out['perm_rows'] = perm_rows; out['shapley'] = phi.tolist()

def wls(Z, y, w):
    X = np.c_[np.ones(len(Z)), Z]; W = np.diag(w)
    return np.linalg.solve(X.T @ W @ X, X.T @ W @ y)

# LIME, uniform weights
b = wls(Z, y, np.ones(len(Z))); out['lime_uniform'] = b.tolist()
# LIME, exponential kernel on Hamming distance to x=(1,1,1), sigma=1 and sigma=2
for s in (1.0, 2.0):
    d = (M - Z.sum(1)).astype(float)
    w = np.exp(-d**2 / s**2)
    out[f'lime_exp_w_{s}'] = w.tolist()
    out[f'lime_exp_{s}'] = wls(Z, y, w).tolist()
# Shapley kernel (large weight for empty and full coalition)
def shap_kernel(k):
    if k == 0 or k == M: return 1e9
    return (M - 1) / (math.comb(M, k) * k * (M - k))
w = np.array([shap_kernel(int(k)) for k in Z.sum(1)])
out['shap_kernel_w'] = [shap_kernel(k) for k in (1, 2)]
out['kernel_shap'] = wls(Z, y, w).tolist()

# saturation
g = lambda x1, x2: 10*min(x1, 5) + 2*x2
def ols(P):
    P = np.array(P, float); yy = np.array([g(a, b) for a, b in P])
    X = np.c_[np.ones(len(P)), P]
    return np.linalg.lstsq(X, yy, rcond=None)[0].tolist(), yy.tolist()
out['sat_narrow'] = ols([(8,3),(7,3),(9,3),(8,2),(8,4)])
out['sat_wide'] = ols([(8,3),(2,3),(14,3),(8,0),(8,6)])
out['sat_shap'] = [g(8,0)-g(0,0), g(0,3)-g(0,0), g(8,3)]
print(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o,"item") else str(o)))
