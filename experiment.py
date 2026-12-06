"""Independent controlled example of explanation disagreement on fictional energy demand."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import numpy as np

SEED = 73
TOLERANCE = 0.15
FEATURES = ("Temperature", "Humidity", "Activity")
MODELS = ("Full linear", "Regularised interaction", "Temperature focused", "Humidity focused")


def data(correlation, seed=SEED, n=720):
    rng = np.random.default_rng(seed)
    temperature = rng.normal(size=n)
    humidity = correlation * temperature + np.sqrt(1 - correlation**2) * rng.normal(size=n)
    activity = rng.normal(size=n)
    X = np.column_stack((temperature, humidity, activity))
    y = 30 + 3.0*temperature + 2.8*humidity + 2.1*activity + .45*temperature*activity + rng.normal(0, 1.9, n)
    order = rng.permutation(n)
    return X, y, order[:432], order[432:576], order[576:]


def basis(X, name):
    a, b, c = X.T
    one = np.ones(len(X))
    if name == "Full linear": return np.column_stack((one, a, b, c))
    if name == "Regularised interaction": return np.column_stack((one, a, b, c, a*c, b*c, a*a, b*b))
    if name == "Temperature focused": return np.column_stack((one, a, c, a*c))
    if name == "Humidity focused": return np.column_stack((one, b, c, b*c))
    raise ValueError(name)


def fit(X, y, name):
    design = basis(X, name)
    penalty = np.eye(design.shape[1]) * (18 if name == "Regularised interaction" else 1.0)
    penalty[0,0] = 0
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return lambda xx: basis(xx, name) @ weights


def rmse(y, predicted): return float(np.sqrt(np.mean((y - predicted)**2)))


def effects(X, predictor, feature, bins=8):
    # Use one held out reference population and empirical quantile intervals for both methods.
    edges = np.quantile(X[:, feature], np.linspace(0,1,bins+1))
    points = (edges[1:] + edges[:-1]) / 2
    counts, increments, pdp = [], [], []
    for i,(left,right) in enumerate(zip(edges[:-1],edges[1:])):
        mask = (X[:,feature] >= left) & ((X[:,feature] <= right) if i == bins-1 else (X[:,feature] < right))
        local = X[mask].copy()
        lo, hi = local.copy(), local.copy()
        lo[:,feature], hi[:,feature] = left, right
        counts.append(int(mask.sum()))
        increments.append(float(np.mean(predictor(hi)-predictor(lo))) if len(local) else 0.0)
        global_copy = X.copy(); global_copy[:,feature] = points[i]
        pdp.append(float(np.mean(predictor(global_copy))))
    # ALE at bin centres: sum previous average differences plus half current difference.
    increments = np.asarray(increments)
    ale = np.cumsum(increments) - increments/2
    pdp = np.asarray(pdp)
    for arr in (pdp, ale): arr -= np.average(arr,weights=counts)
    return points, np.asarray(counts), pdp, ale


def rounded(a): return [round(float(x),5) for x in a]


def condition(label, rho):
    X,y,train,val,test = data(rho)
    estimators = {name:fit(X[train],y[train],name) for name in MODELS}
    metrics = [{"name":name, "validation_rmse":rmse(y[val], fn(X[val])),
                "test_rmse":rmse(y[test],fn(X[test]))} for name,fn in estimators.items()]
    best = min(m["validation_rmse"] for m in metrics)
    for m in metrics:
        m["selected"] = m["validation_rmse"] <= best*(1+TOLERANCE)
        m["validation_rmse"] = round(m["validation_rmse"],5)
        m["test_rmse"] = round(m["test_rmse"],5)
    selected = [m["name"] for m in metrics if m["selected"]]
    features = []
    for idx, feature in enumerate(FEATURES):
        curves = []
        for name in selected:
            points, counts, pdp, ale = effects(X[test],estimators[name],idx)
            curves.append({"model":name,"pdp":rounded(pdp),"ale":rounded(ale)})
        disagreement = {}
        for method in ("pdp","ale"):
            gaps = [float(np.mean(np.abs(np.asarray(a[method])-np.asarray(b[method]))))
                    for a,b in itertools.combinations(curves,2)]
            disagreement[method] = round(float(np.mean(gaps)),5) if gaps else None
        features.append({"name":feature,"grid":rounded(points),"bin_counts":counts.tolist(),
                         "curves":curves,"mean_pairwise_disagreement":disagreement})
    return {"name":label,"target_correlation":rho,"observed_correlation":round(float(np.corrcoef(X[:,0],X[:,1])[0,1]),5),
            "models":metrics,"selected_count":len(selected),"features":features}


def run():
    return {"seed":SEED,"sample_size":720,"split":{"train":432,"validation":144,"test":144},
            "tolerance":TOLERANCE,"scope":"Fictional energy demand. Independent demonstration, not doctoral results.",
            "conditions":[condition("Weak dependence",.10),condition("Strong dependence",.92)]}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--output",default="output/experiment.json")
    args=parser.parse_args(); p=Path(args.output); p.parent.mkdir(parents=True,exist_ok=True)
    report=run(); p.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print([(x['name'],x['selected_count']) for x in report['conditions']])
