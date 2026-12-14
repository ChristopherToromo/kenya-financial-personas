"""Run the whole project end to end: python -m src.pipeline"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier, export_text

from src import config, data, personas, plots, segment


def wshare(m, w):
    return float(np.average(np.asarray(m, dtype=float), weights=w))


def main() -> dict:
    # Step 2-3: data
    df = data.load()
    X = data.matrix(df)
    w = df[config.WEIGHT].to_numpy()
    overall = pd.Series(np.average(X, axis=0, weights=w), index=data.FEATURES)
    results = {"dataset": {"adults": len(df), "adults_represented_millions": round(w.sum() / 1e6, 2),
                           "behaviour_features": len(data.FEATURES), "national_rates": overall.round(3).to_dict()}}

    # Step 4: choose k
    cache = config.PROCESSED_FILE.with_name("k_comparison.json")
    if cache.exists():                       # about 4 minutes to recompute; delete the file to redo it
        comp = pd.read_json(cache, orient="index")
    else:
        comp = pd.DataFrame(segment.compare_k(X, w)).T
        comp.to_json(cache, orient="index")
    comp.index = comp.index.astype(int)
    k = 5
    results["k_comparison"] = comp.round(4).to_dict(orient="index")
    results["chosen_k"] = k
    plots.choose_k(comp, k)

    # Step 5: final latent class model
    model = segment.BernoulliMixture(k, n_init=8).fit(X, w)
    names = personas.name_segments(model.theta)
    post = model.predict_proba(X)
    seg = np.array(names)[post.argmax(axis=1)]
    km = segment.kmeans(X, w, k)
    results["model"] = {"bic": round(model.bic, 1), "mean_assignment_confidence": round(float(post.max(axis=1).mean()), 3),
                        "agreement_with_kmeans_ari": round(adjusted_rand_score(seg, km.labels_), 3)}

    # Step 6: profiles
    order = personas.NAMES
    prof = pd.DataFrame(model.theta.T, index=data.FEATURES, columns=names)[order]
    plots.heatmap(prof, overall)
    size = pd.Series({n: w[seg == n].sum() for n in order})
    plots.sizes(size)
    d = df.assign(persona=seg)
    who = pd.DataFrame({n: {
        "Median age": float(np.median(g["age"].dropna())),
        "Women": wshare(g["sex"] == "Female", g[config.WEIGHT]),
        "Urban": wshare(g["urban_rural"] == "Urban", g[config.WEIGHT]),
        "Poorest 40%": wshare(g["wealth_quintile"].isin(["Lowest", "Second"]), g[config.WEIGHT]),
        "Formally employed": wshare(g["livelihood"] == "Employed", g[config.WEIGHT]),
        "Very worried about daily needs": wshare(g["worry_daily_needs"] == "Very worried", g[config.WEIGHT]),
    } for n, g in d.groupby("persona")}).T.loc[order]
    plots.who(who)
    fh = d.groupby("persona").apply(lambda g: np.average(g["financial_health_score"], weights=g[config.WEIGHT]),
                                    include_groups=False).loc[order]
    top_counties = {n: (g.groupby("county")[config.WEIGHT].sum() / g[config.WEIGHT].sum()).sort_values(ascending=False)
                    .head(3).round(3).to_dict() for n, g in d.groupby("persona")}
    results["personas"] = {n: {
        "adults_millions": round(size[n] / 1e6, 2), "share": round(size[n] / size.sum(), 3),
        "financial_health_score": round(float(fh[n]), 3), "demographics": who.loc[n].round(3).to_dict(),
        "top_counties": top_counties[n],
        "signature_behaviours": (prof[n] - overall).sort_values(ascending=False).head(5).round(3).to_dict(),
        **personas.PLAYBOOK[n]} for n in order}

    # Step 7: a short quiz (decision tree) that places a new customer, checked on unseen clusters
    tr, te = next(GroupShuffleSplit(1, test_size=0.25, random_state=config.RANDOM_STATE)
                  .split(X, groups=df[config.CLUSTER]))
    tree = DecisionTreeClassifier(max_depth=config.QUIZ_DEPTH, min_samples_leaf=40, random_state=config.RANDOM_STATE)
    tree.fit(X[tr], seg[tr], sample_weight=w[tr])
    pred = tree.predict(X[te])
    acc = wshare(pred == seg[te], w[te])
    cm = pd.DataFrame(confusion_matrix(seg[te], pred, labels=order, sample_weight=w[te]), index=order, columns=order)
    plots.quiz_accuracy(cm, acc)
    used = [data.FEATURES[i] for i in sorted(set(tree.tree_.feature[tree.tree_.feature >= 0]))]
    results["quiz"] = {"accuracy_unseen_clusters": round(acc, 3), "max_questions": config.QUIZ_DEPTH,
                       "questions_used": used, "rules": export_text(tree, feature_names=data.FEATURES, decimals=1)}
    tree.fit(X, seg, sample_weight=w)   # final quiz on all data

    # Step 8: save for the app
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"mixture": model, "names": names, "quiz": tree, "features": data.FEATURES,
                 "profiles": prof, "overall": overall, "who": who, "sizes": size, "playbook": personas.PLAYBOOK},
                config.MODEL_DIR / "personas.joblib")
    config.METRICS_FILE.write_text(json.dumps(results, indent=2, default=float))
    return results


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: v for k, v in r.items() if k != "quiz"}, indent=1, default=float)[:3000])
    print(r["quiz"]["accuracy_unseen_clusters"], r["quiz"]["questions_used"])
