"""Cross-check the scikit-learn classifiers with two tools from the course list: Weka and Orange.

Same data, same time-based hold-out split (oldest 80% of dates train, newest 20% test), same features.
Writes reports/tables/tool_crosscheck.csv and data/processed/features_{train,test}.arff (open in the Weka GUI).

Optional tools, kept out of the app's requirements:
  python3.13 -m venv .venv-tools && .venv-tools/bin/pip install -r requirements-tools.txt   (Weka needs Java 11+)
  .venv-tools/bin/python -m scripts.tool_crosscheck
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

from src.classification.split import LABELS, holdout_split, load_dataset, selected_features
from src.utils.helpers import PROJECT_ROOT, get_path


def _score(tool, model, y, pred):
    return {
        "tool": tool,
        "model": model,
        "accuracy": round(accuracy_score(y, pred), 3),
        "macro_f1": round(f1_score(y, pred, average="macro", labels=LABELS, zero_division=0), 3),
    }


def write_arff(df: pd.DataFrame, feats: list[str], path) -> None:
    lines = ["@RELATION stocksense"]
    lines += [f"@ATTRIBUTE {f} NUMERIC" for f in feats]
    lines += ["@ATTRIBUTE label {" + ",".join(LABELS) + "}", "@DATA"]
    vals = df[feats].astype(float).round(6).astype(str).replace("nan", "?")
    lines += (vals.agg(",".join, axis=1) + "," + df["label"].astype(str)).tolist()
    path.write_text("\n".join(lines) + "\n")


def run_sklearn(tr, te, feats):
    out = []
    models = [("Decision tree", DecisionTreeClassifier(max_depth=5, random_state=0)), ("Naive Bayes", GaussianNB())]
    for name, m in models:
        m.fit(tr[feats].fillna(0), tr.label)
        out.append(_score("scikit-learn", name, te.label, m.predict(te[feats].fillna(0))))
    return out


def run_weka(train_arff, test_arff):
    import weka.core.jvm as jvm
    from weka.classifiers import Classifier, Evaluation
    from weka.core.converters import Loader

    jvm.start(packages=False)
    try:
        load = Loader(classname="weka.core.converters.ArffLoader")
        tr, te = load.load_file(str(train_arff)), load.load_file(str(test_arff))
        tr.class_is_last()
        te.class_is_last()
        out = []
        for name, cls, opts in [
            ("J48 decision tree", "weka.classifiers.trees.J48", ["-C", "0.25", "-M", "50"]),
            ("Naive Bayes", "weka.classifiers.bayes.NaiveBayes", []),
        ]:
            c = Classifier(classname=cls, options=opts)
            c.build_classifier(tr)
            ev = Evaluation(tr)
            ev.test_model(c, te)
            actual = [LABELS[int(p.actual)] for p in ev.predictions]
            pred = [LABELS[int(p.predicted)] for p in ev.predictions]
            out.append(_score("Weka", name, actual, pred))
        return out
    finally:
        jvm.stop()


def run_orange(tr, te, feats):
    from Orange.classification import NaiveBayesLearner, TreeLearner
    from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table
    from Orange.preprocess import Discretize

    dom = Domain([ContinuousVariable(f) for f in feats], DiscreteVariable("label", values=LABELS))

    def table(d):
        return Table.from_numpy(dom, d[feats].to_numpy(float), d["label"].map(LABELS.index).to_numpy(float))

    ttr, tte = table(tr), table(te)
    out = []
    learners = [("Tree", TreeLearner(max_depth=5)), ("Naive Bayes", NaiveBayesLearner(preprocessors=[Discretize()]))]
    for name, learner in learners:
        model = learner(ttr)
        pred = [LABELS[int(i)] for i in model(tte)]
        out.append(_score("Orange", name, te.label.tolist(), pred))
    return out


def main() -> pd.DataFrame:
    df = load_dataset()
    feats = selected_features()
    tr, te = holdout_split(df)
    proc = PROJECT_ROOT / "data" / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    a_tr, a_te = proc / "features_train.arff", proc / "features_test.arff"
    write_arff(tr, feats, a_tr)
    write_arff(te, feats, a_te)

    rows = run_sklearn(tr, te, feats)
    for runner, args in [(run_weka, (a_tr, a_te)), (run_orange, (tr, te, feats))]:
        try:
            rows += runner(*args)
        except ImportError as exc:
            print(f"skipped {runner.__name__}: {exc} (install requirements-tools.txt)")
    rand = np.random.default_rng(0).choice(LABELS, len(te), p=te.label.value_counts(normalize=True)[LABELS].values)
    rows.append(_score("baseline", "Random (class shares)", te.label, rand))
    res = pd.DataFrame(rows)
    res.to_csv(get_path("tables") / "tool_crosscheck.csv", index=False)
    print(f"train {len(tr)} rows, test {len(te)} rows, {len(feats)} features\n{res.to_string(index=False)}")
    return res


if __name__ == "__main__":
    main()
