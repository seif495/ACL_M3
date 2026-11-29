"""Runs OpenFPL's released models (github.com/daniegr/OpenFPL, play.ipynb's procedure) on inputs
built by openfpl_features.py. CI only: the models are joblib pickles, and loading a pickle can run
code, so every pickle goes through an unpickler that refuses anything outside a short list of
sklearn / xgboost / numpy classes, and the job that runs this has a read-only token and no secrets.

    python openfpl_predict.py <OpenFPL checkout> <features.parquet> <out.parquet>
"""
import os
import re
import sys

import joblib
import joblib.numpy_pickle as jnp
import numpy as np
import pandas as pd

ALLOWED = [
    r"sklearn\.(ensemble|tree|preprocessing|base|utils)(\..*)?",
    r"xgboost\.(sklearn|core)",
    r"numpy",
    r"numpy\.(_core|core)\.(multiarray|numeric)",
    r"numpy\.random(\..*)?",
    r"joblib\.numpy_pickle",
]
ALLOWED_NAMES = {
    "builtins": {"slice", "set", "frozenset", "complex", "bytearray", "dict", "list", "tuple", "object",
                 "float", "int", "str", "bool", "range"},
    "collections": {"OrderedDict", "defaultdict"},
    "copyreg": {"_reconstructor"},
    "_codecs": {"encode"},
}
SEEN = set()


class SafeUnpickler(jnp.NumpyUnpickler):
    def find_class(self, module, name):
        SEEN.add((module, name))
        ok = name in ALLOWED_NAMES.get(module, ()) or any(re.fullmatch(p, module) for p in ALLOWED)
        if not ok:
            raise RuntimeError(f"refusing to load {module}.{name}")
        return super().find_class(module, name)


jnp.NumpyUnpickler = SafeUnpickler    # joblib.load builds its unpickler from this module attribute


def load(path):
    return joblib.load(path)


def main():
    repo, feats_path, out_path = sys.argv[1:4]
    feats = pd.read_parquet(feats_path)
    positions = ["GK", "DEF", "MID", "FWD"]
    models = {p: [] for p in positions}
    for cv in range(1, 6):
        for p in positions:
            d = os.path.join(repo, "models", f"cv{cv}_{p}")
            log = open(os.path.join(d, "search.txt"), encoding="utf-8").read()
            top = [x.split(" ")[0] for x in log.split("The population is:")[-1].split("Candidate ")[1:]]
            for c in top:
                cdir = os.path.join(d, c)
                files = os.listdir(cdir)
                assert len(files) == 1, cdir
                models[p].append((f"cv{cv}/{c}/{files[0]}", load(os.path.join(cdir, files[0]))))
    xscaler = load(os.path.join(repo, "models", "xscaler.save"))
    yscaler = load(os.path.join(repo, "models", "yscaler.save"))
    features = load(os.path.join(repo, "models", "features.save"))
    xcols = list(xscaler.feature_names_in_)
    missing = [c for c in xcols if c not in feats.columns]
    if missing:
        raise SystemExit(f"inputs missing: {missing}")
    print("models per position:", {p: len(v) for p, v in models.items()})
    print("kinds:", sorted({n.split("/")[-1].split("_")[0] for v in models.values() for n, _ in v}))
    print("globals loaded:", sorted(f"{m}.{n}" for m, n in SEEN))

    out = []
    for p in positions:
        rows = feats[feats["position"] == p]
        if rows.empty:
            continue
        x = rows[xcols].to_numpy()
        xs = np.nan_to_num(xscaler.transform(np.nan_to_num(x).astype("float32"))).astype("float32")
        idx = [xcols.index(f) for f in features[p]]
        xs = xs[:, idx]
        preds = []
        for _, m in models[p]:
            y = m.predict(xs)
            preds.append(yscaler.inverse_transform(y.reshape(-1, 1)).reshape(-1))
        preds = np.vstack(preds)
        part = rows[["season", "GW", "fixture", "team", "name", "position", "element", "total_points", "minutes"]].copy()
        part["openfpl"] = np.median(preds, axis=0)
        part["openfpl_spread"] = preds.std(axis=0)
        out.append(part)
        print(f"{p}: {len(rows)} rows, {len(features[p])} inputs, {preds.shape[0]} models, "
              f"mean prediction {part['openfpl'].mean():.3f}")
    res = pd.concat(out)
    res.to_parquet(out_path, index=False)
    print(f"{len(res)} predictions -> {out_path}")


if __name__ == "__main__":
    main()
