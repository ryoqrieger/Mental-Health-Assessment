"""Bindu prediction endpoint (Vercel serverless function).

Model: Random Forest (200 trees), Randomized Search, RFE feature set (15 questionnaire items), trained in Notebook 04
of the study and shipped as models/rf_randomized.pkl, unchanged.

At start-up the arrays are read straight out of that pickle: the scaler's mean and scale, and each tree's node
table. The pickle is opened with a restricted unpickler that never imports scikit-learn (its classes are replaced by
empty stand-ins that just hold their saved state), so the function needs only numpy and joblib. No pre-computed
export file exists. The input is the raw answer to each question; the scaler stored inside the pipeline is applied
first and the value is cast to float32 before each split test, exactly as scikit-learn does, so the output matches
the trained pipeline (tests/test_model.py).
"""
import json
import os
import pickle
from http.server import BaseHTTPRequestHandler

import numpy as np
from joblib import numpy_pickle

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "rf_randomized.pkl")

# Order is fixed by the trained model (data/splits/selected_features.json, key "rfe"):
# PSS-10 items 1, 2, 4, 10; GAD-7 items 1 and 3-7; PHQ-9 items 2, 3, 4, 6, 7.
FEATURE_ORDER = ["PSS1", "PSS2", "PSS4", "PSS10",
                 "GAD1", "GAD3", "GAD4", "GAD5", "GAD6", "GAD7",
                 "PHQ2", "PHQ3", "PHQ4", "PHQ6", "PHQ7"]
MAX_ANSWER    = {f: (4 if f.startswith("PSS") else 3) for f in FEATURE_ORDER}
CLASS_NAMES   = ["Stable", "Challenged", "Critical"]

# Held-out scores quoted on the result screen. Source: Notebook 07 (summary/Evaluation/test_performance_ci.csv and
# test_predictions_best_second.csv), 405 test students never used for tuning or selection. Update if the notebooks are re-run.
MODEL_INFO = {"heldout_n": 405, "heldout_accuracy": 0.9259, "stable_n": 22, "stable_precision": 0.7407}

_model = None


class _Stub:
    """Stands in for a scikit-learn / imbalanced-learn / scipy class: keeps the saved state and nothing else."""
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.state = state


_ALLOWED = ("numpy", "joblib", "collections", "builtins", "copyreg", "_codecs", "codecs")


class _Unpickler(numpy_pickle.NumpyUnpickler):
    def find_class(self, module, name):
        top = module.split(".")[0]
        if top in ("sklearn", "imblearn", "scipy"):
            return _Stub
        if top in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked class {module}.{name}")


def _read_pickle(path):
    original = numpy_pickle.NumpyUnpickler
    numpy_pickle.NumpyUnpickler = _Unpickler
    try:
        return numpy_pickle.load(path)
    finally:
        numpy_pickle.NumpyUnpickler = original


def get_model():
    global _model
    if _model is None:
        pipe = dict(_read_pickle(MODEL_PATH).state["steps"])
        scaler, forest = pipe["scaler"].state, pipe["clf"].state
        assert list(forest["classes_"]) == [0, 1, 2]
        feat, thr, left, right, val, roots = [], [], [], [], [], []
        offset = 0
        for est in forest["estimators_"]:
            t = est.state["tree_"].state
            nodes, values = t["nodes"], t["values"][:, 0, :]
            n = len(nodes)
            leaf = nodes["left_child"] == -1
            idx = np.arange(n) + offset
            left.append(np.where(leaf, idx, nodes["left_child"] + offset))     # leaves point to themselves
            right.append(np.where(leaf, idx, nodes["right_child"] + offset))
            feat.append(np.where(leaf, 0, nodes["feature"]))
            thr.append(np.where(leaf, 0.0, nodes["threshold"]))                # thresholds stay in scaled space
            val.append(values / values.sum(axis=1, keepdims=True))
            roots.append(offset)
            offset += n
        _model = {"feature": np.concatenate(feat).astype(np.int64), "threshold": np.concatenate(thr).astype(np.float64),
                  "left": np.concatenate(left).astype(np.int64), "right": np.concatenate(right).astype(np.int64),
                  "value": np.concatenate(val).astype(np.float64), "roots": np.array(roots, dtype=np.int64),
                  "mean": np.asarray(scaler["mean_"], dtype=np.float64), "scale": np.asarray(scaler["scale_"], dtype=np.float64),
                  "depth": 64}     # upper bound on tree depth; leaves point to themselves, so extra steps are harmless
        assert _model["mean"].shape[0] == len(FEATURE_ORDER)
    return _model


def predict_proba(x):
    """x: sequence of 15 raw answers in FEATURE_ORDER -> array of 3 class probabilities."""
    m = get_model()
    x = ((np.asarray(x, dtype=np.float64) - m["mean"]) / m["scale"]).astype(np.float32)
    node = m["roots"].astype(np.int64)
    for _ in range(m["depth"]):
        f = m["feature"][node]
        go_left = x[f] <= m["threshold"][node]
        nxt = np.where(go_left, m["left"][node], m["right"][node])
        if np.array_equal(nxt, node):
            break
        node = nxt
    return m["value"][node].mean(axis=0)


def validate(responses):
    missing = [f for f in FEATURE_ORDER if f not in responses]
    if missing:
        raise ValueError("Missing answers: " + ", ".join(missing))
    values = []
    for f in FEATURE_ORDER:
        v = responses[f]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or float(v) != int(v) or not 0 <= int(v) <= MAX_ANSWER[f]:
            raise ValueError(f"Invalid answer for {f}")
        values.append(int(v))
    return values


def _cors(h):
    h.send_header("Access-Control-Allow-Origin",  "*")
    h.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
    h.send_header("Access-Control-Allow-Headers", "Content-Type")


def _respond(h, status, payload):
    body = json.dumps(payload).encode()
    h.send_response(status)
    _cors(h)
    h.send_header("Content-Type",   "application/json")
    h.send_header("Content-Length", str(len(body)))
    h.end_headers()
    h.wfile.write(body)


class handler(BaseHTTPRequestHandler):

    def do_OPTIONS(self):
        self.send_response(200)
        _cors(self)
        self.end_headers()

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length))
            values = validate(data.get("responses", {}))
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            return _respond(self, 400, {"error": str(e)})
        try:
            probs = predict_proba(values)
            pred_idx = int(np.argmax(probs))
            _respond(self, 200, {
                "prediction":       CLASS_NAMES[pred_idx],
                "prediction_index": pred_idx,
                "confidence":       round(float(probs[pred_idx]) * 100, 1),
                "probabilities":    {CLASS_NAMES[i]: round(float(p) * 100, 1) for i, p in enumerate(probs)},
                "model_info":       MODEL_INFO,
            })
        except Exception:
            _respond(self, 500, {"error": "Prediction failed"})

    def log_message(self, *args):
        pass