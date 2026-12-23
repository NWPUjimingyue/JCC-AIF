from pathlib import Path as _P
ROOT = _P(__file__).resolve().parents[1]; RES = str(ROOT / "results")
import sys, os, pickle, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import cpo as P
v, like, hist = P.train(iters=800, hidden=128, log_path=RES + "/cpo2_model.pkl")
json.dump(hist, open(RES + "/cpo2_hist.json", "w"))
print("TRAIN DONE", flush=True)
