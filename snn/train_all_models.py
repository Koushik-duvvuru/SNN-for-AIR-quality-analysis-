"""
train_all_models.py – Train & benchmark all 5 model architectures, saving
results for the Streamlit comparison dashboard.

Produces:
    • ann_model.pkl, snn_model.pkl, plif_model.pkl, alif_model.pkl, converted_snn_model.pkl
    • benchmark_results.pkl  (losses, accuracies, confusion matrices, timings, etc.)
"""

import time
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
import warnings
warnings.filterwarnings("ignore")

from models import (SNN, ANN, ConvertedSNN, PLIFSNN, ALIFSNN,
                    rate_encode)

np.random.seed(42)

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
POLLUTANTS  = ["CO","NH3","NO2","OZONE","PM10","PM2.5","SO2"]
LABEL_NAMES = ["Good","Moderate","Poor","Severe"]
AQI_BREAKS  = {
    "PM2.5": [(30,0),(60,1),(90,2),(1e9,3)],
    "PM10":  [(50,0),(100,1),(250,2),(1e9,3)],
    "NO2":   [(40,0),(80,1),(180,2),(1e9,3)],
    "SO2":   [(40,0),(80,1),(380,2),(1e9,3)],
    "CO":    [(1, 0),(2, 1),(10, 2),(1e9,3)],
    "OZONE": [(50,0),(100,1),(168,2),(1e9,3)],
    "NH3":   [(200,0),(400,1),(800,2),(1e9,3)],
}

EPOCHS     = 80
BATCH_SIZE = 64
T          = 50     # timesteps for SNN variants
N_H1, N_H2 = 128, 64
LR         = 1e-3
MC_RUNS    = 10     # Monte Carlo inference runs

# ──────────────────────────────────────────────────────────────────────────────
# Data helpers  (reused from train_model.py)
# ──────────────────────────────────────────────────────────────────────────────

def pollutant_score(val, pol):
    if pd.isna(val): return np.nan
    for thr, sc in AQI_BREAKS[pol]:
        if val <= thr: return float(sc)
    return 3.0

def load_and_prepare(path="cpcbdata.csv"):
    df = pd.read_csv(path).drop_duplicates()
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=["pollutant_avg"])

    pivot = df.pivot_table(
        index=["state","city","station","last_update","latitude","longitude"],
        columns="pollutant_id", values="pollutant_avg"
    ).reset_index()
    pivot.columns.name = None

    for p in POLLUTANTS:
        if p not in pivot.columns: pivot[p] = np.nan
        pivot[f"sc_{p}"] = pivot[p].apply(lambda v: pollutant_score(v, p))

    sc_cols = [f"sc_{p}" for p in POLLUTANTS]
    pivot["mean_sc"]    = pivot[sc_cols].mean(axis=1)
    pivot["max_sc"]     = pivot[sc_cols].max(axis=1)
    pivot["n_avail"]    = pivot[POLLUTANTS].notna().sum(axis=1)
    pivot["ind_good"]   = (pivot["mean_sc"] < 0.5).astype(float)
    pivot["ind_poor"]   = (pivot["mean_sc"] >= 1.5).astype(float)
    pivot["ind_severe"] = (pivot["mean_sc"] >= 2.5).astype(float)
    pivot["aqi_label"]  = pivot["mean_sc"].apply(
        lambda x: int(round(x)) if not pd.isna(x) else 1)

    feat_cols = (POLLUTANTS + sc_cols +
                 ["mean_sc","max_sc","n_avail",
                  "ind_good","ind_poor","ind_severe",
                  "latitude","longitude"])
    X = pivot[feat_cols].values.astype(float)
    y = pivot["aqi_label"].values.astype(int)
    return X, y, feat_cols

def preprocess(X_train, X_test):
    imp = SimpleImputer(strategy="median")
    sc  = StandardScaler()
    X_train = sc.fit_transform(imp.fit_transform(X_train))
    X_test  = sc.transform(imp.transform(X_test))
    mn, mx = X_train.min(0), X_train.max(0)
    rng = np.where(mx - mn < 1e-8, 1.0, mx - mn)
    X_train = np.clip((X_train - mn) / rng, 0, 1).astype(np.float32)
    X_test  = np.clip((X_test  - mn) / rng, 0, 1).astype(np.float32)
    return X_train, X_test

def oversample(X, y):
    classes, counts = np.unique(y, return_counts=True)
    max_c = counts.max()
    Xs, ys = [], []
    for cls, cnt in zip(classes, counts):
        idx = np.where(y == cls)[0]
        rep = np.random.choice(idx, max_c, replace=(cnt < max_c))
        Xs.append(X[rep]); ys.append(np.full(max_c, cls, dtype=int))
    Xb = np.vstack(Xs); yb = np.concatenate(ys)
    p = np.random.permutation(len(yb))
    return Xb[p], yb[p]

# ──────────────────────────────────────────────────────────────────────────────
# Generic training loop
# ──────────────────────────────────────────────────────────────────────────────

def train_loop(model, X_train, y_train, X_test, y_test,
               epochs=EPOCHS, batch_size=BATCH_SIZE, is_ann=False):
    """
    Returns dict with:
        train_losses, train_accs, test_accs  (per epoch)
        train_time                            (total seconds)
    """
    X_b, y_b = oversample(X_train, y_train)
    n = len(X_b)
    train_losses = []
    train_accs   = []
    test_accs    = []

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        perm = np.random.permutation(n)
        X_s, y_s = X_b[perm], y_b[perm]
        total_loss, nb = 0.0, 0

        for s in range(0, n, batch_size):
            xb = X_s[s:s+batch_size]
            yb = y_s[s:s+batch_size]
            if is_ann:
                probs = model.forward(xb)
            else:
                probs = model.forward(rate_encode(xb, model.T))
            total_loss += model.loss(probs, yb)
            nb += 1
            model.backward(probs, yb)

        avg_loss = total_loss / nb
        train_losses.append(float(avg_loss))

        # Evaluate every 5 epochs (or first/last) to keep runtime sane
        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            if is_ann:
                tr_acc = accuracy_score(y_train, model.predict(X_train))
                te_acc = accuracy_score(y_test, model.predict(X_test))
            else:
                tr_acc = accuracy_score(y_train, model.predict(X_train, mc_runs=3))
                te_acc = accuracy_score(y_test, model.predict(X_test, mc_runs=3))
            train_accs.append((epoch, float(tr_acc)))
            test_accs.append((epoch, float(te_acc)))
            print(f"  Epoch {epoch:>4}/{epochs}  │  Loss {avg_loss:.4f}  │ "
                  f"Train {tr_acc:.3f}  │  Test {te_acc:.3f}")
        else:
            # Still track approximate
            pass

    train_time = time.time() - t0
    return {
        "train_losses": train_losses,
        "train_accs": train_accs,
        "test_accs": test_accs,
        "train_time": train_time,
    }


def full_eval(model, X_test, y_test, is_ann=False):
    """Return detailed metrics dict."""
    t0 = time.time()
    if is_ann:
        preds = model.predict(X_test)
    else:
        preds = model.predict(X_test, mc_runs=MC_RUNS)
    inf_time = time.time() - t0

    acc  = accuracy_score(y_test, preds)
    f1   = f1_score(y_test, preds, average="weighted", zero_division=0)
    prec = precision_score(y_test, preds, average="weighted", zero_division=0)
    rec  = recall_score(y_test, preds, average="weighted", zero_division=0)
    cm   = confusion_matrix(y_test, preds, labels=[0,1,2,3])

    present = sorted(np.unique(np.concatenate([y_test, preds])))
    names   = [LABEL_NAMES[i] for i in present]
    report  = classification_report(y_test, preds, labels=present,
                                    target_names=names, zero_division=0,
                                    output_dict=True)
    return {
        "accuracy": float(acc),
        "f1_weighted": float(f1),
        "precision_weighted": float(prec),
        "recall_weighted": float(rec),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "inference_time_sec": float(inf_time),
        "predictions": preds.tolist(),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  Multi‑Model Benchmark – India Air Quality (CPCB)")
    print("=" * 65 + "\n")

    # ── Data ──────────────────────────────────────────────────────────────
    X, y, feat_cols = load_and_prepare("cpcbdata.csv")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    X_tr, X_te = preprocess(X_tr, X_te)
    n_in = X_tr.shape[1]
    n_out = 4
    print(f"  Features: {n_in}   Train: {len(X_tr)}   Test: {len(X_te)}\n")

    results = {}  # master dict

    # ── 1.  ANN ───────────────────────────────────────────────────────────
    print("─" * 65)
    print("  Training ANN (MLP)")
    print("─" * 65)
    ann = ANN(n_in, N_H1, N_H2, n_out, lr=LR)
    hist_ann = train_loop(ann, X_tr, y_tr, X_te, y_te, is_ann=True)
    eval_ann = full_eval(ann, X_te, y_te, is_ann=True)
    results["ANN (MLP)"] = {**hist_ann, **eval_ann}
    pickle.dump(ann, open("ann_model.pkl", "wb"))
    print(f"  ✓ ANN done  –  acc={eval_ann['accuracy']:.3f}  "
          f"time={hist_ann['train_time']:.1f}s\n")

    # ── 2.  SNN (LIF baseline) ───────────────────────────────────────────
    print("─" * 65)
    print("  Training SNN (LIF baseline)")
    print("─" * 65)
    snn = SNN(n_in, N_H1, N_H2, n_out, T=T, lr=LR, tau_mem=20.0)
    hist_snn = train_loop(snn, X_tr, y_tr, X_te, y_te)
    eval_snn = full_eval(snn, X_te, y_te)
    results["SNN (LIF)"] = {**hist_snn, **eval_snn}
    pickle.dump(snn, open("snn_model.pkl", "wb"))
    print(f"  ✓ SNN done  –  acc={eval_snn['accuracy']:.3f}  "
          f"time={hist_snn['train_time']:.1f}s\n")

    # ── 3.  PLIF SNN ─────────────────────────────────────────────────────
    print("─" * 65)
    print("  Training PLIF SNN (Parametric LIF)")
    print("─" * 65)
    plif = PLIFSNN(n_in, N_H1, N_H2, n_out, T=T, lr=LR, tau_mem=20.0)
    hist_plif = train_loop(plif, X_tr, y_tr, X_te, y_te)
    eval_plif = full_eval(plif, X_te, y_te)
    results["PLIF SNN"] = {**hist_plif, **eval_plif}
    # Save learned tau values
    results["PLIF SNN"]["learned_taus"] = {
        k: v.tolist() for k, v in plif.get_learned_taus().items()
    }
    pickle.dump(plif, open("plif_model.pkl", "wb"))
    print(f"  ✓ PLIF done –  acc={eval_plif['accuracy']:.3f}  "
          f"time={hist_plif['train_time']:.1f}s\n")

    # ── 4.  ALIF SNN ─────────────────────────────────────────────────────
    print("─" * 65)
    print("  Training ALIF SNN (Adaptive LIF)")
    print("─" * 65)
    alif = ALIFSNN(n_in, N_H1, N_H2, n_out, T=T, lr=LR,
                   tau_mem=20.0, tau_adapt=100.0, beta=0.1)
    hist_alif = train_loop(alif, X_tr, y_tr, X_te, y_te)
    eval_alif = full_eval(alif, X_te, y_te)
    results["ALIF SNN"] = {**hist_alif, **eval_alif}
    pickle.dump(alif, open("alif_model.pkl", "wb"))
    print(f"  ✓ ALIF done –  acc={eval_alif['accuracy']:.3f}  "
          f"time={hist_alif['train_time']:.1f}s\n")

    # ── 5.  ANN → SNN Conversion ─────────────────────────────────────────
    print("─" * 65)
    print("  Converting ANN → SNN (weight‑normalised IF)")
    print("─" * 65)
    conv = ConvertedSNN(ann, X_tr, T=T)
    eval_conv = full_eval(conv, X_te, y_te)
    results["Converted SNN"] = {
        "train_losses": [],  # no training
        "train_accs": [],
        "test_accs": [],
        "train_time": 0.0,
        **eval_conv
    }

    # Conversion quality: accuracy vs timesteps
    ts_range = [5, 10, 15, 20, 30, 50, 75, 100, 150, 200]
    conv_accs = conv.predict_at_timesteps(X_te, y_te, ts_range, mc_runs=5)
    results["Converted SNN"]["conversion_timesteps"] = ts_range
    results["Converted SNN"]["conversion_accs"] = conv_accs
    results["Converted SNN"]["ann_baseline_acc"] = float(eval_ann["accuracy"])
    pickle.dump(conv, open("converted_snn_model.pkl", "wb"))
    print(f"  ✓ Converted SNN  –  acc@T={T}: {eval_conv['accuracy']:.3f}")
    for t_val, a_val in zip(ts_range, conv_accs):
        print(f"      T={t_val:>4}  →  acc={a_val:.3f}")
    print()

    # ── Save benchmark results ────────────────────────────────────────────
    results["_meta"] = {
        "label_names": LABEL_NAMES,
        "n_features": n_in,
        "n_train": len(X_tr),
        "n_test": len(X_te),
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "timesteps": T,
        "y_test": y_te.tolist(),
    }
    pickle.dump(results, open("benchmark_results.pkl", "wb"))

    # ── Summary table ─────────────────────────────────────────────────────
    print("=" * 65)
    print("  SUMMARY")
    print("=" * 65)
    print(f"  {'Model':<20} {'Accuracy':>10} {'F1':>8} {'Train(s)':>10} {'Inf(s)':>8}")
    print("  " + "─" * 60)
    for name in ["ANN (MLP)", "SNN (LIF)", "PLIF SNN", "ALIF SNN", "Converted SNN"]:
        r = results[name]
        print(f"  {name:<20} {r['accuracy']:>10.4f} {r['f1_weighted']:>8.4f} "
              f"{r['train_time']:>10.1f} {r['inference_time_sec']:>8.2f}")
    print("=" * 65)
    print("\n  All models & results saved. Run `streamlit run app.py` to view.\n")


if __name__ == "__main__":
    main()
