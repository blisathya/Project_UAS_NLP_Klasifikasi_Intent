"""Pipeline offline: load artefak UTS → latih baseline+pembanding → evaluasi → simpan model."""
import os, json, pickle, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_recall_fscore_support
import joblib

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT = os.path.join(BASE, "artifacts")
MODEL_DIR = os.path.join(BASE, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

X_train = sparse.load_npz(os.path.join(ARTIFACT, "X_train_tfidf.npz"))
X_val   = sparse.load_npz(os.path.join(ARTIFACT, "X_val_tfidf.npz"))
X_test  = sparse.load_npz(os.path.join(ARTIFACT, "X_test_tfidf.npz"))
y_train = np.load(os.path.join(ARTIFACT, "y_train.npy"), allow_pickle=True)
y_val   = np.load(os.path.join(ARTIFACT, "y_val.npy"), allow_pickle=True)
y_test  = np.load(os.path.join(ARTIFACT, "y_test.npy"), allow_pickle=True)
with open(os.path.join(ARTIFACT, "tfidf_vectorizer.pkl"), "rb") as f:
    tfidf = pickle.load(f)

labels = sorted(list(set(y_train.tolist())))
inv = {lab: i for i, lab in enumerate(labels)}
ytr = np.array([inv[y] for y in y_train])
yv  = np.array([inv[y] for y in y_val])
yte = np.array([inv[y] for y in y_test])

candidates = {
    "svm_linear": LinearSVC(C=1.0, dual=False, max_iter=5000, random_state=RANDOM_SEED),
    "logreg": LogisticRegression(max_iter=2000, random_state=RANDOM_SEED),
    "nb": MultinomialNB(alpha=0.5),
    "rf": RandomForestClassifier(n_estimators=200, max_depth=20, random_state=RANDOM_SEED, n_jobs=-1),
}
results = {}
for name, clf in candidates.items():
    t0 = time.time()
    clf.fit(X_train, ytr)
    dt = time.time() - t0
    val_f1 = f1_score(yv, clf.predict(X_val), average="macro")
    pred = clf.predict(X_test)
    results[name] = {
        "train_time_s": round(dt, 3),
        "val_macro_f1": round(val_f1, 4),
        "test_acc": round(accuracy_score(yte, pred), 4),
        "test_macro_f1": round(f1_score(yte, pred, average="macro"), 4),
        "pred": pred, "model": clf,
    }
    print(f"{name:12} val_macro={val_f1:.4f} test_macro={results[name]['test_macro_f1']:.4f}")

# Primary = SVM (sesuai rencana UTS)
best_name = "svm_linear"
best = results[best_name]
pred = best["pred"]
print(f"\nModel utama: {best_name}")
print(classification_report(yte, pred, target_names=labels, digits=4))
cm = confusion_matrix(yte, pred)
print("Confusion matrix:\n", cm)

prec, rec, f1, sup = precision_recall_fscore_support(yte, pred, labels=range(len(labels)))
per_class = pd.DataFrame({"intent": labels, "precision": np.round(prec,4), "recall": np.round(rec,4), "f1": np.round(f1,4), "support": sup})
per_class.to_csv(os.path.join(MODEL_DIR, "hasil_evaluasi_per_kelas.csv"), index=False)
pd.DataFrame(cm, index=labels, columns=labels).to_csv(os.path.join(MODEL_DIR, "confusion_matrix.csv"))

joblib.dump(best["model"], os.path.join(MODEL_DIR, "model.joblib"))
joblib.dump(tfidf, os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib"))
for n, r in results.items():
    joblib.dump(r["model"], os.path.join(MODEL_DIR, f"model_{n}.joblib"))

json.dump({
    "label_to_id": inv,
    "id_to_label": {str(i): l for i, l in enumerate(labels)},
    "labels_ordered": labels,
}, open(os.path.join(MODEL_DIR, "label_map.json"), "w"), indent=2, ensure_ascii=False)

json.dump({
    "project": "Klasifikasi Intent Pertanyaan Mahasiswa FST",
    "seed": RANDOM_SEED,
    "selected_model": best_name,
    "tfidf_params": {"max_features": 3000, "ngram_range": [1,2], "min_df": 2, "max_df": 0.95},
    "split": {"train": 195, "val": 43, "test": 42},
    "version": "1.0.0",
}, open(os.path.join(MODEL_DIR, "config.json"), "w"), indent=2)

json.dump({
    "selected_model": best_name,
    "model_comparison": {k: {kk: vv for kk, vv in v.items() if kk not in ("pred", "model")} for k, v in results.items()},
    "test_macro_f1": best["test_macro_f1"],
    "test_accuracy": best["test_acc"],
    "confusion_matrix": cm.tolist(),
    "per_class": per_class.to_dict(orient="records"),
    "labels": labels,
}, open(os.path.join(MODEL_DIR, "eval_summary.json"), "w"), indent=2, ensure_ascii=False)

print("Selesai. Model disimpan di", MODEL_DIR)
