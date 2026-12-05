"""
HandVoice - Step 2: train the static gesture classifier.

Loads data/gestures.csv, makes a stratified train/test split, trains a
RandomForestClassifier, prints accuracy + a per-class report, and saves the
model bundle to models/static_model.pkl.

Run from the project root:  python src/2_train_model.py
"""

import argparse
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from core import config
from core.predictor import save_model_bundle


def load_dataset(path=config.STATIC_DATA_CSV):
    if not path.exists():
        raise SystemExit(f"[ERROR] {path} not found. Run src/1_collect_data.py first.")
    df = pd.read_csv(path)
    missing = [c for c in [config.LABEL_COLUMN] + config.FEATURE_COLUMNS if c not in df]
    if missing:
        raise SystemExit(f"[ERROR] CSV is missing columns, e.g. {missing[:3]}")
    df = df.dropna()
    X = df[config.FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = df[config.LABEL_COLUMN].astype(str).to_numpy()
    return X, y


def print_class_counts(y):
    labels, counts = np.unique(y, return_counts=True)
    count_map = dict(zip(labels, counts))
    print("\nSamples per class:")
    for name in config.STATIC_CLASSES:
        n = count_map.get(name, 0)
        flag = "" if n >= config.TARGET_SAMPLES_PER_CLASS else "   <- below target"
        if n == 0:
            flag = "   <- MISSING (cannot be predicted)"
        print(f"  {name:<6} {n:>5}{flag}")
    extra = set(labels) - set(config.STATIC_CLASSES)
    if extra:
        print(f"  [WARN] Unknown labels in CSV: {sorted(extra)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    X, y = load_dataset()
    print(f"[INFO] Loaded {len(y)} samples, {X.shape[1]} features, "
          f"{len(np.unique(y))} classes")
    print_class_counts(y)

    # Stratify only if every class has at least 2 samples.
    _, counts = np.unique(y, return_counts=True)
    stratify = y if counts.min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=stratify)

    # NOTE: consecutive webcam frames are very similar, so a random split gives
    # an optimistic score. The real test is 3_inference.py on live video.
    model = RandomForestClassifier(
        n_estimators=args.trees,
        n_jobs=-1,
        random_state=args.seed,
        class_weight="balanced",
    )
    print(f"\n[INFO] Training RandomForest ({args.trees} trees) "
          f"on {len(y_train)} samples...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest accuracy: {acc * 100:.2f}%  ({len(y_test)} samples)\n")

    # Report in our canonical class order (only classes that are present).
    present = [c for c in config.STATIC_CLASSES if c in model.classes_]
    present += [c for c in model.classes_ if c not in present]
    print(classification_report(y_test, y_pred, labels=present, zero_division=0))

    # Per-class accuracy (= recall), worst first, which shows what to re-record.
    cm = confusion_matrix(y_test, y_pred, labels=present)
    support = cm.sum(axis=1)
    per_class = [(cm[i, i] / support[i], present[i], int(support[i]))
                 for i in range(len(present)) if support[i] > 0]
    print("Per-class accuracy (worst first):")
    for acc_c, name, n in sorted(per_class):
        bar = "#" * int(round(acc_c * 20))
        flag = "   <- check this sign" if acc_c < 0.9 else ""
        print(f"  {name:<6} {acc_c * 100:6.1f}%  {bar:<20} (n={n}){flag}")
    print()

    # Most frequent confusions, which tell you which signs to re-record.
    np.fill_diagonal(cm, 0)
    pairs = sorted(((cm[i, j], present[i], present[j])
                    for i in range(len(present)) for j in range(len(present))
                    if cm[i, j] > 0), reverse=True)[:8]
    if pairs:
        print("Top confusions (true -> predicted):")
        for n, t, p in pairs:
            print(f"  {t:<6} -> {p:<6} x{n}")

    # Refit on ALL data before saving so the live model sees every sample.
    model.fit(X, y)
    save_model_bundle(
        config.STATIC_MODEL_PATH,
        model,
        model.classes_,
        metadata={
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "n_samples": int(len(y)),
            "test_accuracy": float(acc),
            "model_type": "RandomForestClassifier",
            "n_estimators": args.trees,
        },
    )
    print(f"\n[INFO] Model saved to {config.STATIC_MODEL_PATH}")


if __name__ == "__main__":
    main()
