# preprocessing.py (versi disesuaikan)
import argparse
import os
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

SCALERS = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
    "none": None
}


def make_num_selector(df):
    return df.select_dtypes(include=[np.number]).columns.tolist()


def make_cat_selector(df):
    return df.select_dtypes(exclude=[np.number]).columns.tolist()


def main():
    ap = argparse.ArgumentParser(description="Generic preprocessing pipeline")
    ap.add_argument("--csv", required=True, help="Path ke file CSV input")
    ap.add_argument("--target", required=True, help="Nama kolom target/label")
    ap.add_argument("--test-size", type=float, default=0.2,
                    help="Proporsi test set (default 0.2)")
    ap.add_argument("--random-state", type=int, default=42, help="Seed split")
    ap.add_argument("--scaler", choices=list(SCALERS.keys()), default="standard",
                    help="Pilihan scaler: standard|minmax|robust|none")
    ap.add_argument("--train-model", action="store_true",
                    help="Jika diset, latih LogisticRegression cepat untuk sanity-check")
    ap.add_argument("--outdir", default="artifacts",
                    help="Folder output hasil preprocessing")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # 1) Load data
    df = pd.read_csv(args.csv)
    if args.target not in df.columns:
        raise ValueError(
            f"Kolom target '{args.target}' tidak ditemukan di CSV.")
    X = df.drop(columns=[args.target])
    y = df[args.target]

    # 2) Deteksi kolom numerik & kategori
    num_cols = make_num_selector(X)
    cat_cols = make_cat_selector(X)

    # 3) Build pipeline
    num_pipe = [("impute", SimpleImputer(strategy="median"))]
    if args.scaler != "none":
        num_pipe.append(("scale", SCALERS[args.scaler]()))
    num_pipe = Pipeline(steps=num_pipe)

    cat_pipe = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop"
    )

    # 4) Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state,
        stratify=y if y.nunique() > 1 else None
    )

    # 5) Fit/transform
    X_train_p = pre.fit_transform(X_train)
    X_test_p = pre.transform(X_test)

    # 6) Simpan hasil utama
    np.save(os.path.join(args.outdir, "X_train.npy"), X_train_p)
    np.save(os.path.join(args.outdir, "X_test.npy"), X_test_p)
    y_train.to_csv(os.path.join(args.outdir, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(args.outdir, "y_test.csv"), index=False)
    joblib.dump(pre, os.path.join(args.outdir, "preprocessor.joblib"))

    # 7) Simpan versi CSV dengan header fitur (lebih mudah dicek manual)
    feature_names = []
    if num_cols:
        feature_names.extend(num_cols)
    if cat_cols:
        ohe = pre.named_transformers_["cat"].named_steps["ohe"]
        feature_names.extend(ohe.get_feature_names_out(cat_cols).tolist())

    pd.DataFrame(X_train_p, columns=feature_names).to_csv(
        os.path.join(args.outdir, "X_train_processed.csv"), index=False
    )
    pd.DataFrame(X_test_p, columns=feature_names).to_csv(
        os.path.join(args.outdir, "X_test_processed.csv"), index=False
    )

    # 8) Simpan label terenkripsi angka (kalau target kategori/string)
    if y_train.dtype == object or str(y_train.dtype).startswith("category") or y_train.dtype == bool:
        y_train_enc = y_train.astype("category").cat.codes
        y_test_enc = y_test.astype("category").cat.codes
        pd.DataFrame({"y": y_train_enc}).to_csv(
            os.path.join(args.outdir, "y_train_encoded.csv"), index=False
        )
        pd.DataFrame({"y": y_test_enc}).to_csv(
            os.path.join(args.outdir, "y_test_encoded.csv"), index=False
        )

    print(
        f"[INFO] Shapes -> X_train: {X_train_p.shape}, X_test: {X_test_p.shape}")
    print(f"[INFO] Saved to '{args.outdir}'")

    # 9) (Opsional) Quick model untuk sanity check
    if args.train_model:
        if y_train.dtype == object or str(y_train.dtype).startswith("category") or y_train.dtype == bool:
            y_train_fit = y_train.astype("category").cat.codes
            y_test_fit = y_test.astype("category").cat.codes
        else:
            y_train_fit, y_test_fit = y_train, y_test

        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_train_p, y_train_fit)
        pred = clf.predict(X_test_p)
        acc = accuracy_score(y_test_fit, pred)
        print(f"[INFO] LogisticRegression accuracy (quick check): {acc:.4f}")
        joblib.dump(clf, os.path.join(args.outdir, "quick_model.joblib"))


if __name__ == "__main__":
    main()
