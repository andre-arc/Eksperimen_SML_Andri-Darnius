"""Otomatisasi preprocessing dataset German Credit (Kriteria 1 - Skilled).

Konversi langkah-langkah preprocessing dari notebook eksperimen menjadi satu
fungsi yang mengembalikan data siap latih. Dijalankan langsung menghasilkan
train.csv & test.csv di folder german_credit_preprocessing/.
"""
from pathlib import Path
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Kolom sesuai dokumentasi UCI German Credit.
CATEGORICAL = [
    "checking_status", "credit_history", "purpose", "savings_status",
    "employment_since", "personal_status_sex", "other_debtors", "property_type",
    "other_installment_plans", "housing", "job", "telephone", "foreign_worker",
]
NUMERIC = [
    "duration_months", "credit_amount", "installment_rate", "residence_since",
    "age_years", "existing_credits", "num_dependents",
]


def preprocess_data(input_csv: str, out_dir: str, test_size: float = 0.2,
                    random_state: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Baca CSV mentah -> encoding, scaling, split -> tulis train/test CSV.

    - target 1(good)/2(bad) dipetakan ke 1/0.
    - kolom kategorikal di-one-hot encode.
    - kolom numerik distandarisasi (fit di train saja, hindari data leakage).
    """
    df = pd.read_csv(input_csv)
    df = df.drop_duplicates()
    df["target"] = (df["target"] == 1).astype(int)  # 1 = kredit baik

    y = df["target"]
    X = df.drop(columns=["target"])
    X = pd.get_dummies(X, columns=CATEGORICAL, drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train[NUMERIC] = scaler.fit_transform(X_train[NUMERIC])
    X_test[NUMERIC] = scaler.transform(X_test[NUMERIC])

    train = X_train.copy(); train["target"] = y_train.values
    test = X_test.copy(); test["target"] = y_test.values

    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    print(f"[automate] train={train.shape} test={test.shape} -> {out}")
    return train, test


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(here.parent / "german_credit_raw" / "german_credit_raw.csv"))
    ap.add_argument("--out", default=str(here / "german_credit_preprocessing"))
    args = ap.parse_args()

    train, test = preprocess_data(args.input, args.out)

    # ponytail: satu cek runnable — struktur & target valid setelah preprocessing.
    assert "target" in train.columns and "target" in test.columns
    assert set(train["target"].unique()) <= {0, 1}
    assert len(train) > len(test) > 0
    assert train.shape[1] == test.shape[1]
    print("[automate] self-check OK")
