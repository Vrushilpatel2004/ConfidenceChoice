
import pandas as pd
import numpy as np
import hashlib
from pathlib import Path
from sklearn.model_selection import train_test_split

DATASETS = ("breast_cancer", "pima", "banknote")
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PIMA_ZERO_MISSING = (
    "plasma glucose concentration", "diastolic blood pressure",
    "triceps skinfold thickness", "insulin", "body mass index",
)
BANKNOTE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt"
BANKNOTE_SHA256 = "d0539aaed2139ba7a587b3e34fb345ce503ff7d5d33dbf9912d8e195ce425cb9"
DATASET_INFO = {
    "breast_cancer": {
        "name": "Breast Cancer Wisconsin Diagnostic", "plot_title": "Breast Cancer",
        "filename": "breast_cancer.csv",
        "source_url": "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html",
        "class_labels": {"0": "malignant", "1": "benign"},
    },
    "pima": {
        "name": "Pima Indians Diabetes", "plot_title": "Pima Diabetes",
        "filename": "pima-indians-diabetes.csv",
        "source_url": "repository:data/pima-indians-diabetes.csv",
        "source_note": "Existing project CSV; original feature and target values retained on disk.",
        "class_labels": {"0": "no diabetes", "1": "diabetes"},
    },
    "banknote": {
        "name": "UCI Banknote Authentication", "plot_title": "Banknote Authentication",
        "filename": "data_banknote_authentication.txt", "source_url": BANKNOTE_URL,
        "dataset_url": "https://archive.ics.uci.edu/dataset/267/banknote+authentication",
        "citation": "Lohweg, V. (2012). Banknote Authentication. UCI Machine Learning Repository. DOI:10.24432/C55P57.",
        "license": "CC BY 4.0",
        "class_labels": {"0": "genuine", "1": "forged"},
        "class_label_note": "Original numeric codes preserved. The genuine=0/forged=1 interpretation follows the LMU KOSMOS loader; UCI's variable table does not explicitly map the codes.",
        "class_label_source": "https://docs.6gqt.mobile.ifi.lmu.de/api/kosmos/ml/datasets/banknote_dataset/index.html",
    },
}


def load_dataset(name="breast_cancer"):
    """Load local data; Pima zero replacement is a fixed rule, not a fitted step.

    Missing-value medians and scaling are learned later, inside model pipelines.
    """
    if name == "breast_cancer":
        file_path = DATA_DIR / DATASET_INFO[name]["filename"]
        df = pd.read_csv(file_path)
        return df.drop(columns=["target"]), df["target"]
    if name == "pima":
        df = pd.read_csv(DATA_DIR / DATASET_INFO[name]["filename"])
        X = df.drop(columns=["diabetic"])
        X[list(PIMA_ZERO_MISSING)] = X[list(PIMA_ZERO_MISSING)].replace(0, np.nan)
        return X, df["diabetic"]
    if name == "banknote":
        path = DATA_DIR / DATASET_INFO[name]["filename"]
        if not path.exists():
            raise FileNotFoundError("Download Banknote first: python -m src.download_dataset --dataset banknote")
        if hashlib.sha256(path.read_bytes()).hexdigest() != BANKNOTE_SHA256:
            raise ValueError("Banknote file differs from the verified official UCI download")
        df = pd.read_csv(path, header=None, names=["variance", "skewness", "curtosis", "entropy", "class"])
        return df.drop(columns=["class"]), df["class"]
    raise ValueError(f"Unknown dataset {name!r}; choose from {DATASETS}")


def load_data(dataset="breast_cancer", random_state=42):
    """Apply the original stratified 60/20/20 protocol to a selected dataset."""
    X, y = load_dataset(dataset)

    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )

    X_train, X_cal, y_train, y_cal = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=random_state, stratify=y_dev
    )

    return X_train, X_cal, X_test, y_train, y_cal, y_test


if __name__ == "__main__":
    X_train, X_cal, X_test, y_train, y_cal, y_test = load_data()

    print("Training samples:", len(X_train))
    print("Calibration samples:", len(X_cal))
    print("Testing samples:", len(X_test))
