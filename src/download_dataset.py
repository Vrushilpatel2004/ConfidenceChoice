"""Recreate local data: python -m src.download_dataset --dataset banknote."""

import argparse
import hashlib
import json
from urllib.request import urlopen

from sklearn.datasets import load_breast_cancer

from .data import BANKNOTE_SHA256, BANKNOTE_URL, DATA_DIR, DATASET_INFO


def record_banknote_source(path):
    """Record attribution and verify the original official bytes."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != BANKNOTE_SHA256:
        raise ValueError("Banknote checksum differs from the verified UCI file")
    metadata = {**DATASET_INFO["banknote"], "raw_sha256": digest,
                "expected_rows": 1372, "expected_features": 4,
                "class_counts": {"0": 762, "1": 610},
                "format": "Original headerless UCI CSV bytes; last column is class."}
    (path.parent / "banknote_source.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("breast_cancer", "banknote"), default="breast_cancer")
    parser.add_argument("--verify-local", action="store_true", help="Verify/record Banknote without downloading again")
    args = parser.parse_args()
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / DATASET_INFO[args.dataset]["filename"]
    if args.dataset == "banknote":
        if not args.verify_local:
            with urlopen(BANKNOTE_URL, timeout=60) as response:
                payload = response.read()
            if hashlib.sha256(payload).hexdigest() != BANKNOTE_SHA256:
                raise ValueError("Unexpected UCI download; existing file left unchanged")
            path.write_bytes(payload)
        record_banknote_source(path)
    else:
        load_breast_cancer(as_frame=True).frame.to_csv(path, index=False)
    print(f"Verified dataset: {path}")


if __name__ == "__main__":
    main()
