"""Command-line CrossMatch calibration and held-out evaluation."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from fingerprint.evaluation import evaluate_dataset


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate and evaluate fingerprint matching on CrossMatch TIFF files."
    )
    parser.add_argument("dataset", type=Path, help="CrossMatch dataset directory")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".fingerprint_cache"),
        help="template cache outside the dataset (default: .fingerprint_cache)",
    )
    parser.add_argument(
        "--max-far",
        type=float,
        default=0.05,
        help="maximum calibration false-accept rate (default: 0.05)",
    )
    parser.add_argument("--json", action="store_true", help="print JSON only")
    args = parser.parse_args()

    def progress(index: int, total: int, path: Path) -> None:
        if not args.json:
            print(f"Extracting templates {index}/{total}: {path.name}", file=sys.stderr)

    report = evaluate_dataset(
        args.dataset,
        cache_dir=args.cache_dir,
        max_far=args.max_far,
        progress=progress,
    )
    values = asdict(report)
    if args.json:
        print(json.dumps(values, ensure_ascii=False, indent=2))
        return 0
    print(f"Identities: {report.identity_count}")
    print(f"Recommended threshold: {report.threshold:.9f}")
    print(
        f"Calibration FAR/FRR: {report.calibration_far:.4%} / "
        f"{report.calibration_frr:.4%}"
    )
    print(
        f"EER-like threshold/FAR/FRR: {report.eer_threshold:.9f} / "
        f"{report.eer_far:.4%} / {report.eer_frr:.4%}"
    )
    print(f"Held-out FAR/FRR: {report.test_far:.4%} / {report.test_frr:.4%}")
    print(
        "Score counts: "
        f"calibration={report.calibration_genuine_count} genuine + "
        f"{report.calibration_impostor_count} impostor, "
        f"test={report.test_genuine_count} genuine + "
        f"{report.test_impostor_count} impostor"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
