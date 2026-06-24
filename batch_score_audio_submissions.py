#!/usr/bin/env python
"""Batch-score TRIDENT audio-track submissions stored in subfolders.

Each child folder under ``--submissions-root`` is treated as one submission
folder and is expected to contain the four standard audio-track files:

- tfq.jsonl
- mcq.jsonl
- typea_oeq.jsonl
- typeb_oeq.jsonl

The script writes a CSV table with the following columns:
Folder, TFQ_Acc, MCQ_Score, TypeB_AccDet, TypeB_Cover, TypeB_CHAIR,
TypeB_F0.5, TypeA_Cover, TypeA_CHAIR, TypeA_F0.5, TCS.

Example with the regex OEQ parser:
python batch_score_audio_submissions.py \
  --data-root /root/autodl-tmp/trident \
  --submissions-root /root/project/outputs/all_runs \
  --split public_val \
  --modality audio \
  --oeq-parser regex \
  --output-csv batch_score_summary.csv

Example with the Qwen OEQ parser:
python batch_score_audio_submissions.py \
  --data-root /root/autodl-tmp/trident \
  --submissions-root /root/project/outputs/all_runs \
  --split public_val \
  --modality audio \
  --oeq-parser qwen \
  --qwen-model-path /root/Qwen3.5-4B \
  --parser-cache batch_oeq_parser_cache.jsonl \
  --output-csv batch_score_summary.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from tqdm import tqdm

from score_audio_submission import (
    OUTPUT_FILES,
    QwenOEQParser,
    compute_tcs,
    load_mcq_ground_truth,
    load_oeq_ground_truth,
    load_tfq_ground_truth,
    score_mcq,
    score_oeq_artifacts,
    score_tfq,
    score_typeb_detection,
    str_to_bool,
    validate_submission_like,
)

CSV_FIELDS = [
    "Folder",
    "TFQ_Acc",
    "MCQ_Score",
    "TypeB_AccDet",
    "TypeB_Cover",
    "TypeB_CHAIR",
    "TypeB_F0.5",
    "TypeA_Cover",
    "TypeA_CHAIR",
    "TypeA_F0.5",
    "TCS",
]


def format_float(value: float | int | None) -> str:
    """Return a compact fixed-precision string for CSV output."""
    if value is None:
        return ""
    return f"{float(value):.6f}"


def has_submission_files(folder: Path) -> bool:
    """Check whether a directory looks like a flat TRIDENT submission folder."""
    return all((folder / filename).is_file() for filename in OUTPUT_FILES.values())


def find_submission_folders(root: Path, recursive: bool) -> list[Path]:
    """Find submission folders below root.

    By default, only direct child directories are scored. With ``--recursive`` we
    scan all descendants and keep directories containing the required JSONL set.
    If ``root`` itself contains the submission files, it is scored as a single
    folder as well.
    """
    root = root.expanduser().resolve()
    folders: list[Path] = []
    if has_submission_files(root):
        folders.append(root)

    candidates = root.rglob("*") if recursive else root.iterdir()
    for path in candidates:
        if path.is_dir() and has_submission_files(path):
            folders.append(path)

    # Remove duplicates while preserving order.
    seen: set[Path] = set()
    unique_folders: list[Path] = []
    for folder in folders:
        if folder not in seen:
            seen.add(folder)
            unique_folders.append(folder)
    return sorted(unique_folders, key=lambda p: str(p.relative_to(root) if p != root else p.name))


def row_from_scores(folder: Path, root: Path, scores: dict[str, Any]) -> dict[str, str]:
    """Convert detailed score dictionaries into the requested flat CSV row."""
    try:
        folder_name = str(folder.relative_to(root))
    except ValueError:
        folder_name = str(folder)

    return {
        "Folder": folder_name,
        "TFQ_Acc": format_float(scores["tfq"]["acc_tfq"]),
        "MCQ_Score": format_float(scores["mcq"]["score_mcq"]),
        "TypeB_AccDet": format_float(scores["typeb_det"]["acc_det"]),
        "TypeB_Cover": format_float(scores["typeb_art"]["cover"]),
        "TypeB_CHAIR": format_float(scores["typeb_art"]["chair"]),
        "TypeB_F0.5": format_float(scores["typeb_art"]["f_0_5"]),
        "TypeA_Cover": format_float(scores["typea_art"]["cover"]),
        "TypeA_CHAIR": format_float(scores["typea_art"]["chair"]),
        "TypeA_F0.5": format_float(scores["typea_art"]["f_0_5"]),
        "TCS": format_float(scores["tcs"]["TCS"]),
    }


def empty_error_row(folder: Path, root: Path) -> dict[str, str]:
    """Create a row with only the Folder field populated after a scoring error."""
    try:
        folder_name = str(folder.relative_to(root))
    except ValueError:
        folder_name = str(folder)
    row = {field: "" for field in CSV_FIELDS}
    row["Folder"] = folder_name
    return row


def score_one_folder(
    folder: Path,
    tfq_gt: dict[str, dict[str, Any]],
    mcq_gt: dict[str, dict[str, Any]],
    oeq_gt: dict[str, dict[str, Any]],
    strict: bool,
    oeq_parser: str,
    qwen_parser: QwenOEQParser | None,
) -> tuple[dict[str, Any], list[str]]:
    """Score one submission folder and return detailed scores plus warnings."""
    submission_records, warnings = validate_submission_like(folder, strict=strict)

    parsed_typea_by_sid: dict[str, dict[str, Any]] | None = None
    parsed_typeb_by_sid: dict[str, dict[str, Any]] | None = None
    if oeq_parser == "qwen":
        if qwen_parser is None:
            raise RuntimeError("Qwen parser is not initialized.")
        parsed_typea_by_sid = qwen_parser.parse_records("typea_oeq", submission_records["typea_oeq"])
        parsed_typeb_by_sid = qwen_parser.parse_records("typeb_oeq", submission_records["typeb_oeq"])

    tfq = score_tfq(submission_records["tfq"], tfq_gt)
    mcq = score_mcq(submission_records["mcq"], mcq_gt, strict=strict)
    typeb_det = score_typeb_detection(submission_records["typeb_oeq"], oeq_gt, parsed_typeb_by_sid)
    typea_art = score_oeq_artifacts(submission_records["typea_oeq"], oeq_gt, "typea_oeq", parsed_typea_by_sid)
    typeb_art = score_oeq_artifacts(submission_records["typeb_oeq"], oeq_gt, "typeb_oeq", parsed_typeb_by_sid)

    # Keep the same official-score convention used by score_audio_submission.py:
    # TCS uses Type-A OEQ F0.5 as the hallucination robustness term.
    tcs = compute_tcs(tfq["acc_tfq"], mcq["score_mcq"], typeb_det["acc_det"], typea_art["f_0_5"])

    return {
        "tfq": tfq,
        "mcq": mcq,
        "typeb_det": typeb_det,
        "typea_art": typea_art,
        "typeb_art": typeb_art,
        "tcs": tcs,
    }, warnings


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/root/autodl-tmp/trident"))
    parser.add_argument("--submissions-root", type=Path, default=r"/root/project/audio-deepfake-main/audio-deepfake-main/outputs/stage1_results", help="Folder containing one submission per child folder.")
    parser.add_argument("--split", default="public_val")
    parser.add_argument("--modality", default="audio")
    parser.add_argument("--output-csv", type=Path, default=r"/root/project/audio-deepfake-main/audio-deepfake-main/outputs/stage1_results/result.csv")
    parser.add_argument("--output-json", type=Path, default=r"/root/project/audio-deepfake-main/audio-deepfake-main/outputs/stage1_results/result.json", help="Optional detailed JSON output path.")
    parser.add_argument("--oeq-parser", choices=("regex", "qwen"), default="qwen")
    parser.add_argument("--qwen-model-path", type=Path, default="/root/Qwen3.5-4B")
    parser.add_argument("--parser-cache", type=Path, default=r"/root/project/audio-deepfake-main/audio-deepfake-main/outputs/stage1_results/batch_oeq_parser_cache.jsonl")
    parser.add_argument("--parser-batch-size", type=int, default=32)
    parser.add_argument("--parser-max-new-tokens", type=int, default=128)
    parser.add_argument("--parser-device", default="cuda")
    parser.add_argument("--parser-dtype", default="bfloat16")
    parser.add_argument("--strict", default="false", help="Whether invalid submissions should raise immediately.")
    parser.add_argument("--recursive", action="store_true", help="Recursively find submission folders below --submissions-root.")
    parser.add_argument("--fail-fast", action="store_true", help="Stop on the first folder that fails to score.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    strict = str_to_bool(args.strict)
    root = args.submissions_root.expanduser().resolve()

    if args.split == "private_test":
        raise SystemExit("private_test has no public ground truth; batch scoring is unavailable.")
    if not root.exists():
        raise SystemExit(f"Submissions root does not exist: {root}")

    folders = find_submission_folders(root, recursive=args.recursive)
    if not folders:
        expected = ", ".join(OUTPUT_FILES.values())
        raise SystemExit(f"No submission folders found under {root}. Expected files: {expected}")

    print(f"Found {len(folders)} submission folder(s) under {root}")
    print("Loading ground truth...")
    tfq_gt = load_tfq_ground_truth(args.data_root, args.split, args.modality)
    mcq_gt = load_mcq_ground_truth(args.data_root, args.split, args.modality)
    oeq_gt = load_oeq_ground_truth(args.data_root, args.split, args.modality)

    qwen_parser: QwenOEQParser | None = None
    if args.oeq_parser == "qwen":
        if args.qwen_model_path is None:
            raise SystemExit("--qwen-model-path is required when --oeq-parser qwen is selected.")
        qwen_parser = QwenOEQParser(
            model_path=args.qwen_model_path,
            cache_path=args.parser_cache,
            batch_size=args.parser_batch_size,
            max_new_tokens=args.parser_max_new_tokens,
            device=args.parser_device,
            dtype=args.parser_dtype,
        )

    rows: list[dict[str, str]] = []
    details: dict[str, Any] = {
        "data_root": str(args.data_root),
        "submissions_root": str(root),
        "split": args.split,
        "modality": args.modality,
        "oeq_parser": args.oeq_parser,
        "folders": {},
        "errors": {},
    }

    for folder in tqdm(folders, desc="Scoring folders"):
        try:
            scores, warnings = score_one_folder(
                folder=folder,
                tfq_gt=tfq_gt,
                mcq_gt=mcq_gt,
                oeq_gt=oeq_gt,
                strict=strict,
                oeq_parser=args.oeq_parser,
                qwen_parser=qwen_parser,
            )
            rows.append(row_from_scores(folder, root, scores))
            folder_key = str(folder.relative_to(root) if folder != root else folder.name)
            details["folders"][folder_key] = {**scores, "warnings": warnings}
        except Exception as exc:  # noqa: BLE001 - batch scoring should continue by default.
            folder_key = str(folder.relative_to(root) if folder != root else folder.name)
            details["errors"][folder_key] = str(exc)
            rows.append(empty_error_row(folder, root))
            print(f"[WARN] Failed to score {folder}: {exc}")
            if args.fail_fast:
                raise

    if qwen_parser is not None:
        qwen_parser.save_cache()
        details["parser_fallback_count"] = qwen_parser.fallback_count
        details["parser_invalid_json_count"] = qwen_parser.invalid_json_count
        details["parser_cache"] = str(args.parser_cache) if args.parser_cache else None

    write_csv(args.output_csv, rows)
    if args.output_json is not None:
        write_json(args.output_json, details)

    print(f"Batch CSV summary: {args.output_csv}")
    if args.output_json is not None:
        print(f"Detailed JSON summary: {args.output_json}")


if __name__ == "__main__":
    main()
