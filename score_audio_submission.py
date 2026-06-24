#!/usr/bin/env python
"""Score flat TRIDENT audio-track JSONL submissions on local splits.

Example Qwen OEQ parser run:
python score_audio_submission.py \
  --data-root E:/data/trident \
  --submission-dir out \
  --split public_val \
  --modality audio \
  --oeq-parser qwen \
  --qwen-model-path E:/model/Qwen3.5-4B \
  --parser-cache out/oeq_parser_cache.jsonl \
  --output-json out/score_summary_qwen_parser.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from tqdm import tqdm


ARTIFACT_NAMES = ["Clipping", "Hiss", "Buzz", "Pops", "Unnatural Prosody"]
OUTPUT_FILES = {
    "tfq": "tfq.jsonl",
    "mcq": "mcq.jsonl",
    "typea_oeq": "typea_oeq.jsonl",
    "typeb_oeq": "typeb_oeq.jsonl",
}
ARTIFACT_PATTERNS = {
    "Clipping": [
        r"\bclipping\b",
        r"\bclipped\b",
        r"\bdistortion\b",
        r"\bdistorted\b",
        r"\bsaturated\b",
        r"\bsaturation\b",
    ],
    "Hiss": [r"\bhiss\b", r"\bhissing\b", r"\bhigh[-\s]?frequency noise\b"],
    "Buzz": [r"\bbuzz\b", r"\bbuzzing\b", r"\bhum\b", r"\bhumming\b"],
    "Pops": [r"\bpop\b", r"\bpops\b", r"\bclick\b", r"\bclicks\b"],
    "Unnatural Prosody": [
        r"\bunnatural prosody\b",
        r"\bprosody\b",
        r"\brobotic\b",
        r"\bmonotone\b",
        r"\bintonation\b",
    ],
}



PARSER_PROMPT_TEMPLATE = """You are an AI evaluation engine. Your task is to process an analysis of a digital image(`Analysis Text`) and determine which artifacts from a predefined list(`Artifact Definitions`) are present.

Your evaluation must be based ** strictly ** on the definitions provided.

Your output must be a valid JSON object suitable for automated parsing. Do not include any justifications, explanations, or any text other than the JSON output.

---

# **1. Analysis Text**

{response}

---

# **2. Artifact Definitions**

You must check for the presence of the following artifacts. An artifact is "True" ** only if ** the `Analysis Text` provides evidence that matches its specific `Definition`.

* **Clipping**
    * **Definition**: ["A harsh, fuzzy, or crackling sound that occurs when the audio is too loud for the system to handle."]
* **Hiss**
    * **Definition**: ["High-frequency static noise, often described as a shhhh sound."]
* **Buzz**
    * **Definition**: ["Low-frequency tone, typically caused by electrical interference."]
* **Pops**
    * **Definition**: ["Abrupt, short, and sharp sounds that interrupt the audio."]
* **Unnatural Prosody**
    * **Definition**: ["Speech often sound robotic, monotonous, or flat, lacking natural intonation."]

---

# **Begin Evaluation**

Return JSON in this exact schema:
{{
  "label": "authentic|manipulated|unknown",
  "artifacts": []
}}

Rules:
1. Extract only artifacts that are explicitly mentioned or clearly described in the response.
2. Do not infer artifacts from the label alone.
3. Do not add artifacts just because they appear in the allowed list.
4. If the response says no clear artifact is detected, return an empty artifact list.
5. Map synonyms to the closest allowed artifact.
6. The label field should be "authentic" if the response indicates "Likely Authentic", "manipulated" if it indicates "Likely Manipulated", otherwise "unknown".
"""


def str_to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def issue(message: str, strict: bool, warnings: list[str]) -> None:
    if strict:
        raise ValueError(message)
    warnings.append(message)


def normalize_id(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def read_jsonl(path: str | Path, strict: bool = True, warnings: list[str] | None = None) -> list[dict[str, Any]]:
    path = Path(path)
    warnings = warnings if warnings is not None else []
    records: list[dict[str, Any]] = []
    if not path.exists():
        issue(f"Missing JSONL file: {path}", strict, warnings)
        return records
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                issue(f"Invalid JSON in {path} line {line_number}: {exc}", strict, warnings)
                continue
            if not isinstance(record, dict):
                issue(f"JSONL record is not an object in {path} line {line_number}", strict, warnings)
                continue
            if "response" in record and not isinstance(record["response"], str):
                issue(f"response must be a string in {path} line {line_number}", strict, warnings)
                record["response"] = str(record.get("response", ""))
            records.append(record)
    return records


def load_json_or_jsonl(path: Path) -> Any:
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def extract_records(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if not isinstance(payload, dict):
        return []
    for key in ("data", "records", "items", "questions", "annotations", "examples"):
        records = extract_records(payload.get(key))
        if records:
            return records
    if all(isinstance(value, dict) for value in payload.values()):
        return [value for value in payload.values()]
    return [payload]


def read_csv_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def find_modality_question_paths(data_root: Path, task_name: str, split: str, modality: str) -> list[Path]:
    task_dir = data_root / task_name / split
    patterns = [
        f"{modality[:3]}_*.json",
        f"{modality}_*.json",
        f"{modality[:3]}_*.jsonl",
        f"{modality}_*.jsonl",
    ]
    paths: list[Path] = []
    for pattern in patterns:
        for path in sorted(task_dir.glob(pattern)):
            if path not in paths:
                paths.append(path)
    if paths:
        return paths
    for pattern in ("*.jsonl", "*.json"):
        for path in sorted(task_dir.glob(pattern)):
            if path.name != "answers.jsonl" and path not in paths:
                paths.append(path)
    return paths


def load_question_records(data_root: Path, task_name: str, split: str, modality: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in find_modality_question_paths(data_root, task_name, split, modality):
        records.extend(extract_records(load_json_or_jsonl(path)))
    return records


def normalize_tf_answer(value: Any) -> str | None:
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (int, float)) and value in {0, 1}:
        return "True" if int(value) == 1 else "False"
    text = str(value).strip().lower()
    if text in {"true", "t", "yes", "y", "1"}:
        return "True"
    if text in {"false", "f", "no", "n", "0"}:
        return "False"
    return None


def normalize_label(value: Any) -> str | None:
    text = str(value).strip().lower()
    if text in {"0", "real", "authentic", "likely authentic"}:
        return "authentic"
    if text in {"1", "fake", "manipulated", "likely manipulated"}:
        return "manipulated"
    return None


def is_trueish(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in {"1", "true", "yes", "y", "fake", "present"}


def canonical_artifact(text: Any) -> str | None:
    lowered = str(text or "").strip().lower()
    aliases = {
        "clipping": "Clipping",
        "hiss": "Hiss",
        "buzz": "Buzz",
        "pops": "Pops",
        "pop": "Pops",
        "unnatural prosody": "Unnatural Prosody",
    }
    return aliases.get(lowered)


def extract_artifacts_from_response(response: str) -> set[str]:
    lowered = str(response or "").lower()
    artifacts: set[str] = set()
    for artifact, patterns in ARTIFACT_PATTERNS.items():
        if any(re.search(pattern, lowered) for pattern in patterns):
            artifacts.add(artifact)
    return artifacts


def parse_artifact_set(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, dict):
        return {artifact for artifact in ARTIFACT_NAMES if is_trueish(value.get(artifact))}
    if isinstance(value, list):
        artifacts: set[str] = set()
        for item in value:
            canonical = canonical_artifact(item)
            if canonical:
                artifacts.add(canonical)
            else:
                artifacts.update(extract_artifacts_from_response(str(item)))
        return artifacts
    return extract_artifacts_from_response(str(value))


def artifacts_from_record(record: dict[str, Any]) -> set[str]:
    artifacts = {artifact for artifact in ARTIFACT_NAMES if artifact in record and is_trueish(record.get(artifact))}
    for key in ("artifacts", "artifact", "y_artifact", "answer_artifact", "ground_truth_artifacts"):
        artifacts.update(parse_artifact_set(record.get(key)))
    return artifacts


def parse_option_set(value: Any, strict: bool = True) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, dict):
        result = {str(key).strip().upper() for key, selected in value.items() if is_trueish(selected)}
    elif isinstance(value, (list, tuple, set)):
        result = set()
        for item in value:
            result.update(parse_option_set(item, strict=False))
    else:
        result = {match.upper() for match in re.findall(r"\b[A-Z]\b", str(value).upper())}
    result = {label for label in result if re.fullmatch(r"[A-Z]", label)}
    if "E" in result and len(result) > 1:
        if strict:
            raise ValueError(f"Invalid option set with E and other labels: {sorted(result)}")
        return {"E"}
    return result


def option_count(record: dict[str, Any], default: int = 5) -> int:
    options = record.get("options") or record.get("choices") or record.get("answers")
    count = default
    if isinstance(options, dict):
        count = max(default, len(options))
    elif isinstance(options, list):
        count = max(default, len(options) + (1 if "none of the options are correct" in str(record.get("question", "")).lower() else 0))
    return count


def answer_field(record: dict[str, Any]) -> Any:
    for key in ("answer", "answers", "gt_answer", "correct_options", "ground_truth", "label", "response"):
        if key in record:
            return record[key]
    return None


def load_answer_records(task_dir: Path) -> list[dict[str, Any]]:
    candidates = [task_dir / "answers.jsonl", task_dir / "answers.json"]
    records: list[dict[str, Any]] = []
    for path in candidates:
        if path.exists():
            records.extend(extract_records(load_json_or_jsonl(path)))
    return records


def question_id(record: dict[str, Any]) -> str:
    return normalize_id(record.get("question_id") or record.get("id") or record.get("qid"))


def sample_id(record: dict[str, Any]) -> str:
    return normalize_id(record.get("sample_id") or record.get("audio_id") or record.get("id"))


def load_tfq_ground_truth(data_root: Path, split: str, modality: str) -> dict[str, dict[str, Any]]:
    questions = load_question_records(data_root, "TFQ", split, modality)
    qids = {question_id(record) for record in questions if question_id(record)}
    records = load_answer_records(data_root / "TFQ" / split) or questions
    gt: dict[str, dict[str, Any]] = {}
    for record in records:
        qid = question_id(record)
        if not qid or (qids and qid not in qids):
            continue
        answer = normalize_tf_answer(answer_field(record))
        if answer is None:
            continue
        gt[qid] = {"question_id": qid, "sample_id": sample_id(record), "answer": answer}
    return gt


def load_mcq_ground_truth(data_root: Path, split: str, modality: str) -> dict[str, dict[str, Any]]:
    questions = load_question_records(data_root, "MCQ", split, modality)
    question_by_id = {question_id(record): record for record in questions if question_id(record)}
    records = load_answer_records(data_root / "MCQ" / split) or questions
    gt: dict[str, dict[str, Any]] = {}
    for record in records:
        qid = question_id(record)
        if not qid or (question_by_id and qid not in question_by_id):
            continue
        qrecord = question_by_id.get(qid, record)
        gt_set = parse_option_set(answer_field(record), strict=False)
        if not gt_set and "none of the options are correct" in str(qrecord.get("question", "")).lower():
            gt_set = {"E"}
        gt[qid] = {
            "question_id": qid,
            "sample_id": sample_id(record) or sample_id(qrecord),
            "answer_set": gt_set,
            "option_count": option_count(qrecord),
        }
    return gt


def find_oeq_answer_path(data_root: Path, split: str, modality: str) -> Path | None:
    candidates = [
        data_root / "OEQ" / split / f"answers_{modality}.csv",
        data_root / "OEQ" / split / "answers_audio.csv",
        data_root / split / f"answers_{modality}.csv",
        data_root / split / "answers_audio.csv",
        data_root / "answers_audio.csv",
        data_root / "OEQ" / split / f"manifest_{modality}.csv",
        data_root / "OEQ" / split / "manifest_audio.csv",
        data_root / split / f"manifest_{modality}.csv",
        data_root / split / "manifest_audio.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def load_oeq_ground_truth(data_root: Path, split: str, modality: str) -> dict[str, dict[str, Any]]:
    path = find_oeq_answer_path(data_root, split, modality)
    if path is None:
        return {}
    gt: dict[str, dict[str, Any]] = {}
    for record in read_csv_records(path):
        sid = sample_id(record)
        if not sid:
            continue
        label = None
        for key in ("label", "authenticity", "ground_truth", "response"):
            if key in record:
                label = normalize_label(record.get(key))
                if label:
                    break
        gt[sid] = {"sample_id": sid, "label": label, "artifacts": artifacts_from_record(record)}
    return gt


def validate_submission_like(submission_dir: Path, strict: bool = True) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    warnings: list[str] = []
    records = {
        key: read_jsonl(submission_dir / filename, strict=strict, warnings=warnings)
        for key, filename in OUTPUT_FILES.items()
    }
    mcq_pattern = re.compile(r"^[A-Z](?:\s*,\s*[A-Z])*$")
    for key, rows in records.items():
        id_field = "question_id" if key in {"tfq", "mcq"} else "sample_id"
        for index, row in enumerate(rows, start=1):
            if id_field not in row:
                issue(f"{OUTPUT_FILES[key]} line {index} missing {id_field}", strict, warnings)
            if "response" not in row or not isinstance(row.get("response"), str) or not row.get("response"):
                issue(f"{OUTPUT_FILES[key]} line {index} has empty or missing response", strict, warnings)
                continue
            response = row["response"]
            if key == "tfq" and response not in {"True", "False"}:
                issue(f"Invalid TFQ response at line {index}: {response}", strict, warnings)
            elif key == "mcq":
                if not mcq_pattern.match(response):
                    issue(f"Invalid MCQ response at line {index}: {response}", strict, warnings)
                    continue
                labels = {match.upper() for match in re.findall(r"\b[A-Z]\b", response.upper())}
                if "E" in labels and len(labels) > 1:
                    issue(f"Invalid MCQ response containing E with other labels at line {index}", strict, warnings)
            elif key == "typeb_oeq" and "Likely Authentic" not in response and "Likely Manipulated" not in response:
                issue(f"Type-B response line {index} does not contain a Likely label", strict, warnings)
    return records, warnings


def records_by_id(records: list[dict[str, Any]], id_field: str) -> dict[str, dict[str, Any]]:
    return {normalize_id(record.get(id_field)): record for record in records if normalize_id(record.get(id_field))}


def score_tfq(pred_records: list[dict[str, Any]], gt_records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    pred_by_qid = records_by_id(pred_records, "question_id")
    correct = 0
    missing_ids: list[str] = []
    for qid, gt in gt_records.items():
        pred = pred_by_qid.get(qid)
        if pred is None:
            missing_ids.append(qid)
            continue
        if pred.get("response") == gt["answer"]:
            correct += 1
    extra_ids = sorted(set(pred_by_qid) - set(gt_records))
    total = len(gt_records)
    return {
        "acc_tfq": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "missing": len(missing_ids),
        "extra": len(extra_ids),
        "missing_question_ids": missing_ids[:50],
        "extra_question_ids": extra_ids[:50],
    }


def score_mcq(pred_records: list[dict[str, Any]], gt_records: dict[str, dict[str, Any]], strict: bool = True) -> dict[str, Any]:
    pred_by_qid = records_by_id(pred_records, "question_id")
    details: list[dict[str, Any]] = []
    total_score = 0.0
    exact = 0
    missing_ids: list[str] = []
    for qid, gt in gt_records.items():
        pred = pred_by_qid.get(qid)
        if pred is None:
            pred_set: set[str] = set()
            missing_ids.append(qid)
        else:
            pred_set = parse_option_set(pred.get("response"), strict=strict)
        gt_set = set(gt["answer_set"])
        m = int(gt.get("option_count") or 5)
        if not gt_set:
            gt_set = {"E"}
        k = len(gt_set)
        reward = len(pred_set & gt_set) / k if k else 0.0
        penalty = len(pred_set - gt_set) / (m - k) if m > k else 0.0
        score = max(0.0, reward - penalty)
        total_score += score
        if pred_set == gt_set:
            exact += 1
        details.append(
            {
                "question_id": qid,
                "pred_set": sorted(pred_set),
                "gt_set": sorted(gt_set),
                "score": score,
            }
        )
    extra_ids = sorted(set(pred_by_qid) - set(gt_records))
    total = len(gt_records)
    return {
        "score_mcq": total_score / total if total else 0.0,
        "total_score": total_score,
        "total": total,
        "exact_match_acc": exact / total if total else 0.0,
        "missing": len(missing_ids),
        "extra": len(extra_ids),
        "missing_question_ids": missing_ids[:50],
        "extra_question_ids": extra_ids[:50],
        "details": details,
    }


def parse_typeb_label(response: str) -> str:
    text = str(response or "")
    if "Likely Manipulated" in text:
        return "manipulated"
    if "Likely Authentic" in text:
        return "authentic"
    first_line = text.splitlines()[0].lower() if text.splitlines() else text.lower()
    if "manipulated" in first_line or "fake" in first_line:
        return "manipulated"
    if "authentic" in first_line or "real" in first_line:
        return "authentic"
    return "unknown"


def normalize_parser_label(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text == "unknown":
        return "unknown"
    return normalize_label(text) or "unknown"


def normalize_parser_artifacts(value: Any) -> list[str]:
    artifacts = parse_artifact_set(value)
    return [artifact for artifact in ARTIFACT_NAMES if artifact in artifacts]


def normalize_parser_result(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {"label": "unknown", "artifacts": []}
    return {
        "label": normalize_parser_label(value.get("label")),
        "artifacts": normalize_parser_artifacts(value.get("artifacts")),
    }


def oeq_parser_cache_key(task_name: str, response: str) -> str:
    payload = json.dumps([task_name, response], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_parser_cache(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None or not path.exists():
        return {}
    cache: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict) or not row.get("key"):
                continue
            row["parsed"] = normalize_parser_result(row.get("parsed"))
            cache[str(row["key"])] = row
    return cache


def save_parser_cache(path: Path | None, cache: dict[str, dict[str, Any]]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for key in sorted(cache):
            handle.write(json.dumps(cache[key], ensure_ascii=False) + "\n")


def load_json_from_model_output(output: str) -> dict[str, Any] | None:
    text = str(output or "").strip()
    if not text:
        return None
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def fallback_parse_oeq(task_name: str, response: str) -> dict[str, Any]:
    label = parse_typeb_label(response) if task_name == "typeb_oeq" else "unknown"
    return {
        "label": label,
        "artifacts": [artifact for artifact in ARTIFACT_NAMES if artifact in extract_artifacts_from_response(response)],
    }


class QwenOEQParser:
    def __init__(
        self,
        model_path: Path,
        cache_path: Path | None,
        batch_size: int,
        max_new_tokens: int,
        device: str,
        dtype: str,
    ) -> None:
        if not model_path:
            raise RuntimeError("--qwen-model-path is required when --oeq-parser qwen is selected.")
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "--oeq-parser qwen requires torch and transformers. Install them before using the Qwen parser."
            ) from exc

        self.torch = torch
        self.batch_size = max(1, int(batch_size))
        self.max_new_tokens = int(max_new_tokens)
        self.cache_path = cache_path
        self.cache = load_parser_cache(cache_path)
        self.fallback_count = 0
        self.invalid_json_count = 0

        requested_device = str(device or "cuda")
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            self.device = "cpu"
        else:
            self.device = requested_device

        torch_dtype = self._resolve_dtype(dtype)
        model_kwargs: dict[str, Any] = {"trust_remote_code": True}
        if torch_dtype is not None:
            model_kwargs["torch_dtype"] = torch_dtype

        model_path_str = str(model_path)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path_str, trust_remote_code=True, padding_side="left")
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model = AutoModelForCausalLM.from_pretrained(model_path_str, **model_kwargs)
            self.model.to(self.device)
            self.model.eval()
        except Exception as exc:
            raise RuntimeError(f"Failed to load Qwen parser model from {model_path_str}: {exc}") from exc

    def _resolve_dtype(self, dtype: str) -> Any:
        normalized = str(dtype or "auto").lower()
        if self.device == "cpu" and normalized in {"float16", "fp16", "bfloat16", "bf16"}:
            normalized = "float32"
        dtype_map = {
            "auto": None,
            "float32": self.torch.float32,
            "fp32": self.torch.float32,
            "float16": self.torch.float16,
            "fp16": self.torch.float16,
            "bfloat16": self.torch.bfloat16,
            "bf16": self.torch.bfloat16,
        }
        if normalized not in dtype_map:
            raise RuntimeError(f"Unsupported --parser-dtype {dtype!r}. Use auto, float32, float16, or bfloat16.")
        return dtype_map[normalized]

    def parse_records(self, task_name: str, records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        parsed_by_sid: dict[str, dict[str, Any]] = {}
        pending: list[tuple[str, str, str]] = []
        for record in records:
            sid = sample_id(record)
            if not sid:
                continue
            response = str(record.get("response", ""))
            key = oeq_parser_cache_key(task_name, response)
            cached = self.cache.get(key)
            if cached is not None:
                parsed_by_sid[sid] = normalize_parser_result(cached.get("parsed"))
            else:
                pending.append((sid, response, key))

        for offset in tqdm(range(0, len(pending), self.batch_size), desc=f"Parsing {task_name}"):
            batch = pending[offset : offset + self.batch_size]
            outputs = self._generate_batch(task_name, [response for _, response, _ in batch])
            for (sid, response, key), output in zip(batch, outputs):
                raw = load_json_from_model_output(output)
                if raw is None:
                    self.invalid_json_count += 1
                    self.fallback_count += 1
                    parsed = fallback_parse_oeq(task_name, response)
                else:
                    parsed = normalize_parser_result(raw)
                self.cache[key] = {
                    "key": key,
                    "task_name": task_name,
                    "response": response,
                    "parsed": parsed,
                }
                parsed_by_sid[sid] = parsed
        return parsed_by_sid

    def _generate_batch(self, task_name: str, responses: list[str]) -> list[str]:
        prompts = [PARSER_PROMPT_TEMPLATE.format(task_name=task_name, response=response) for response in responses]
        try:
            inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(self.device)
            with self.torch.inference_mode():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            generated = output_ids[:, inputs["input_ids"].shape[1] :]
            return self.tokenizer.batch_decode(generated, skip_special_tokens=True)
        except Exception:
            self.fallback_count += len(responses)
            return [json.dumps(fallback_parse_oeq(task_name, response), ensure_ascii=False) for response in responses]

    def save_cache(self) -> None:
        save_parser_cache(self.cache_path, self.cache)


def score_typeb_detection(
    pred_records: list[dict[str, Any]],
    gt_sample_records: dict[str, dict[str, Any]],
    parsed_typeb_by_sid: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    pred_by_sid = records_by_id(pred_records, "sample_id")
    correct = 0
    missing = 0
    unknown = 0
    total = 0
    for sid, gt in gt_sample_records.items():
        gt_label = gt.get("label")
        if gt_label not in {"authentic", "manipulated"}:
            continue
        total += 1
        pred = pred_by_sid.get(sid)
        if pred is None:
            missing += 1
            continue
        parsed = (parsed_typeb_by_sid or {}).get(sid)
        pred_label = normalize_parser_label(parsed.get("label")) if parsed is not None else parse_typeb_label(pred.get("response", ""))
        if pred_label == "unknown":
            unknown += 1
        if pred_label == gt_label:
            correct += 1
    return {
        "acc_det": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "missing": missing,
        "unknown_label": unknown,
    }


def f_score(precision: float, recall: float, beta: float = 0.5) -> float:
    if precision == 0 and recall == 0:
        return 0.0
    beta_sq = beta * beta
    return ((1 + beta_sq) * precision * recall) / ((beta_sq * precision) + recall)


def score_oeq_artifacts(
    pred_records: list[dict[str, Any]],
    gt_sample_records: dict[str, dict[str, Any]],
    task_name: str,
    parsed_oeq_by_sid: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    pred_by_sid = records_by_id(pred_records, "sample_id")
    cover_values: list[float] = []
    chair_values: list[float] = []
    f_values: list[float] = []
    missing = 0
    stats = {
        artifact: {"gt_count": 0, "pred_count": 0, "tp": 0, "fp": 0, "fn": 0}
        for artifact in ARTIFACT_NAMES
    }

    for sid, gt in gt_sample_records.items():
        y_art = set(gt.get("artifacts") or set())
        pred = pred_by_sid.get(sid)
        if pred is None:
            missing += 1
            r_art: set[str] = set()
        else:
            parsed = (parsed_oeq_by_sid or {}).get(sid)
            if parsed is not None:
                r_art = set(normalize_parser_artifacts(parsed.get("artifacts")))
            else:
                r_art = extract_artifacts_from_response(pred.get("response", ""))

        if not y_art and not r_art:
            cover = 1.0
            chair = 0.0
            f_05 = 1.0
        elif not y_art and r_art:
            cover = 0.0
            chair = 1.0
            f_05 = 0.0
        else:
            tp_count = len(r_art & y_art)
            cover = tp_count / max(1, len(y_art))
            chair = 1.0 if not r_art else 1.0 - (tp_count / len(r_art))
            precision = 1.0 - chair
            f_05 = f_score(precision, cover, beta=0.5)
        cover_values.append(cover)
        chair_values.append(chair)
        f_values.append(f_05)

        for artifact in ARTIFACT_NAMES:
            if artifact in y_art:
                stats[artifact]["gt_count"] += 1
            if artifact in r_art:
                stats[artifact]["pred_count"] += 1
            if artifact in y_art and artifact in r_art:
                stats[artifact]["tp"] += 1
            elif artifact in r_art and artifact not in y_art:
                stats[artifact]["fp"] += 1
            elif artifact in y_art and artifact not in r_art:
                stats[artifact]["fn"] += 1

    for values in stats.values():
        tp = values["tp"]
        fp = values["fp"]
        fn = values["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        values["precision"] = precision
        values["recall"] = recall
        values["f1"] = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0

    total = len(gt_sample_records)
    return {
        "task_name": task_name,
        "cover": sum(cover_values) / total if total else 0.0,
        "chair": sum(chair_values) / total if total else 0.0,
        "f_0_5": sum(f_values) / total if total else 0.0,
        "total": total,
        "missing": missing,
        "artifact_stats": stats,
    }


def compute_tcs(acc_tfq: float, score_mcq: float, acc_det: float, f_0_5: float) -> dict[str, float]:
    s_det = 100.0 * acc_det
    s_perc = 100.0 * (0.5 * acc_tfq + 0.5 * score_mcq)
    s_hal = 100.0 * f_0_5
    tcs = 0.4 * s_det + 0.3 * s_hal + 0.3 * s_perc
    return {"S_Det": s_det, "S_Perc": s_perc, "S_Hal": s_hal, "TCS": tcs}


def write_summary(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=r"/root/autodl-tmp/trident")
    parser.add_argument("--submission-dir", type=Path, default="/root/project/audio-deepfake-main/audio-deepfake-main/outputs/qwen2_audio_refactored/public_val_audio_evidence_prompt")
    parser.add_argument("--split", default="public_val")
    parser.add_argument("--modality", default="audio")
    parser.add_argument("--output-json", type=Path, default=r"/root/project/audio-deepfake-main/audio-deepfake-main/outputs/qwen2_audio_refactored/public_val_audio_evidence_prompt_out/score_summary.json")
    parser.add_argument("--oeq-parser", choices=("regex", "qwen"), default="qwen")
    parser.add_argument("--qwen-model-path", type=Path, default="/root/Qwen3.5-4B")
    parser.add_argument("--parser-cache", type=Path, default="/root/project/audio-deepfake-main/audio-deepfake-main/outputs/qwen2_audio_refactored/public_val_audio_evidence_prompt_out/oeq_parser_cache.jsonl")
    parser.add_argument("--parser-batch-size", type=int, default=32)
    parser.add_argument("--parser-max-new-tokens", type=int, default=128)
    parser.add_argument("--parser-device", default="cuda")
    parser.add_argument("--parser-dtype", default="bfloat16")
    parser.add_argument("--strict", default="true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    strict = str_to_bool(args.strict)
    output_json = args.output_json or (args.submission_dir / "score_summary.json")

    submission_records, warnings = validate_submission_like(args.submission_dir, strict=strict)
    parser_fallback_count = 0
    parser_invalid_json_count = 0

    if args.split == "private_test":
        print("private_test has no public ground truth; scoring is unavailable.")
        summary = {
            "split": args.split,
            "modality": args.modality,
            "submission_dir": str(args.submission_dir),
            "scoring_available": False,
            "oeq_parser": args.oeq_parser,
            "qwen_model_path": str(args.qwen_model_path) if args.oeq_parser == "qwen" else None,
            "parser_cache": str(args.parser_cache) if args.oeq_parser == "qwen" else None,
            "parser_fallback_count": parser_fallback_count,
            "parser_invalid_json_count": parser_invalid_json_count,
            "warnings": warnings,
        }
        write_summary(output_json, summary)
        return

    tfq_gt = load_tfq_ground_truth(args.data_root, args.split, args.modality)
    mcq_gt = load_mcq_ground_truth(args.data_root, args.split, args.modality)
    oeq_gt = load_oeq_ground_truth(args.data_root, args.split, args.modality)

    parsed_typea_by_sid: dict[str, dict[str, Any]] | None = None
    parsed_typeb_by_sid: dict[str, dict[str, Any]] | None = None
    qwen_parser: QwenOEQParser | None = None
    if args.oeq_parser == "qwen":
        if args.qwen_model_path is None:
            raise SystemExit("--qwen-model-path is required when --oeq-parser qwen is selected.")
        try:
            qwen_parser = QwenOEQParser(
                model_path=args.qwen_model_path,
                cache_path=args.parser_cache,
                batch_size=args.parser_batch_size,
                max_new_tokens=args.parser_max_new_tokens,
                device=args.parser_device,
                dtype=args.parser_dtype,
            )
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        parsed_typea_by_sid = qwen_parser.parse_records("typea_oeq", submission_records["typea_oeq"])
        parsed_typeb_by_sid = qwen_parser.parse_records("typeb_oeq", submission_records["typeb_oeq"])
        parser_fallback_count = qwen_parser.fallback_count
        parser_invalid_json_count = qwen_parser.invalid_json_count

    tfq = score_tfq(submission_records["tfq"], tfq_gt)
    mcq = score_mcq(submission_records["mcq"], mcq_gt, strict=strict)
    typeb_det = score_typeb_detection(submission_records["typeb_oeq"], oeq_gt, parsed_typeb_by_sid)
    typea_art = score_oeq_artifacts(submission_records["typea_oeq"], oeq_gt, "typea_oeq", parsed_typea_by_sid)
    typeb_art = score_oeq_artifacts(submission_records["typeb_oeq"], oeq_gt, "typeb_oeq", parsed_typeb_by_sid)
    if qwen_parser is not None:
        qwen_parser.save_cache()
    tcs = compute_tcs(tfq["acc_tfq"], mcq["score_mcq"], typeb_det["acc_det"], typea_art["f_0_5"])

    combined_hal = (typea_art["f_0_5"] + typeb_art["f_0_5"]) / 2.0
    summary = {
        "split": args.split,
        "modality": args.modality,
        "submission_dir": str(args.submission_dir),
        "oeq_parser": args.oeq_parser,
        "qwen_model_path": str(args.qwen_model_path) if args.oeq_parser == "qwen" else None,
        "parser_cache": str(args.parser_cache) if args.oeq_parser == "qwen" else None,
        "parser_fallback_count": parser_fallback_count,
        "parser_invalid_json_count": parser_invalid_json_count,
        "tfq": tfq,
        "mcq": mcq,
        "typea_oeq": {
            key: value for key, value in typea_art.items() if key != "artifact_stats"
        },
        "typeb_oeq": {
            **typeb_det,
            "cover": typeb_art["cover"],
            "chair": typeb_art["chair"],
            "f_0_5": typeb_art["f_0_5"],
        },
        "tcs": tcs,
        "analysis_tcs_typea_typeb_hal": {
            "combined_hal_f_0_5": combined_hal,
            "note": "Analysis only; default TCS uses typea_oeq f_0_5 as S_Hal.",
        },
        "artifact_stats": {
            "typea_oeq": typea_art["artifact_stats"],
            "typeb_oeq": typeb_art["artifact_stats"],
        },
        "warnings": warnings,
    }
    write_summary(output_json, summary)

    print(f"TFQ Acc: {tfq['acc_tfq']:.6f} ({tfq['correct']}/{tfq['total']})")
    print(f"MCQ Score: {mcq['score_mcq']:.6f} (exact={mcq['exact_match_acc']:.6f})")
    print(f"Type-B AccDet: {typeb_det['acc_det']:.6f} ({typeb_det['correct']}/{typeb_det['total']})")
    print(
        "Type-A Cover / CHAIR / F0.5: "
        f"{typea_art['cover']:.6f} / {typea_art['chair']:.6f} / {typea_art['f_0_5']:.6f}"
    )
    print(
        "Type-B Cover / CHAIR / F0.5: "
        f"{typeb_art['cover']:.6f} / {typeb_art['chair']:.6f} / {typeb_art['f_0_5']:.6f}"
    )
    print(f"TCS: {tcs['TCS']:.6f}")
    print(f"Score summary: {output_json}")


if __name__ == "__main__":
    main()