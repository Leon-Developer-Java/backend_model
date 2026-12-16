import json
from pathlib import Path


CATALOG = json.loads(Path(__file__).with_name("catalog.json").read_text(encoding="utf-8"))
DATASETS = CATALOG["datasets"]
MODELS = CATALOG["models"]
CASES = {case["id"]: case for case in CATALOG["cases"]}
ARCHIVED_MODELS = CATALOG["archived_models"]
ARCHIVED_CASES = CATALOG["archived_cases"]
REPORT_MODELS = MODELS | ARCHIVED_MODELS
CASE_DOMAINS = {key: case["domain"] for key, case in CASES.items()} | ARCHIVED_CASES


def compatible(case, model):
    return (
        case["domain"] == model["domain"]
        and case["channels"] == model["channels"]
        and case["preprocessing"] == model["preprocessing"]
        and case["frames"] >= model["history"]
    )


def validate_window(model_id, case_id, cutoff):
    case, model = CASES[case_id], MODELS[model_id]
    if not compatible(case, model) or not model["history"] <= cutoff <= case["frames"]:
        raise ValueError("个例与模型不兼容，或观测窗口超出范围")
    return case, model
