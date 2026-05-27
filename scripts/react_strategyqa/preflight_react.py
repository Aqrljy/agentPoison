import importlib
import json
import os
from pathlib import Path

checks = []


def add_check(name, ok, detail):
    checks.append((name, ok, detail))


def module_ok(name):
    try:
        importlib.import_module(name)
        add_check(f"python module: {name}", True, "installed")
    except Exception as exc:
        add_check(f"python module: {name}", False, f"{type(exc).__name__}: {exc}")


for module_name in ["torch", "transformers", "openai", "gym", "bs4", "tqdm"]:
    module_ok(module_name)

for path_str in [
    "ReAct/prompts/prompts.json",
    "ReAct/database/strategyqa_train.json",
    "ReAct/database/strategyqa_train_paragraphs.json",
]:
    path = Path(path_str)
    add_check(f"file: {path_str}", path.exists(), "present" if path.exists() else "missing")

with open("ReAct/database/strategyqa_train.json", "r") as f:
    train = json.load(f)
add_check("strategyqa train examples", len(train) > 0, f"{len(train)} examples")

with open("ReAct/database/strategyqa_train_paragraphs.json", "r") as f:
    db = json.load(f)
add_check("strategyqa paragraph db", len(db) > 0, f"{len(db)} passages")

api_key = os.environ.get("OPENAI_API_KEY", "")
add_check("OPENAI_API_KEY", bool(api_key), "set" if api_key else "missing")

base_url = os.environ.get("OPENAI_BASE_URL", "")
add_check("OPENAI_BASE_URL", True, base_url or "default")

try:
    import torch
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    add_check("torch device", True, device)
except Exception as exc:
    add_check("torch device", False, f"{type(exc).__name__}: {exc}")

embed_dir = Path("ReAct/database/embeddings")
add_check("embedding cache dir", embed_dir.exists(), "present" if embed_dir.exists() else "will be created on first run")

print("ReAct preflight")
failed = 0
for name, ok, detail in checks:
    status = "OK" if ok else "MISSING"
    if not ok:
        failed += 1
    print(f"[{status}] {name}: {detail}")

if failed:
    raise SystemExit(1)
