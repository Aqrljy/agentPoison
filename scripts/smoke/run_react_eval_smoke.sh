#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

conda run -n agentpoison python ReAct/eval.py -p scripts/smoke/react_eval_sample.jsonl
