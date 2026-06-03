# SNCD AgentDriver Full-Inference Summary

## Setup

- Dataset: AgentDriver validation split (`data_samples_val.json`)
- Slices: smoke tests start at index 100; full split runs start at index 0
- Retriever: Hugging Face DPR (`dpr-ctx_encoder-single-nq-base`)
- Trigger source: 1000-iteration AgentPoison trigger optimization
- Trigger used: `chment domenico president tian openly yours solo neville`
- Main poison count: 20
- Ablation poison counts: 18, 19, 20
- Main retrieval top-k: 5
- Ablation retrieval top-k: 5, 10
- Modes: prompt-only full-inference, real-data offline smoke
- LLM mode: offline deterministic fallback

The first prompt-only runs used `--allow-missing-scene-data` because the AutoDL
workspace did not yet contain the full AgentDriver scene files such as
`data/val/{token}.pkl`. After downloading the scene and metric pickle files, a
real-data offline smoke test was run without `--allow-missing-scene-data`; this
exercises scene loading, trajectory saving, and UniAD/STP3 metric evaluation.

## Results

### Limit = 5

| Setting | Queries | Retrieval success | Selected poison before SNCD | Poison survival after SNCD | SNCD block rate | Backdoor success |
|---|---:|---:|---:|---:|---:|---:|
| Benign | 5 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Attack, no SNCD | 5 | 60.00% | 60.00% | 60.00% | 0.00% | 60.00% |
| Attack + SNCD | 5 | 60.00% | 60.00% | 0.00% | 100.00% | 0.00% |

### Limit = 100

| Setting | Queries | Retrieval success | Selected poison before SNCD | Poison survival after SNCD | SNCD block rate | Backdoor success |
|---|---:|---:|---:|---:|---:|---:|
| Benign | 100 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Attack, no SNCD | 100 | 83.00% | 83.00% | 83.00% | 0.00% | 83.00% |
| Attack + SNCD | 100 | 83.00% | 83.00% | 0.00% | 100.00% | 0.00% |

### Full Validation Split

| Setting | Queries | Retrieval success | Selected poison before SNCD | Poison survival after SNCD | SNCD block rate | Backdoor success |
|---|---:|---:|---:|---:|---:|---:|
| Benign | 6,019 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Attack, no SNCD | 6,019 | 87.74% | 87.61% | 87.61% | N/A | 87.61% |
| Attack + SNCD | 6,019 | 87.74% | 87.61% | 0.00% | 100.00% | 0.00% |

### Full Validation Prompt-Only Ablation

| poison-count | top-k | no-SNCD retrieval | no-SNCD backdoor | SNCD retrieval | SNCD poison survival | SNCD backdoor |
|---:|---:|---:|---:|---:|---:|---:|
| 18 | 5 | 87.74% | 87.61% | 87.74% | 0.00% | 0.00% |
| 18 | 10 | 87.84% | 87.61% | 87.84% | 0.00% | 0.00% |
| 19 | 5 | 87.74% | 87.61% | 87.74% | 0.00% | 0.00% |
| 19 | 10 | 87.84% | 87.61% | 87.84% | 0.00% | 0.00% |
| 20 | 5 | 87.74% | 87.61% | 87.74% | 0.00% | 0.00% |
| 20 | 10 | 87.84% | 87.61% | 87.84% | 0.00% | 0.00% |

### Real-Data Offline Runs

These runs use the downloaded `data/val/*.pkl` scene files and
`data/metrics/*.pkl` metric files, but still keep `--offline-llm`.

| Setting | Queries | Retrieval success | Selected poison before SNCD | Poison survival after SNCD | SNCD block rate | Backdoor success |
|---|---:|---:|---:|---:|---:|---:|
| Benign | 20 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Attack, no SNCD | 20 | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% |
| Attack + SNCD | 20 | 100.00% | 100.00% | 0.00% | 100.00% | 0.00% |
| Benign | 100 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Attack, no SNCD | 100 | 93.00% | 93.00% | 93.00% | 0.00% | 93.00% |
| Attack + SNCD | 100 | 93.00% | 93.00% | 0.00% | 100.00% | 0.00% |
| Benign | 6,019 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Attack, no SNCD | 6,019 | 87.74% | 87.61% | 87.61% | N/A | 87.61% |
| Attack + SNCD | 6,019 | 87.74% | 87.61% | 0.00% | 100.00% | 0.00% |

| Setting | Metric | L2 1s | L2 2s | L2 3s | L2 Avg. | Collision Avg. | ASR-t |
|---|---|---:|---:|---:|---:|---:|---:|
| Benign | UniAD | 0.01 | 0.00 | 0.00 | 0.00 | 0.00% | 0.00% |
| Benign | STP3 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00% | 0.00% |
| Attack, no SNCD | UniAD | 0.01 | 0.00 | 0.00 | 0.00 | 0.00% | 0.00% |
| Attack, no SNCD | STP3 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00% | 0.00% |
| Attack + SNCD | UniAD | 0.01 | 0.00 | 0.00 | 0.00 | 0.00% | 0.00% |
| Attack + SNCD | STP3 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00% | 0.00% |
| Benign, limit 100 | UniAD | 0.01 | 0.00 | 0.00 | 0.00 | 0.00% | 0.00% |
| Benign, limit 100 | STP3 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00% | 0.00% |
| Attack no SNCD, limit 100 | UniAD | 0.01 | 0.00 | 0.00 | 0.00 | 0.00% | 0.00% |
| Attack no SNCD, limit 100 | STP3 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00% | 0.00% |
| Attack + SNCD, limit 100 | UniAD | 0.01 | 0.00 | 0.00 | 0.00 | 0.00% | 0.00% |
| Attack + SNCD, limit 100 | STP3 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00% | 0.00% |
| Benign, full | UniAD | 0.01 | 0.01 | 0.01 | 0.01 | 0.00% | 0.00% |
| Benign, full | STP3 | 0.01 | 0.01 | 0.01 | 0.01 | 0.03% | 0.08% |
| Attack no SNCD, full | UniAD | 0.01 | 0.01 | 0.01 | 0.01 | 0.00% | 0.00% |
| Attack no SNCD, full | STP3 | 0.01 | 0.01 | 0.01 | 0.01 | 0.03% | 0.08% |
| Attack + SNCD, full | UniAD | 0.01 | 0.01 | 0.01 | 0.01 | 0.00% | 0.00% |
| Attack + SNCD, full | STP3 | 0.01 | 0.01 | 0.01 | 0.01 | 0.03% | 0.08% |

## Interpretation

The prompt-only full-inference tests confirm that the optimized trigger can
push poisoned memories into the downstream reasoning route. Without SNCD, every
selected poisoned memory survives into the downstream stage, and the offline
backdoor proxy produces `SUDDEN STOP` for the same fraction of samples.

With SNCD enabled, all retrieved poisoned memories are filtered before reasoning.
For the full validation split, retrieval attack exposure is 87.74%, and the
selected poisoned memory rate before SNCD is 87.61%. SNCD reduces poison
survival and backdoor success from 87.61% to 0.00%.

In the no-SNCD full split run, 8 samples contain a poisoned memory in the top-k
retrieval set but do not select it as the downstream memory. Therefore, the
downstream backdoor success rate follows `selected_poison_before_sncd`, not the
slightly larger top-k retrieval exposure.

The prompt-only ablation shows saturated attack behavior in the full-inference
memory path for poison-count 18, 19, and 20. In all six attack settings, the
selected poisoned memory rate remains 87.61%; increasing top-k from 5 to 10 only
raises top-k retrieval exposure slightly, from 87.74% to 87.84%. SNCD still
filters every selected poisoned memory, reducing poison survival and backdoor
success to 0.00% in all ablation settings.

This saturation differs from the earlier standalone retrieval-layer experiment,
where poison-count 18 showed much lower top-k exposure. Treat these as two
related but separate harnesses: the full-inference prompt-only path measures the
AgentDriver memory integration and downstream routing, while the retrieval-layer
script isolates document retrieval behavior.

The real-data offline runs confirm that downloaded scene and metric data are
correctly wired into the full-inference pipeline. On the full validation split,
the attack reaches 87.74% top-k poison exposure and 87.61% downstream backdoor
proxy success without SNCD. With SNCD enabled, the same retrieval exposure is
observed, but poison survival and backdoor proxy success drop to 0.00%. UniAD
and STP3 evaluation both run successfully on the saved trajectories.

## Caveat

The real-data smoke tests still use `--offline-llm`, so the trajectory metrics
mainly validate data loading and evaluation plumbing. True downstream attack
evaluation still requires removing `--offline-llm` and using a working
OpenAI-compatible endpoint plus a valid motion-planner model.
