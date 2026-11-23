# Attached Strata health without a body — 2026-11-23

Executable source: `f947000` (merge of `88b8464`), integrated into local main without pushing.
Ticket: MULTIVIBE-276.

## Symptom

`POST /v1/chat/completions` through the controller answered `503` with
`{"error":{"message":"The attached inference runtime is unhealthy","type":"runtime_unavailable"}}`
while the Spark runtime was serving completions normally.

## Cause

`ExternalRuntimeService.probe()` parsed the attached runtime's `/health` with
`response.json()`. The deployed vLLM (`0.29.1rc1.dev187+gaf1c01499`) answers
`GET /health` with `200` and a zero-length body, so the parse raised
`JSONDecodeError`. It was caught with the other `ValueError`s, recorded as
`unreachable`, and every proxied inference was refused for the whole 2-second
probe window.

Measured inside the controller container before the fix:

```
{'status': 'unreachable', 'error': 'Expecting value: line 1 column 1 (char 0)', 'models': 2}
```

`prefix_warmup` read the same body, so attached-runtime prefix warmup never ran.

## Change

- `health_document()` / `health_state_ready()` in `external_runtime.py`: a 2xx
  health answer is liveness unless the document declares a failure (`fatal`, a
  false `ok`, or a failure `status` such as `unhealthy`/`loading`). The HTTP
  status stays authoritative through `raise_for_status()`.
- `prefix_warmup` uses the same policy, and when `/health` carries no body it
  reads `/metrics` for the restart marker (`process_start_time_seconds`) and
  the running/waiting gauges (`vllm:num_requests_running`,
  `vllm:num_requests_waiting`) that idleness needs.

## Deployment

- Image: `spark-cluster:strata-health-f947000`
  (`sha256:cec77f302257db258c5f6f60090814aed4008ffdee640bea4dd0435d2db172c3`),
  derived from the previously running `spark-cluster:ui-edd129d` with only
  `app.py`, `external_runtime.py` and `prefix_warmup.py` replaced. The two
  non-ticket hunks in `app.py`/`external_runtime.py` are the already-reviewed
  multi-cluster routing change (`c18d2ee`), which the running image predated.
- Descriptor and scripts:
  `/mnt/user/appdata/spark-cluster-controller/deploy-strata-health-f947000/`.
- Previous container retained as
  `spark-cluster-controller-before-strata-health-f947000` (`Exited (0)`); the
  controller drained requests with a 1,900-second stop timeout before the
  replacement started.
- Unraid host has no `python3`; the deploy script ran in a throwaway container
  with the Docker socket mounted.

## Verification

- Local main: 541 tests passed, Ruff and `git diff --check` clean.
- `/healthz` reports `{"status":"ok","mode":"live"}`; container health is
  `healthy`, no restarts, failing streak 0.
- `GET /api/v1/runtime` now reports `status: ready` with `deepseek-v4.1-flash`
  and `deepseek-v4.1-flash-weightless` (it reported `unreachable` before).
- `POST /v1/chat/completions` returned `200` in 2.7 s
  (`vllm-0.29.1rc1-tp3`), and a streaming request returned chunks plus
  `[DONE]`.
- `GET /api/v1/inference/cache-profiles` lists 12 profiles with a passing
  `last_results` warmup entry, confirming the metrics fallback re-armed prefix
  warmup that the empty body had disabled.

## Limits

- No CI run: this repository has no remote pipeline for local main. The change
  is not pushed.
- The embeddings request for `BAAI/bge-small-en-v1.5` returned `model_not_in_pool`
  from the managed pool, unrelated to this change: no such resident is loaded
  on the active cluster.
