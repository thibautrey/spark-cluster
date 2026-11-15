# Sparkdash operator deployment

`build-pinned.sh` builds the reviewed upstream revision (v2.90.0, `24daeb5`) and
applies the small resident-model overlay. The overlay fails the build if either upstream seam
changes; it does not replace the native UI or invent an LLM runtime for media.

The native resident-model rows now include running `spark-media` containers.
Discovery reads their authenticated `/admin/status` and reports only workers
with `loaded: true` and a process PID. Credentials stay on the monitored host;
only model IDs and container names are returned. Existing vLLM discovery is
preserved. Remote Linux hosts can report resident models with LLM monitoring
disabled; distributed workers remain excluded to avoid duplicate reporting.

Linux host nodes also report the running containers of the Docker Compose
project `codex_voice_stack` through the existing runtime inventory. Tower's
voice services (`codex-voice`, TTS, Wyoming, EchoMuse) appear in the
"Model runtimes" panel with their service name, port and Docker health, and as
runtime chips on the Overview card. The probe is read-only and does not start,
stop or change any container.

Master (`gb10-qwen`, retained as a stable configuration ID) is a standalone
media host with `llmMonitoring: false`. The obsolete
`spark-cluster-bridge.service` Qwen bridge is disabled. Its image/video runtime
uses port 18890 and loads FLUX/LTX on demand; model residency disappears from
the UI when the runtime unloads idle weights. The native LLM default port may
remain in configuration but is never probed while LLM monitoring is disabled.

For an overlay-only update against an existing reviewed local base image:

```sh
docker build -f Dockerfile.resident-models -t sparkdash-operator:media-residents .
```

Set `SPARKDASH_IMAGE` in the deployment `.env`, then recreate only `sparkdash`.
Inference containers and the front proxy do not need restarting.

## Upstream realignment

The pin moved from `da20ac5` to v2.90.0 (`24daeb5`). Upstream now ships
`src/shared/mainFilesystem.js`, so the local shim that used to be injected for
`e89f8d1` is gone; the overlay itself was unchanged and still patches the same two
seams (`RESIDENT_MODELS_CMD` in `SystemCollector`, the resident/runtime poll in
`SparkMonitor`). `SPARKDASH_REF=main` follows public main when you want to test an
unreviewed tip; the default remains a reviewed revision.
