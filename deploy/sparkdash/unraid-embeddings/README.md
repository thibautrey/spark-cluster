# Tower embeddings in Sparkdash

Tower is registered once as a Linux host/head. Its two RTX 3060 Ti GPUs are
reported by the native SSH hardware collector. Do not register each GPU as a
separate physical host or pair Tower with a GB10 worker: both local vLLM ranks
belong to Tower. Sparkdash head/worker labels describe topology; the registered
launcher and controller own the actual runtime lifecycle and GPU allocation.

Install these files in `/root/sparkdash-launchers/qwen3-embedding` on Tower, owned
by root, with executable `start.sh` and `stop.sh`. They are kept in
`/mnt/user/appdata/sparkdash/launchers/qwen3-embedding` and restored at boot from
`/boot/config/go`, because `/root` is on the Unraid ramdisk and sparkDash's
`check_script` refuses any launcher directory outside the SSH user's home.

`start.sh` / `stop.sh` only `docker exec -i spark-cluster-controller python -`
(launcher source on stdin, settings via `SETTINGS_JSON`). Tower has no host Python,
and the controller owns the admin token, so nothing secret reaches the host. Register that directory
as a native Sparkdash LLM launcher on `unraid-tower`, monitoring port 31001.
Sparkdash's SSH identity must be authorized on Tower and its host key verified.

`start.sh` validates the requested pool placement, saves the launch settings,
loads through the existing controller API, and retains the ready runtime.
An identical start is idempotent. `stop.sh` unloads through the same API;
the controller refuses to unload a runtime while it has active request leases.
Credentials are read inside the controller and never copied into launchers.

The model stays `qwen3-embedding-8b`, with 8192-token context, 4096-dimensional
vectors and the same checkpoint. The gateway remains
`http://192.168.1.149:18771/v1`; Multivibe account and alias settings are unchanged.
The private vLLM port remains loopback-only. Other GPU services are preserved.

The deployed profile is now TP=1 on the single remaining RTX 3060 Ti (8 GiB):
the second card was removed from Tower. It keeps eager execution, a 1024-token
scheduling batch and no CPU offload at a 0.8 GPU fraction (6.4 GiB budget,
~6.7 GiB actually resident at idle with the 4-bit weights). Tower controller uses
`SPARK_CLUSTER_MODEL_USABLE_MEMORY_FRACTION=0.9`; 0.85 was the highest fraction the
planner accepted, so 0.8 leaves headroom for Whisper, Wolf and driver memory.
`tensor_parallel: 2` no longer fits: the pool rejects the load with "Requested
parallelism exceeds GPUs assigned to this cluster". Sparkdash uses
`llmHost: 127.0.0.1` to probe the private runtime from its host network namespace.

Changing a busy retained runtime requires a maintenance window: allow active
requests to drain before restarting it. Keep a backup of pool preferences,
dynamic profiles and the previous settings before migration. Restore those
settings through the pool if the new runtime fails. Validate actual embeddings,
GPU placement, Sparkdash telemetry and Multivibe catalog/inference after launch;
an entry in `/models` alone is not a readiness test.
