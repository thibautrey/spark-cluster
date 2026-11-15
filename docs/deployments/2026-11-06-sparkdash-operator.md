# sparkDash operator UI with Spark Cluster backend — 2026-11-06

The operator surface is split by route behind `sparkcluster.lan`:

- sparkDash owns `/`, `/api/*` except `/api/v1/*`, and `/ws`;
- Spark Cluster retains `/v1/*`, `/api/v1/*`, `/mcp`, `/metrics` and API docs;
- Spark Cluster still owns model downloads, distribution, placement, retention,
  recovery, request accounting and the OpenAI-compatible gateway.

This is intentionally not a claim that sparkDash implements an OpenAI endpoint. It
monitors and starts model runtimes. The runtimes or Spark Cluster supply inference.

## Pinned sparkDash

The deployed source is `MiaAI-Lab/sparkDash` release v2.90.0, commit
`24daeb57390a33b414cec214200625b0a3dcb736`. The earlier pin `da20ac5` and the
interim `e89f8d1` both predate the upstream fix that committed
`src/shared/mainFilesystem.js`; v2.90.0 builds unmodified, so the local shim under
`deploy/sparkdash/patches/` was removed. `SPARKDASH_REF=main` builds whatever the
public main is at that moment; the default stays a reviewed revision.

Build and run from the repository:

```bash
./deploy/sparkdash/build-pinned.sh
cd deploy/sparkdash
docker compose up -d
```

The host paths default to `/mnt/user/appdata/sparkdash`. The persistent `config`
directory holds sparkDash state. The `ssh` directory holds its dedicated remote
collector key and `known_hosts`; it must not reuse Spark Cluster's identity.

## Reverse-proxy switch

The checked-in router listens on host port `18772`. The external proxy host for
`sparkcluster.lan` forwards to it. Spark Cluster remains directly reachable at
`192.168.1.149:18771` for rollback and diagnostics.

Rollback only changes the external proxy upstream back from `18772` to `18771`;
it does not stop inference or modify model state.

## Validation

After deployment, verify:

```bash
curl -fsS http://sparkcluster.lan/api/health
curl -fsS http://sparkcluster.lan/api/v1/clusters
curl -fsS http://sparkcluster.lan/v1/models
curl -fsS http://sparkcluster.lan/mcp -o /dev/null
```

Then send both a JSON and streaming completion through
`http://sparkcluster.lan/v1/chat/completions`. Confirm that `/api/health` reports
sparkDash and `/api/v1/clusters` reports Spark Cluster. Verify the sparkDash UI sees
live GPU and model metrics.

## Live deployment evidence

Deployed on Unraid with these containers:

- `sparkdash`, image `sha256:be1da22ae4427391cff71fe8fd3d505ca1670f1f459cff5d7973b1553f5d577b`;
- `sparkdash-operator-router`, pinned `nginx:1.29.5-alpine`;
- route switch: Nginx Proxy Manager host 1 now forwards to port `18772`;
- NPM rollback snapshot: `/mnt/user/appdata/sparkdash/rollback/npm-20261106T141702Z`.

The dashboard uses a dedicated SSH identity and monitors the existing GB10 Qwen
runtime without restarting it. Live checks proved GPU and vLLM telemetry, 2 backend
clusters, 12 aggregated `/v1/models` entries and MCP initialization. A streamed
completion through `http://sparkcluster.lan/v1/chat/completions` returned HTTP 200,
`OK`, usage data and `[DONE]` in 0.407 seconds.

The old controller dashboard remains at `http://192.168.1.149:18771`. To roll back:

1. restore NPM proxy host 1's database `forward_port` from `18772` to `18771`;
2. restore its generated `1.conf` from the rollback directory;
3. run `nginx -t` and reload Nginx Proxy Manager.

No model container or inference listener is changed by either direction of this
proxy switch.
