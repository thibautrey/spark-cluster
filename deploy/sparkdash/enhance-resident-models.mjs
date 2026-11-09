import fs from 'node:fs';

// Overlay the pinned native collector; fail the build if upstream changes its seam.
const target = process.argv[2];
let source = fs.readFileSync(target, 'utf8');

// ── spark-media resident workers (MULTIVIBE-251) ───────────────────────────
const marker = '# spark-media resident workers (MULTIVIBE-251)';
const anchor = "        if 'vllm' not in c.get('Config', {}).get('Image', '').lower():";
const extension = String.raw`        # spark-media resident workers (MULTIVIBE-251)
        config = c.get('Config', {})
        if 'spark-media' in config.get('Image', '').lower():
            probed += 1
            env = dict(item.split('=', 1) for item in config.get('Env', []) if '=' in item)
            token = env.get('MEDIA_API_KEY')
            port = int(env.get('PORT', '18890'))
            if not token or not 0 < port < 65536:
                continue
            name = str(c.get('Name', '')).lstrip('/')[:MAX_LEN]
            addresses = (['127.0.0.1'] if c.get('HostConfig', {}).get('NetworkMode') == 'host'
                else [n.get('IPAddress') for n in c.get('NetworkSettings', {}).get('Networks', {}).values() if n.get('IPAddress')])
            for address in addresses:
                if time.monotonic() - T0 > BUDGET:
                    break
                try:
                    request = urllib.request.Request('http://%s:%s/admin/status' % (address, port),
                        headers={'Authorization': 'Bearer ' + token})
                    with opener.open(request, timeout=1) as response:
                        status = json.loads(response.read(MAX_BODY))
                    for model, worker in status.get('workers', {}).items():
                        if (isinstance(model, str) and model and isinstance(worker, dict)
                            and worker.get('loaded') is True and type(worker.get('pid')) is int
                            and worker['pid'] > 0 and len(models) < MAX_MODELS):
                            models.append({'modelId': model[:MAX_LEN], 'container': name})
                    break
                except Exception:
                    continue
            continue
`;
if (!source.includes(marker)) {
  if (source.split(anchor).length !== 2) throw new Error('Pinned resident-model collector seam changed');
  source = source.replace(anchor, extension + anchor);
}

// ── Voice stack service inventory on Tower ────────────────────────────────
// Sparkdash's existing "runtimes" panel is populated for Mac agents. Reuse the
// same read-only inventory shape for the Docker Compose voice stack so its
// services appear on the Tower page without adding a second frontend build.
const servicesCommandMarker = '# sparkdash voice stack runtimes (voice stack)';
const servicesCommandAnchor = '/** Separates `df` output from the block-device counters in the remote storage command. */';
const servicesCommand = `// sparkdash voice stack service command (voice stack)
const VOICE_SERVICES_MAX = 20;
export const VOICE_SERVICES_CMD = \`python3 - <<'PY'
# sparkdash voice stack runtimes (voice stack)
import json, subprocess
MAX = \${VOICE_SERVICES_MAX}
try:
    ids = subprocess.check_output(['docker', 'ps', '-q', '--filter',
        'label=com.docker.compose.project=codex_voice_stack'], timeout=3, text=True).split()[:MAX]
    containers = json.loads(subprocess.check_output(['docker', 'inspect', *ids], timeout=3, text=True)) if ids else []
except Exception:
    raise SystemExit(1)
out = []
for c in containers:
    try:
        labels = c.get('Config', {}).get('Labels') or {}
        name = str(c.get('Name', '')).lstrip('/')[:200]
        service = str(labels.get('com.docker.compose.service') or name)[:200]
        image = str(c.get('Config', {}).get('Image', ''))[:200]
        state = c.get('State') or {}
        status = str(state.get('Status') or 'unknown')[:40]
        health = (state.get('Health') or {}).get('Status')
        ports = []
        for bindings in (c.get('HostConfig', {}).get('PortBindings') or {}).values():
            for binding in (bindings or []):
                host_port = binding.get('HostPort')
                if host_port and str(host_port).isdigit():
                    ports.append(int(host_port))
        if c.get('HostConfig', {}).get('NetworkMode') == 'host':
            env = dict(item.split('=', 1) for item in (c.get('Config', {}).get('Env') or []) if '=' in item)
            priority = {
                'codex-voice': ('PORT',),
                'speech-tts': ('UVICORN_PORT',),
                'speech-stt': ('UVICORN_PORT',),
                'echomuse-controller': ('API_PORT', 'SERVER_PORT'),
                'wyoming-openai': ('WYOMING_URI',),
            }.get(service, ('PORT', 'UVICORN_PORT', 'API_PORT', 'SERVER_PORT', 'SERVER_TLS_PORT'))
            for key in priority:
                value = env.get(key)
                if key == 'WYOMING_URI' and value:
                    tail = str(value).rsplit(':', 1)[-1]
                    if tail.isdigit():
                        ports.append(int(tail))
                elif value and str(value).isdigit():
                    ports.append(int(value))
        ordered = []
        seen = set()
        for p in ports:
            if 0 < p < 65536 and p not in seen:
                seen.add(p)
                ordered.append(p)
        ports = ordered[:4]
        out.append({
            'name': name,
            'label': service,
            'pid': state.get('Pid') if isinstance(state.get('Pid'), int) else 0,
            'port': ports[0] if ports else None,
            'state': 'serving' if health == 'healthy' else 'running',
            'command': image,
        })
    except Exception:
        continue
print(json.dumps(out))
PY\`;

`;
if (source.includes('class SystemCollector')) {
  if (!source.includes(servicesCommandMarker)) {
    if (source.split(servicesCommandAnchor).length !== 2) throw new Error('Pinned voice-service command seam changed');
    source = source.replace(servicesCommandAnchor, servicesCommand + servicesCommandAnchor);
  }

  const servicesMethodMarker = '// sparkdash voice stack runtimes (voice stack)';
  const servicesMethodAnchor = '  /** Collect GPU metrics (temperature, usage, power, VRAM). */';
  const servicesMethod = String.raw`  // sparkdash voice stack runtimes (voice stack)
  async collectRuntimes() {
    if (this.spark.isLocal || this.spark.platform !== "linux" || this.spark.kind !== "host") return null;
    try {
      const value = JSON.parse(await this._sshExec(this.spark, VOICE_SERVICES_CMD));
      if (!Array.isArray(value)) return null;
      const runtimes = [];
      for (const row of value) {
        const name = typeof row?.name === "string" ? row.name.slice(0, 200) : null;
        const label = typeof row?.label === "string" ? row.label.slice(0, 200) : null;
        if (!name || !label) continue;
        const pid = Number.isInteger(row?.pid) && row.pid > 0 ? row.pid : 0;
        const port = Number.isInteger(row?.port) && row.port > 0 && row.port < 65536 ? row.port : null;
        runtimes.push({
          name,
          label,
          role: "server",
          pid,
          command: typeof row?.command === "string" ? row.command.slice(0, 200) : "",
          port,
          model: label,
          state: row?.state === "serving" ? "serving" : "running",
          detectedBy: "docker",
        });
        if (runtimes.length >= 20) break;
      }
      return { runtimes, unavailable: [], agentOnline: true };
    } catch {
      return null;
    }
  }

`;
  if (!source.includes(servicesMethodMarker)) {
    if (source.split(servicesMethodAnchor).length !== 2) throw new Error('Pinned runtime collector seam changed');
    source = source.replace(servicesMethodAnchor, servicesMethod + servicesMethodAnchor);
  }
}

fs.writeFileSync(target, source);

// Media hosts have no LLM probe. Resident discovery must remain enabled for them.
const monitor = process.argv[3];
if (monitor) {
  let original = fs.readFileSync(monitor, 'utf8');
  const before = '  _residentModelsEnabled(spark = this.spark) {\n    if (!this._llmMonitoringEnabled(spark)) return false;';
  const after = '  _residentModelsEnabled(spark = this.spark) {\n    if (spark?.role === "worker" || spark?.workerNode) return false;';
  if (!original.includes(after)) {
    if (original.split(before).length !== 2) throw new Error('Pinned resident-monitor seam changed');
    original = original.replace(before, after);
  }

  // The same inventory poll now covers Linux Docker hosts as well as Mac agents.
  if (original.includes('class SparkMonitor')) {
    const pollBefore = '    if (this._running && this.collector instanceof MacAgentCollector) {';
    const pollAfter = '    if (this._running && (this.collector instanceof MacAgentCollector || (typeof this.collector.collectRuntimes === "function" && this.spark.kind === "host" && this.spark.platform === "linux"))) {';
    if (!original.includes(pollAfter)) {
      if (original.split(pollBefore).length !== 2) throw new Error('Pinned runtime poll seam changed');
      original = original.replace(pollBefore, pollAfter);
    }

    const errorBefore = `      if (domain === "runtimes" && this._running && this._runGeneration === runGeneration) {
        this._metrics.runtimes = [];
        this._metrics.unavailable = [{ metric: "agent", reason: "mac agent runtimes probe failed" }];
        this._metrics.agentOnline = false;
      }`;
    const errorAfter = `      if (domain === "runtimes" && this._running && this._runGeneration === runGeneration) {
        if (this.collector instanceof MacAgentCollector) {
          this._metrics.runtimes = [];
          this._metrics.unavailable = [{ metric: "agent", reason: "mac agent runtimes probe failed" }];
          this._metrics.agentOnline = false;
        } else {
          this._metrics.runtimes = null;
          this._metrics.unavailable = [];
          this._metrics.agentOnline = null;
        }
      }`;
    if (!original.includes(errorAfter)) {
      if (original.split(errorBefore).length !== 2) throw new Error('Pinned runtime error seam changed');
      original = original.replace(errorBefore, errorAfter);
    }
  }
  fs.writeFileSync(monitor, original);
}
