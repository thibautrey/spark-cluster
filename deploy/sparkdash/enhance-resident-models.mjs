import fs from 'node:fs';

// Overlay the pinned native collector; fail the build if upstream changes its seam.
const target = process.argv[2];
const source = fs.readFileSync(target, 'utf8');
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
  fs.writeFileSync(target, source.replace(anchor, extension + anchor));
}

// Media hosts have no LLM probe. Resident discovery must remain enabled for them.
const monitor = process.argv[3];
if (monitor) {
  const original = fs.readFileSync(monitor, 'utf8');
  const before = '  _residentModelsEnabled(spark = this.spark) {\n    if (!this._llmMonitoringEnabled(spark)) return false;';
  const after = '  _residentModelsEnabled(spark = this.spark) {\n    if (spark?.role === "worker" || spark?.workerNode) return false;';
  if (!original.includes(after)) {
    if (original.split(before).length !== 2) throw new Error('Pinned resident-monitor seam changed');
    fs.writeFileSync(monitor, original.replace(before, after));
  }
}
