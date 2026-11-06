const RESIDENT_MODELS_MAX = 50; // models kept
const RESIDENT_MODELS_MAX_CONTAINERS = 20; // vLLM containers probed
const RESIDENT_MODELS_MAX_LEN = 200; // chars per model id / container name
const RESIDENT_MODELS_MAX_BODY = 64 * 1024; // bytes read from /v1/models
const RESIDENT_MODELS_BUDGET_S = 5;
export const RESIDENT_MODELS_CMD = `python3 - <<'PY'
import json, subprocess, time, urllib.request, shlex
T0 = time.monotonic()
MAX_MODELS = ${RESIDENT_MODELS_MAX}
MAX_CONTAINERS = ${RESIDENT_MODELS_MAX_CONTAINERS}
MAX_LEN = ${RESIDENT_MODELS_MAX_LEN}
MAX_BODY = ${RESIDENT_MODELS_MAX_BODY}
BUDGET = ${RESIDENT_MODELS_BUDGET_S}
try:
    ids = subprocess.check_output(['docker', 'ps', '-q'], timeout=2, text=True).split()[:200]
    containers = json.loads(subprocess.check_output(['docker', 'inspect', *ids], timeout=2, text=True)) if ids else []
except Exception:
    raise SystemExit(1)
models = []
probed = 0
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for c in containers:
    if len(models) >= MAX_MODELS or probed >= MAX_CONTAINERS or time.monotonic() - T0 > BUDGET:
        break
    try:
        if 'vllm' not in c.get('Config', {}).get('Image', '').lower():
            continue
        probed += 1
        cmd = c.get('Config', {}).get('Cmd') or []
        try:
            args = shlex.split(' '.join(cmd))
        except ValueError:
            args = list(cmd)
        port = 8000
        for i, arg in enumerate(args):
            if arg == '--port' and i + 1 < len(args):
                port = int(args[i + 1])
            elif arg.startswith('--port='):
                port = int(arg.split('=', 1)[1])
        if not 0 < port < 65536:
            continue
        name = str(c.get('Name', '')).lstrip('/')[:MAX_LEN]
        addresses = [n.get('IPAddress') for n in c.get('NetworkSettings', {}).get('Networks', {}).values() if n.get('IPAddress')]
        for address in addresses:
            if time.monotonic() - T0 > BUDGET:
                break
            try:
                with opener.open('http://%s:%s/v1/models' % (address, port), timeout=1) as r:
                    data = json.loads(r.read(MAX_BODY))
                for model in data.get('data', []):
                    if isinstance(model.get('id'), str) and model['id'] and len(models) < MAX_MODELS:
                        models.append({'modelId': model['id'][:MAX_LEN], 'container': name})
                break
            except Exception:
                continue
    except Exception:
        continue
print(json.dumps(models))
PY`;

