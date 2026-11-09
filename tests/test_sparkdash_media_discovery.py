import contextlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).parents[1]


def patched_collector():
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "collector.js"
        target.write_text((ROOT / "tests/fixtures/sparkdash-resident-pinned.js").read_text())
        command = ["node", str(ROOT / "deploy/sparkdash/enhance-resident-models.mjs"), str(target)]
        subprocess.run(command, check=True, capture_output=True)
        source = target.read_text()
        subprocess.run(command, check=True, capture_output=True)
        assert target.read_text() == source  # Applying twice must not duplicate discovery.
    program = source.split("python3 - <<'PY'\n", 1)[1].split("\nPY`;", 1)[0]
    constants = {key: str(math.prod(int(v.strip()) for v in value.split('*')))
                 for key, value in re.findall(r"const (RESIDENT_MODELS_\w+) = ([\d *]+);", source)}
    return re.sub(r"\$\{(RESIDENT_MODELS_\w+)\}", lambda m: constants[m[1]], program)


def discover(containers, status=None, unavailable=False):
    program = patched_collector()
    calls = []

    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self, limit): return json.dumps(status).encode()[:limit]

    class Opener:
        def open(self, request, timeout):
            calls.append(request)
            if unavailable:
                raise OSError("service unavailable")
            return Response()

    def docker(args, **kwargs):
        return "one\n" if args[1] == "ps" else json.dumps(containers)

    output = io.StringIO()
    with patch("subprocess.check_output", side_effect=docker), \
         patch("urllib.request.build_opener", return_value=Opener()), \
         contextlib.redirect_stdout(output):
        exec(compile(program, "native-collector", "exec"), {})
    assert "test-secret" not in output.getvalue()
    return json.loads(output.getvalue()), calls


def media():
    return {"Name": "/spark-media", "Config": {"Image": "spark-media:reviewed",
            "Env": ["MEDIA_API_KEY=test-secret", "PORT=18890"]},
            "HostConfig": {"NetworkMode": "host"}}


def test_only_loaded_media_workers_with_process_are_reported():
    result, calls = discover([media()], {"workers": {
        "flux": {"loaded": True, "pid": 55},
        "ltx": {"loaded": True, "pid": 199},
        "installed-only": {"loaded": False, "pid": 200},
        "no-process": {"loaded": True, "pid": None}}})
    assert result == [{"modelId": "flux", "container": "spark-media"},
                      {"modelId": "ltx", "container": "spark-media"}]
    assert calls[0].full_url == "http://127.0.0.1:18890/admin/status"
    assert calls[0].get_header("Authorization") == "Bearer test-secret"


def test_unavailable_media_returns_no_claimed_models():
    result, _ = discover([media()], unavailable=True)
    assert result == []


def test_media_without_credentials_is_not_probed():
    container = media()
    container["Config"]["Env"] = []
    result, calls = discover([container], {})
    assert result == [] and calls == []


def test_existing_vllm_discovery_is_preserved():
    container = {"Name": "/embedding", "Config": {"Image": "vllm/vllm-openai:latest", "Cmd": ["--port", "31001"]},
                 "NetworkSettings": {"Networks": {"bridge": {"IPAddress": "172.17.0.4"}}}}
    result, calls = discover([container], {"data": [{"id": "qwen3-embedding-8b"}]})
    assert result == [{"modelId": "qwen3-embedding-8b", "container": "embedding"}]
    assert calls[0] == "http://172.17.0.4:31001/v1/models"


def test_changed_upstream_seam_refuses_to_patch():
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "collector.js"
        target.write_text("unrecognized upstream")
        result = subprocess.run(["node", str(ROOT / "deploy/sparkdash/enhance-resident-models.mjs"), str(target)], capture_output=True)
        assert result.returncode != 0
        assert target.read_text() == "unrecognized upstream"


def test_media_only_host_is_polled_without_enabling_worker_discovery():
    with tempfile.TemporaryDirectory() as directory:
        collector = Path(directory) / "collector.js"
        collector.write_text((ROOT / "tests/fixtures/sparkdash-resident-pinned.js").read_text())
        monitor = Path(directory) / "monitor.mjs"
        monitor.write_text('''export default class Monitor {
  _llmMonitoringEnabled() { return false; }
  _residentModelsEnabled(spark = this.spark) {
    if (!this._llmMonitoringEnabled(spark)) return false;
    if (spark?.isLocal) return false;
    return spark?.platform !== "windows" && spark?.platform !== "darwin";
  }
}''')
        subprocess.run(["node", str(ROOT / "deploy/sparkdash/enhance-resident-models.mjs"),
                        str(collector), str(monitor)], check=True, capture_output=True)
        code = ('import Monitor from ' + json.dumps(monitor.as_uri()) + ';'
                'const m = new Monitor(); console.log(JSON.stringify(['
                'm._residentModelsEnabled({platform:"linux",role:"standalone",llmMonitoring:false}),'
                'm._residentModelsEnabled({platform:"linux",role:"worker"}),'
                'm._residentModelsEnabled({platform:"windows"}),'
                'm._residentModelsEnabled({platform:"linux",isLocal:true})]));')
        result = subprocess.check_output(["node", "--input-type=module", "-e", code], text=True)
        assert json.loads(result) == [True, False, False, False]


def voice_services(containers, unavailable=False):
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "collector.js"
        source = (ROOT / "tests/fixtures/sparkdash-resident-pinned.js").read_text()
        source += "\n/** Separates `df` output from the block-device counters in the remote storage command. */\n"
        source += "class SystemCollector {\n  /** Collect GPU metrics (temperature, usage, power, VRAM). */\n  async collectGpu() {}\n}\n"
        target.write_text(source)
        command = ["node", str(ROOT / "deploy/sparkdash/enhance-resident-models.mjs"), str(target)]
        subprocess.run(command, check=True, capture_output=True)
        patched = target.read_text()
        subprocess.run(command, check=True, capture_output=True)
        assert target.read_text() == patched
    program = re.search(r"export const VOICE_SERVICES_CMD = `python3 - <<'PY'\n(.*?)\nPY`;", patched, re.S).group(1)
    program = re.sub(r"\$\{(VOICE_SERVICES_\w+)\}", lambda m: "20", program)
    calls = []

    def fake(args, **kwargs):
        calls.append(args)
        if unavailable:
            raise OSError("docker unavailable")
        return "a\nb\nc\n" if args[1] == "ps" else json.dumps(containers)

    output = io.StringIO()
    try:
        with patch("subprocess.check_output", side_effect=fake), contextlib.redirect_stdout(output):
            exec(compile(program, "voice-services", "exec"), {})
    except SystemExit:
        pass
    raw = output.getvalue().strip()
    return (json.loads(raw) if raw else []), calls


def test_voice_stack_services_are_discovered_from_compose_project():
    containers = [
        {"Name": "/codex-voice",
         "Config": {"Image": "codex_voice_stack-codex-voice",
                    "Labels": {"com.docker.compose.service": "codex-voice"},
                    "Env": ["PORT=8780", "SERVER_TLS_PORT=8770", "API_PORT=8768"]},
         "HostConfig": {"NetworkMode": "host"},
         "State": {"Status": "running", "Health": {"Status": "healthy"}, "Pid": 123}},
        {"Name": "/codex-voice-tts",
         "Config": {"Image": "speaches",
                    "Labels": {"com.docker.compose.service": "speech-tts"},
                    "Env": ["UVICORN_PORT=8782"]},
         "HostConfig": {"NetworkMode": "host"},
         "State": {"Status": "running", "Health": {"Status": "healthy"}, "Pid": 124}},
        {"Name": "/codex-voice-wyoming",
         "Config": {"Image": "wyoming",
                    "Labels": {"com.docker.compose.service": "wyoming-openai"},
                    "Env": ["WYOMING_URI=tcp://192.168.1.149:10300"]},
         "HostConfig": {"NetworkMode": "host"},
         "State": {"Status": "running", "Pid": 125}},
        {"Name": "/echomuse-controller",
         "Config": {"Image": "echomuse",
                    "Labels": {"com.docker.compose.service": "echomuse-controller"},
                    "Env": ["PORT=8780", "API_PORT=8768", "SERVER_PORT=8767"]},
         "HostConfig": {"NetworkMode": "host"},
         "State": {"Status": "running", "Pid": 126}},
    ]
    result, calls = voice_services(containers)
    assert calls[0][:3] == ["docker", "ps", "-q"]
    assert "label=com.docker.compose.project=codex_voice_stack" in calls[0]
    assert result == [
        {"name": "codex-voice", "label": "codex-voice", "pid": 123, "port": 8780,
         "state": "serving", "command": "codex_voice_stack-codex-voice"},
        {"name": "codex-voice-tts", "label": "speech-tts", "pid": 124, "port": 8782,
         "state": "serving", "command": "speaches"},
        {"name": "codex-voice-wyoming", "label": "wyoming-openai", "pid": 125, "port": 10300,
         "state": "running", "command": "wyoming"},
        {"name": "echomuse-controller", "label": "echomuse-controller", "pid": 126, "port": 8768,
         "state": "running", "command": "echomuse"},
    ]


def test_unavailable_voice_stack_returns_no_services():
    result, _ = voice_services([], unavailable=True)
    assert result == []
