"""Dependency-free lifecycle checks for the native Sparkdash pool bridge."""
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch


def launcher():
    path = Path(__file__).parents[1] / "deploy/sparkdash/unraid-embeddings/launcher.py"
    spec = importlib.util.spec_from_file_location("unraid_launcher", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_identical_start_reuses_runtime():
    module = launcher()
    settings = json.loads(Path(module.__file__).with_name("settings.json").read_text())
    inventory = {"clusters": [{"models": [{"id": module.MODEL, "loaded": True,
                  "keep_loaded": True, "last_settings": settings}]}]}
    with patch.object(module, "call", return_value=inventory) as call:
        module.main("start")
        assert call.call_count == 1


def test_identical_start_retains_unretained_runtime():
    module = launcher()
    settings = json.loads(Path(module.__file__).with_name("settings.json").read_text())
    inventory = {"clusters": [{"models": [{"id": module.MODEL, "loaded": True,
                  "keep_loaded": False, "last_settings": settings}]}]}
    with patch.object(module, "call", side_effect=[inventory, {}]) as call:
        module.main("start")
        assert call.call_args.args[0] == "PATCH"
        assert call.call_args.args[2] == {"keep_loaded": True}


def test_unavailable_placement_does_not_mutate_preferences():
    module = launcher()
    module.PLAN_ATTEMPTS = 2
    module.PLAN_RETRY_SECONDS = 0
    for plan in [{"compatible": False, "reason": "capacity"},
                 {"compatible": True, "waiting": True, "reason": "busy"}]:
        with patch.object(module, "call", side_effect=[{"clusters": []}] + [plan] * 2) as call:
            try:
                module.main("start")
            except RuntimeError:
                pass
            else:
                raise AssertionError("Unavailable placement must fail before mutation")
        expected = ["GET", "POST"] if not plan["compatible"] else ["GET", "POST", "POST"]
        assert [c.args[0] for c in call.call_args_list] == expected
        assert all(c.args[1] != "/api/v1/pool/load" for c in call.call_args_list)


def test_placement_retries_while_a_stopped_runtime_releases_vram():
    module = launcher()
    module.PLAN_ATTEMPTS = 3
    module.PLAN_RETRY_SECONDS = 0
    plans = [{"compatible": True, "waiting": True, "reason": "busy"},
             {"compatible": True, "waiting": False, "reason": None}]
    inventory = {"clusters": [], "jobs": [{"id": "job-1", "status": "ready"}]}
    calls = [{"clusters": []}, plans[0], plans[1], {}, {"id": "job-1"}, inventory, {}]
    with patch.object(module, "call", side_effect=calls) as call:
        module.main("start")
    methods = [(c.args[0], c.args[1]) for c in call.call_args_list]
    assert methods[1] == ("POST", "/api/v1/pool/node/plan")
    assert methods[2] == ("POST", "/api/v1/pool/node/plan")
    assert ("POST", "/api/v1/pool/load") in methods


def test_stop_uses_pool_unload():
    module = launcher()
    with patch.object(module, "call", return_value={}) as call:
        module.main("stop")
        assert call.call_args.args == ("POST", "/api/v1/pool/unload", {"model_id": module.MODEL})
