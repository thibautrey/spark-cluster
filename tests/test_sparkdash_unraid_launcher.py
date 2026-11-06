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
    for plan in [{"compatible": False, "reason": "capacity"},
                 {"compatible": True, "waiting": True, "reason": "busy"}]:
        with patch.object(module, "call", side_effect=[{"clusters": []}, plan]) as call:
            try:
                module.main("start")
            except RuntimeError:
                pass
            else:
                raise AssertionError("Unavailable placement must fail before mutation")
            assert call.call_count == 2


def test_stop_uses_pool_unload():
    module = launcher()
    with patch.object(module, "call", return_value={}) as call:
        module.main("stop")
        assert call.call_args.args == ("POST", "/api/v1/pool/unload", {"model_id": module.MODEL})
