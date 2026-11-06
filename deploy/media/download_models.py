"""Download the pinned, public media checkpoints and verify their contents."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download


def download(entry):
    root = Path(os.environ.get("MODEL_ROOT", "/models"))
    target = root / entry["destination"]
    print(json.dumps({"state": "downloading", "file": entry["destination"]}), flush=True)
    source = Path(hf_hub_download(
        entry["repo"], entry["file"], revision=entry["revision"],
        cache_dir=str(root / "hf-cache"), token=False,
    )).resolve()
    if source.stat().st_size != entry["size"]:
        raise RuntimeError(f"Incorrect size: {entry['destination']}")
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != entry["sha256"]:
        raise RuntimeError(f"Incorrect SHA256: {entry['destination']}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        os.link(source, target)
    elif target.stat().st_ino != source.stat().st_ino:
        raise RuntimeError(f"Refusing to replace an existing model: {target}")
    print(json.dumps({"state": "verified", "file": entry["destination"], "bytes": entry["size"]}), flush=True)


if __name__ == "__main__":
    manifest = json.loads(Path(os.environ.get("MODEL_MANIFEST", "/manifest.json")).read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(download, manifest["files"]))
    print(json.dumps({"state": "complete", "files": len(manifest["files"])}), flush=True)
