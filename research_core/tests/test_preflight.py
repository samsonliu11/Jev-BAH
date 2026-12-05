import hashlib
import json
from pathlib import Path

from jev_bah.runtime import preflight


def test_import_parser_extracts_imports(tmp_path):
    path = tmp_path / "m.py"
    path.write_text("import json\nfrom pathlib import Path\n")
    assert preflight._imports(path) == ["json", "pathlib"]


def test_runenv_disables_gpu_and_paid_credentials_by_construction():
    text = (Path(__file__).resolve().parents[1] / "runenv.sh").read_text()
    assert 'CUDA_VISIBLE_DEVICES=""' in text
    assert "API_KEY" in text and "unset" in text
    assert "OMP_NUM_THREADS=1" in text


def test_model_manifest_verification(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    payload = b"frozen-model"
    (model / "weights.bin").write_bytes(payload)
    manifest = {"model": "test", "revision": "frozen", "files": {"weights.bin": hashlib.sha256(payload).hexdigest()}}
    path = model / "manifest.json"
    path.write_text(json.dumps(manifest))
    result = preflight.verify_model_manifest(model, path)
    assert result["files_verified"] == 1 and result["model"] == "test"

