"""Offline contracts for exact-commit, private Kaggle submissions."""

import importlib.util
import json
import os
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = PROJECT_ROOT / "kaggle" / "submit_gpu.py"
SPEC = importlib.util.spec_from_file_location("submit_gpu", MODULE_PATH)
submit_gpu = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(submit_gpu)
COMMIT = "0123456789abcdef" * 2 + "01234567"
TARGET = "tooru4777/rna-reactivity-readiness-smoke"


def load_staged_runner(staging, monkeypatch):
    """Load definitions and injected settings, without invoking runner.main()."""
    monkeypatch.setattr(os, "environ", {
        "RNA_RUN_MODE": "final-eval",
        "RNA_REPOSITORY_REF": "a" * 40,
        "RNA_MAX_SEQUENCES": "256",
        "RNA_FROZEN_MANIFEST": "candidate-final-test.json",
    })
    metadata = json.loads((staging / "kernel-metadata.json").read_text(encoding="utf-8"))
    namespace = runpy.run_path(str(staging / metadata["code_file"]), run_name="staged_test")
    return namespace, dict(os.environ)


def test_smoke_staging_reuses_v18_and_overrides_inherited_final_eval(tmp_path, monkeypatch):
    source_runner = MODULE_PATH.with_name("gpu_ablation.py")
    original_source = source_runner.read_bytes()
    submit_gpu.stage_submission(tmp_path, COMMIT)

    namespace, settings = load_staged_runner(tmp_path, monkeypatch)

    assert namespace["REPOSITORY_REF"] == COMMIT
    assert settings["RNA_RUN_MODE"] == "smoke"
    assert settings["RNA_MAX_SEQUENCES"] == "1000"
    assert settings["RNA_EPOCHS"] == "1"
    assert settings["RNA_VALIDATION_SEEDS"].split() == ["42"]
    assert settings["RNA_SPLIT_METHOD"] == "all"
    assert set(settings["RNA_VARIANTS"].split()) == {
        "transformer_seq4", "transformer_vienna_real7",
        "transformer_vienna_shuffled7", "transformer_vienna_zero7",
    }
    frozen = PROJECT_ROOT / settings["RNA_FROZEN_MANIFEST"]
    assert frozen.parent.name == "kaggle-v18-df2d87b"
    manifest = json.loads(frozen.read_text(encoding="utf-8"))
    assert len(manifest["assignments"]) == 1000
    assert manifest["preprocessing"]["sample_seed"] == 42
    assert source_runner.read_bytes() == original_source


@pytest.mark.parametrize("mode, epochs, controls", [
    ("development", "20", 6), ("convergence", "60", 4),
])
def test_existing_development_modes_keep_their_training_contract(
    tmp_path, monkeypatch, mode, epochs, controls,
):
    submit_gpu.stage_submission(tmp_path, COMMIT, mode=mode)
    _, settings = load_staged_runner(tmp_path, monkeypatch)

    assert settings["RNA_RUN_MODE"] == "development"
    assert settings["RNA_MAX_SEQUENCES"] == "1000"
    assert settings["RNA_EPOCHS"] == epochs
    assert settings["RNA_VALIDATION_SEEDS"].split() == ["42", "123", "2026"]
    assert len(settings["RNA_VARIANTS"].split()) == controls
    if mode == "convergence":
        assert settings["RNA_EARLY_STOPPING_PATIENCE"] == "8"
        assert settings["RNA_EARLY_STOPPING_MIN_DELTA"] == "0.0001"
        assert "kaggle-v17-9d904ff" in settings["RNA_FROZEN_MANIFEST"]


def test_target_override_cannot_reuse_previous_numeric_kernel_id(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    metadata = json.loads(MODULE_PATH.with_name("kernel-metadata.json").read_text())
    metadata.update({"id_no": 12345, "is_private": False})
    (source / "kernel-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (source / metadata["code_file"]).write_bytes(MODULE_PATH.with_name("gpu_ablation.py").read_bytes())

    staged = tmp_path / "staged"
    submit_gpu.stage_submission(staged, COMMIT, kernel_id=TARGET, source_directory=source)
    saved = json.loads((staged / "kernel-metadata.json").read_text())

    assert saved["id"] == TARGET
    assert "id_no" not in saved
    assert saved["title"].lower().replace(" ", "-") == TARGET.split("/", 1)[1]
    assert saved["is_private"] is True
    assert saved["enable_gpu"] is True
    assert saved["machine_shape"] == "NvidiaTeslaT4"


def test_main_passes_accelerator_timeout_and_private_target_to_api(monkeypatch):
    observed = {}

    class FakeApi:
        def authenticate(self):
            observed["authenticated"] = True

        def kernels_push(self, folder, *, acc, timeout):
            observed["acc"] = acc
            observed["timeout"] = timeout
            observed["metadata"] = json.loads(
                (Path(folder) / "kernel-metadata.json").read_text()
            )
            return SimpleNamespace(error=None)

    monkeypatch.setattr(submit_gpu, "create_api", FakeApi)
    submit_gpu.main([
        "--commit", COMMIT, "--kernel-id", TARGET, "--timeout", "1200",
    ])

    assert observed["authenticated"] is True
    assert observed["acc"] == "NvidiaTeslaT4"
    assert observed["timeout"] == "1200"
    assert observed["metadata"]["id"] == TARGET
    assert observed["metadata"]["machine_shape"] == observed["acc"]
    assert observed["metadata"]["is_private"] is True


@pytest.mark.parametrize("arguments", [
    ["--commit", "main"],
    ["--commit", COMMIT, "--kernel-id", "https://www.kaggle.com/code/user/test"],
    ["--commit", COMMIT, "--timeout", "0"],
    ["--commit", COMMIT, "--timeout", "-1"],
])
def test_invalid_requests_fail_before_sdk_or_authentication(arguments, monkeypatch):
    def unexpected_api():
        pytest.fail("An invalid request must not import the SDK or authenticate")

    monkeypatch.setattr(submit_gpu, "create_api", unexpected_api)
    with pytest.raises(SystemExit) as error:
        submit_gpu.main(arguments)
    assert error.value.code == 2
