"""Input manifest checks in scripts/utils/source_inputs.py."""

import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.utils import source_inputs  # noqa: E402
from scripts.utils.source_inputs import validate_source_inputs  # noqa: E402

HEADER = "source,path,source_version,acquisition_section,kind,role,sha256\n"


def _manifest(tmp_path: Path, rows: list[tuple[str, str]]) -> Path:
    path = tmp_path / "manifest.csv"
    path.write_text(HEADER + "".join(f"s,{name},v,section,download,data,{sha}\n" for name, sha in rows))
    return path


def test_an_empty_checksum_checks_presence_only(tmp_path):
    (tmp_path / "fixed.csv").write_text("a\n")
    (tmp_path / "stamped.csv").write_text("downloaded at any time\n")
    fixed_sha = hashlib.sha256(b"a\n").hexdigest()
    manifest = _manifest(tmp_path, [("fixed.csv", fixed_sha), ("stamped.csv", "")])
    assert validate_source_inputs(root=tmp_path, manifest_path=manifest) == 2

    (tmp_path / "fixed.csv").write_text("b\n")
    with pytest.raises(ValueError, match="fingerprint differs"):
        validate_source_inputs(root=tmp_path, manifest_path=manifest)

    (tmp_path / "fixed.csv").write_text("a\n")
    (tmp_path / "stamped.csv").unlink()
    with pytest.raises(FileNotFoundError):
        validate_source_inputs(root=tmp_path, manifest_path=manifest)


def test_a_malformed_checksum_is_rejected(tmp_path):
    (tmp_path / "fixed.csv").write_text("a\n")
    with pytest.raises(ValueError, match="Invalid input fingerprint"):
        validate_source_inputs(root=tmp_path, manifest_path=_manifest(tmp_path, [("fixed.csv", "abc")]))


def test_xgboost_is_imported_only_for_the_baselines(monkeypatch):
    imported = []
    monkeypatch.setattr(source_inputs.importlib, "import_module", imported.append)
    source_inputs.check_production_dependencies()
    assert "xgboost" not in imported
    source_inputs.check_production_dependencies(xgboost=True)
    assert imported[-1] == "xgboost"


def test_a_changed_download_can_be_allowed_but_not_a_supplied_file(tmp_path, monkeypatch, capsys):
    (tmp_path / "survey.csv").write_text("revised\n")
    (tmp_path / "crosswalk.csv").write_text("revised\n")
    old = hashlib.sha256(b"a\n").hexdigest()
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(HEADER + f"s,survey.csv,v,section,download,data,{old}\n")
    monkeypatch.setenv(source_inputs.ALLOW_CHANGED_INPUTS, "1")
    assert validate_source_inputs(root=tmp_path, manifest_path=manifest) == 1
    assert "survey.csv differs from the reference version" in capsys.readouterr().err

    manifest.write_text(HEADER + f"s,crosswalk.csv,v,section,supplied,data,{old}\n")
    with pytest.raises(ValueError, match="fingerprint differs"):
        validate_source_inputs(root=tmp_path, manifest_path=manifest)
