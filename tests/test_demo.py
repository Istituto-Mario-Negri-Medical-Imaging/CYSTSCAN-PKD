"""`cystscan demo`: open demo record, md5-checked download, dry run, Dice."""
from __future__ import annotations

import hashlib

import nibabel as nib
import numpy as np
import pytest

from cystscan import demo
from cystscan.cli import main
from cystscan.segmentation import download


class _FakeResponse:
    def __init__(self, payload: bytes):
        self._payload = payload
        self.headers = {"content-length": str(len(payload))}

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size=8192):
        for i in range(0, len(self._payload), chunk_size):
            yield self._payload[i:i + chunk_size]


def _no_network(url):
    raise AssertionError(f"unexpected download: {url}")


@pytest.fixture
def fake_record(monkeypatch):
    """Serve one fake file per demo name; md5 table patched to match."""
    payloads = {name: f"payload {name}".encode() for name in demo.DEMO_FILES}
    md5s = {name: hashlib.md5(p).hexdigest() for name, p in payloads.items()}
    monkeypatch.setattr(demo, "DEMO_FILES", md5s)
    calls = []

    def get(url):
        calls.append(url)
        name = url.split("/files/")[1].split("?")[0]
        return _FakeResponse(payloads[name])

    monkeypatch.setattr(download, "_http_get", get)
    return calls


def test_record_table_matches_published_files():
    assert demo.DEMO_DOI == "10.5281/zenodo.25321173"
    assert set(demo.DEMO_FILES) == {
        "example_1_0000.nii.gz", "example_1_mask.nii.gz",
        "example_2_0000.nii.gz", "example_2_mask.nii.gz",
    }
    assert demo.DEMO_FILES["example_2_0000.nii.gz"] == "a33470aa7d21df7394a0899db9dd2878"
    assert demo.EXPECTED_COUNTS == {"example_1": 164, "example_2": 138}


def test_demo_dry_run(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(download, "_http_get", _no_network)
    workdir = tmp_path / "demo"
    rc = main(["demo", "--dry-run", "--workdir", str(workdir)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "10.5281/zenodo.25321173" in out
    assert "example_1_0000.nii.gz" in out and "example_2_0000.nii.gz" in out
    assert "n20" in out
    assert not workdir.exists()


def test_download_verifies_md5(fake_record, tmp_path):
    paths = demo.download_demo_data(tmp_path)
    assert sorted(p.name for p in paths.values()) == sorted(demo.DEMO_FILES)
    assert len(fake_record) == 4
    assert all("zenodo.org/records/25321173/files/" in u for u in fake_record)
    # second call: files present and valid, nothing downloaded again
    demo.download_demo_data(tmp_path)
    assert len(fake_record) == 4


def test_download_mismatch_deletes_and_raises(fake_record, monkeypatch, tmp_path):
    bad = dict(demo.DEMO_FILES)
    bad["example_1_mask.nii.gz"] = "0" * 32
    monkeypatch.setattr(demo, "DEMO_FILES", bad)
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        demo.download_demo_data(tmp_path)
    assert not (tmp_path / "example_1_mask.nii.gz").exists()


class _HTTPError(Exception):
    def __init__(self, status):
        super().__init__(f"{status} Server Error")
        self.response = type("R", (), {"status_code": status})()


def test_transient_server_error_is_retried(fake_record, monkeypatch, tmp_path):
    real_get = download._http_get
    failed = []

    def flaky(url):
        if url.endswith("example_2_mask.nii.gz?download=1") and not failed:
            failed.append(url)
            raise _HTTPError(504)
        return real_get(url)

    monkeypatch.setattr(download, "_http_get", flaky)
    monkeypatch.setattr(demo, "_sleep", lambda s: None)
    demo.download_demo_data(tmp_path)
    assert failed and (tmp_path / "example_2_mask.nii.gz").is_file()
    assert not list(tmp_path.glob("*.part"))


def test_client_error_is_not_retried(fake_record, monkeypatch, tmp_path):
    calls = []

    def not_found(url):
        calls.append(url)
        raise _HTTPError(404)

    monkeypatch.setattr(download, "_http_get", not_found)
    monkeypatch.setattr(demo, "_sleep", lambda s: None)
    with pytest.raises(_HTTPError):
        demo.download_demo_data(tmp_path)
    assert len(calls) == 1


def test_persistent_server_error_gives_up(fake_record, monkeypatch, tmp_path):
    calls = []

    def down(url):
        calls.append(url)
        raise _HTTPError(503)

    monkeypatch.setattr(download, "_http_get", down)
    monkeypatch.setattr(demo, "_sleep", lambda s: None)
    with pytest.raises(_HTTPError):
        demo.download_demo_data(tmp_path)
    assert len(calls) == demo.DOWNLOAD_ATTEMPTS


def test_present_but_corrupt_file_is_downloaded_again(fake_record, tmp_path):
    (tmp_path / "example_1_mask.nii.gz").write_bytes(b"truncated")
    demo.download_demo_data(tmp_path)
    assert any(u.endswith("example_1_mask.nii.gz?download=1") for u in fake_record)


def _save(arr, path):
    nib.save(nib.Nifti1Image(arr.astype(np.uint8), np.eye(4)), str(path))


def test_cyst_dice(tmp_path):
    ref = np.zeros((10, 10, 10)); ref[2:6, 2:6, 2:6] = 2; ref[0, 0, 0] = 1
    pred = np.zeros((10, 10, 10)); pred[2:6, 2:6, 2:4] = 2
    _save(ref, tmp_path / "ref.nii.gz"); _save(pred, tmp_path / "pred.nii.gz")
    # |A∩B| = 32, |A| = 64, |B| = 32 -> 2*32/96
    assert demo.cyst_dice(tmp_path / "pred.nii.gz", tmp_path / "ref.nii.gz") == pytest.approx(64 / 96)


def test_cyst_dice_both_empty_is_one(tmp_path):
    empty = np.zeros((4, 4, 4))
    _save(empty, tmp_path / "a.nii.gz"); _save(empty, tmp_path / "b.nii.gz")
    assert demo.cyst_dice(tmp_path / "a.nii.gz", tmp_path / "b.nii.gz") == 1.0


def test_count_only_counts_reference_masks(fake_record, monkeypatch, tmp_path, capsys):
    counted = []

    def fake_count(path, params):
        counted.append(path)
        return 164 if "example_1" in str(path) else 138

    monkeypatch.setattr(demo, "detect_cyst_peaks", fake_count)
    monkeypatch.setattr(demo, "_run_segmentation",
                        lambda *a, **k: pytest.fail("count-only must not segment"))
    rc = main(["demo", "--count-only", "--workdir", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert len(counted) == 2
    assert "164" in out and "138" in out
    assert (tmp_path / "demo_results.csv").is_file()
