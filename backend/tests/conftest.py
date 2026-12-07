import os
from pathlib import Path

import h5py
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
# SI_VIEWER_EXAMPLES: another checkout's examples (a worktree has none of its own).
EXAMPLES = Path(os.environ.get("SI_VIEWER_EXAMPLES") or REPO_ROOT / "examples")
# Where example data is looked for, in order.
DATA_DIRS = (EXAMPLES, REPO_ROOT, REPO_ROOT / "data")


def _has_eds_spectrum_image(path: Path) -> bool:
    """A Velox file with a spectrum image (not just images or a lone spectrum)."""
    try:
        with h5py.File(path, "r") as f:
            return len(f.get("Data/SpectrumImage", {})) > 0
    except OSError:
        return False


def _find_example_emd() -> Path | None:
    env = os.environ.get("SI_VIEWER_TEST_EMD")
    if env:
        return Path(env)
    for folder in DATA_DIRS:
        for path in sorted(folder.glob("*.emd")):
            if _has_eds_spectrum_image(path):
                return path
    return None


def _example(name: str) -> Path:
    """``examples/<name>``, or the first file of that name in a folder under it."""
    path = EXAMPLES / name
    if not path.is_file():
        path = next((p for p in sorted(EXAMPLES.glob(f"**/{name}")) if p.is_file()), path)
    if not path.is_file():
        pytest.skip(f"No {name} in examples/")
    return path


@pytest.fixture(scope="session")
def example_emd() -> Path:
    """A Velox .emd with an EDS spectrum image."""
    path = _find_example_emd()
    if path is None or not path.is_file():
        pytest.skip("No example .emd with a spectrum image (set SI_VIEWER_TEST_EMD or put one in examples/)")
    return path


@pytest.fixture(scope="session")
def haadf_emd() -> Path:
    """A Velox .emd holding a HAADF image stack."""
    return _example("0016-20261105_1651_13.0_Mx_HAADF.emd")


@pytest.fixture(scope="session")
def eels_dm4() -> Path:
    """EELS spectrum image, 120 × 120 × 3456 (190 MB)."""
    return _example("STEM SI_EELS Spectrum Image_summed.dm4")


@pytest.fixture(scope="session")
def eels_dm4_ll() -> Path:
    """Dual-EELS low loss, 96 × 415 × 3456 (550 MB): its ZLP is at -3.15 eV."""
    return _example("STEM SI_EELS LL SI_summed.dm4")


@pytest.fixture(scope="session")
def eels_dm4_hl() -> Path:
    """Dual-EELS core loss acquired with ``eels_dm4_ll``, 96 × 415 × 3456 (550 MB)."""
    return _example("STEM SI_EELS HL SI_summed.dm4")


@pytest.fixture(scope="session")
def eels_cuzn() -> Path:
    """EELS spectrum image, 40 × 50 × 162."""
    return _example("CuZn_EELS_mapping_tutorial.hspy")


@pytest.fixture(scope="session")
def eels_linescan() -> Path:
    """EELS line scan (core loss), 40 points × 586 channels."""
    return _example("LSMO_linescan.hspy")


@pytest.fixture(scope="session")
def eels_linescan_low_loss() -> Path:
    """EELS line scan (low loss), 40 points × 1024 channels."""
    return _example("LSMO_linescan_low_loss.hspy")


def propagate(client, dataset_id: str, timeout: float = 120) -> dict:
    """Propagate a change of ``dataset_id`` downstream (redo what is out of
    date) and wait: the job's result ({file, done, failed})."""
    import time

    r = client.post(f"/api/datasets/{dataset_id}/propagate")
    assert r.status_code == 200, r.text
    job, t0 = r.json(), time.time()
    while job["status"] in ("queued", "running"):
        assert time.time() - t0 < timeout, "propagation did not finish"
        time.sleep(0.02)
        job = client.get(f"/api/jobs/{job['id']}").json()
    assert job["status"] == "done", job
    return job["result"]
