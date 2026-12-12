"""Starting the server on a port."""

import pytest

from si_viewer.app import _bind, main


def test_port_in_use_is_refused(monkeypatch):
    """Not shared with the server already there (as Windows' SO_REUSEADDR does),
    and said before any file is opened."""
    monkeypatch.setattr("si_viewer.app.Session", lambda: pytest.fail("a file was opened first"))
    first = _bind("127.0.0.1", 0)
    try:
        port = first.getsockname()[1]
        with pytest.raises(OSError):
            _bind("127.0.0.1", port)
        with pytest.raises(SystemExit, match=f"Can't use port {port}"):
            main(["--no-browser", "--port", str(port), "large.emd"])
    finally:
        first.close()
    _bind("127.0.0.1", port).close()  # free again
