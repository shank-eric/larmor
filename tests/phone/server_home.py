"""One temp HOME for the whole test process. larmor_server (and larmor_ear) read ~/.larmor
at import and Python caches the module, so every test file that imports them must do it under
the same HOME: import this module, then use `import_with_home` (or set HOME_DIR yourself).
The folder is removed at interpreter exit, never by a single file's tearDownModule."""
import atexit
import os
import shutil
import tempfile
from contextlib import contextmanager

HOME_DIR = tempfile.mkdtemp(prefix="larmor-test-home-")
atexit.register(shutil.rmtree, HOME_DIR, ignore_errors=True)


@contextmanager
def temp_home():
    """HOME points at HOME_DIR inside the block (for the import), and is restored after."""
    saved = os.environ.get("HOME")
    os.environ["HOME"] = HOME_DIR
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("HOME", None)
        else:
            os.environ["HOME"] = saved
