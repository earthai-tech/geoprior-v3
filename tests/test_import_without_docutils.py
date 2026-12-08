"""Importing geoprior must not need (or pip-install) docutils."""

import subprocess
import sys
import textwrap


def test_import_geoprior_without_docutils():
    code = textwrap.dedent(
        """
        import subprocess, sys
        sys.modules["docutils"] = None  # make import fail

        def _guard(fn):
            def inner(cmd, *a, **k):
                if "pip" in " ".join(map(str, cmd)):
                    raise AssertionError("pip invoked at import")
                return fn(cmd, *a, **k)
            return inner

        for name in ("check_call", "check_output", "run", "call"):
            setattr(subprocess, name, _guard(getattr(subprocess, name)))
        import geoprior  # noqa: F401
        print("ok")
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert "ok" in out.stdout
