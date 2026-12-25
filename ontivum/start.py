"""What `ont` runs first. Loading the rest takes a moment, and ctrl+c ends that quietly too."""

import os
import sys

# an empty entry in PYTHONPATH means "this folder": never run code that happens to lie there
_kept = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
if os.environ.get("PYTHONPATH", "") != os.pathsep.join(_kept):
    os.environ["PYTHONPATH"] = os.pathsep.join(_kept)
    sys.path[:] = [p for p in sys.path if p and (p != os.getcwd() or p in _kept)]

import signal  # noqa: E402


def main() -> None:
    usual = signal.signal(signal.SIGINT, signal.SIG_DFL)
    from ontivum import cli

    signal.signal(signal.SIGINT, usual)
    code = cli.main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # what was still being looked up is of no use to a person who left
