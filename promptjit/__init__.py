"""A JIT for LLM calls: repeated prompts move to a small model of your own while its checked error stays in a limit."""
import contextlib
import os
import sys

__version__ = "0.3.10"  # the same as in pyproject.toml

# How the user started it, for the commands in messages: from a clone or installed.
COMMAND = "promptjit" if os.path.basename(sys.argv[0]) == "promptjit" else "python3 -m promptjit"


def say(line):
    """Shows a line. One that cannot be written, such as to a file on a full disk, must not cost the app a call."""
    with contextlib.suppress(OSError):
        print(line, flush=True)
