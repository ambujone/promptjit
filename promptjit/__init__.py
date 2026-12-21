"""A JIT for LLM calls: repeated prompts move to a small model of your own while its checked error stays in a limit."""
import os
import sys

# How the user started it, for the commands in messages: from a clone or installed.
COMMAND = "promptjit" if os.path.basename(sys.argv[0]) == "promptjit" else "python3 -m promptjit"
