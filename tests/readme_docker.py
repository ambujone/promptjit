"""Runs the Docker steps of the README with the image `promptjit` and a big model on this computer.

python3 -m tests.readme_docker prints them as a shell script. Only the image, the address of the big model and its key differ.
"""
import os
import re

README = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "README.md")


def script(big="http://172.17.0.1:8399/v1"):
    with open(README, encoding="utf-8") as f:
        part = f.read().split("\n## Run it in Docker\n")[1].split("\nThe same image checks old logs")[0]
    steps = "\n".join(re.findall(r"^```\n(.*?)^```$", part, re.M | re.S))
    for old, new in (("ghcr.io/ambujone/promptjit", "promptjit"), ("https://openrouter.ai/api/v1", big), ("BIG_MODEL_API_KEY=...", "BIG_MODEL_API_KEY=made-up"),
                     ("curl http://127.0.0.1:8400/v1", "sleep 5\ncurl -fsS http://127.0.0.1:8400/v1")):
        if steps.count(old) != 1:
            raise SystemExit(f"the README has {old} {steps.count(old)} times in its Docker steps")
        steps = steps.replace(old, new)
    inside = re.search(r"`(docker exec [^`]+)`", part)[1]
    return f"set -e\n{steps}\n{inside}\n"


if __name__ == "__main__":
    print(script())
