"""Runs all tests, 4 processes at once: python3 -m tests.parallel"""
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor

PARTS = 24  # small ones, so that no process ends long after the others


def names(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from names(test)
        else:
            yield test.id()


def run(tests):
    done = subprocess.run([sys.executable, "-m", "unittest", *tests], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(done.stdout, end="", flush=True)
    return done.returncode == 0


def main():
    tests = list(names(unittest.defaultTestLoader.discover(".")))
    with ThreadPoolExecutor(4) as pool:
        passed = list(pool.map(run, [tests[i::PARTS] for i in range(PARTS)]))
    print(f"{len(tests)} tests, {passed.count(False)} of {PARTS} parts failed")
    sys.exit(not all(passed))


if __name__ == "__main__":
    main()
