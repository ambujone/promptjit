"""Calls to the small model, with tests/fake_frugl.py as the local server."""
import os
import socket
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from promptjit.local import Local, LocalError

HERE = os.path.dirname(os.path.abspath(__file__))


class LocalTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        model = os.path.join(self.folder.name, "model")
        os.mkdir(model)
        self.local = Local(os.path.join(HERE, "fake_frugl.py"), model, [], self.folder.name, 10, [])
        self.local.start()
        end = time.time() + 15
        while self.local.port is None:
            self.assertLess(time.time(), end, self.local.last_line)
            time.sleep(0.01)

    def tearDown(self):
        self.local.stop()
        self.folder.cleanup()

    def ask(self, text, within):
        """(True if the small model answered, the seconds until it answered or turned the call away)"""
        started = time.monotonic()
        try:
            self.local.ask(dict(messages=[dict(role="user", content=text)]), within)
            return True, time.monotonic() - started
        except LocalError:
            return False, time.monotonic() - started


class Waiting(LocalTest):
    def at_once(self, within, calls=8):
        """Calls that take the small model 0.1 s each and start together. Returns the result of each as ask()."""
        start = threading.Barrier(calls)

        def one(_):
            start.wait()
            return self.ask("word tenth", within)
        with ThreadPoolExecutor(calls) as pool:
            return list(pool.map(one, range(calls)))

    def learn(self):
        """The small model's usual time becomes about 0.1 s."""
        for _ in range(3):
            self.assertTrue(self.ask("word tenth", None)[0])

    def test_calls_wait_while_the_small_model_answers_in_time(self):
        self.learn()
        self.assertEqual([small for small, _ in self.at_once(1.5)], [True] * 8)  # the last one gets its answer after about 0.8 s

    def test_a_slow_small_model_leaves_the_calls_to_the_big_model(self):
        self.learn()
        self.assertLessEqual(sum(small for small, _ in self.at_once(0.15)), 2)

    def test_one_call_alone_always_gets_its_turn(self):
        self.assertTrue(self.ask("word", 0.0)[0])  # the big model's time is not known yet
        self.learn()
        self.assertTrue(self.ask("word tenth", 0.01)[0])

    def test_no_call_waits_longer_than_the_big_model(self):
        self.learn()
        slow = threading.Thread(target=self.ask, args=("word slow", None))  # 3 s instead of the usual 0.1 s
        slow.start()
        while not self.local.line:
            time.sleep(0.001)
        results = self.at_once(1.0, 7)
        self.assertEqual([small for small, _ in results], [False] * 7)
        self.assertLessEqual(max(seconds for _, seconds in results), 1.2)
        slow.join()

    def test_with_no_hurry_all_calls_wait(self):
        self.learn()
        self.assertEqual([small for small, _ in self.at_once(None)], [True] * 8)

    def test_a_stop_turns_away_the_calls_that_wait(self):
        self.learn()
        slow = threading.Thread(target=self.ask, args=("word slow", None))
        slow.start()
        while not self.local.line:
            time.sleep(0.001)
        with ThreadPoolExecutor(1) as pool:
            waiting = pool.submit(self.ask, "word", None)
            while len(self.local.line) < 2:
                time.sleep(0.001)
            self.local.stop()
            self.assertFalse(waiting.result(5)[0])
        slow.join()


class Errors(LocalTest):
    def error(self, text):
        with self.assertRaises(LocalError) as raised:
            self.local.ask(dict(messages=[dict(role="user", content=text)]))
        return str(raised.exception)

    def test_an_error_keeps_what_frugl_said(self):
        self.assertEqual(self.error("word too long"), "the local server answered 400: the messages take 300 tokens with the chat "
                                                      "template, and the model reads at most 255")
        self.assertEqual(self.error("word rambles"), "the local server answered 400: " + ("why " * 50))
        self.assertEqual(self.error("word crashes"), "the local server answered 500")

    def test_an_error_on_the_way_says_what_it_was(self):
        self.local.timeout = 0.05
        self.assertEqual(self.error("word tenth"), f"the local server failed: {socket.timeout.__name__}: timed out")  # TimeoutError from 3.10


if __name__ == "__main__":
    unittest.main()
