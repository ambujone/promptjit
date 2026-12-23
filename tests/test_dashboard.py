import contextlib
import http.client
import io
import json
import os
import re
import tempfile
import threading
import unittest
from unittest import mock

from promptjit import demo
from promptjit.proxy import PAGE, LocalServer
from promptjit.store import Store


class Replay(unittest.TestCase):
    """The recorded run of 2026-12-16. The expected numbers are from its own report."""

    @classmethod
    def setUpClass(cls):
        cls.group = demo.play()["groups"][0]

    def test_the_engine_makes_the_recorded_moves_again(self):
        self.assertEqual([(m["call"], m["phase"], m["reason"]) for m in self.group["moves"]], [
            (51, "waiting", "hot after 50 calls"),
            (6124, "shadow", "a new model may try"),
            (7324, "live", "the upper bound of its error is under the limit"),
            (7653, "waiting", "moved back: too many unsure calls"),
            (8152, "shadow", "a new model may try"),
            (9352, "live", "the upper bound of its error is under the limit")])

    def test_the_numbers_at_the_end(self):
        self.assertEqual((self.group["calls"], self.group["local"]), (9624, 453))
        proof, checked = self.group["takeover_proof"], self.group["checked_error"]
        self.assertEqual((proof["calls"], proof["wrong"], round(proof["bound"], 4)), (799, 21, 0.0420))
        self.assertEqual((checked["calls"], checked["wrong"]), (24, 0))

    def test_the_point_of_a_takeover_has_its_proof(self):
        point = next(p for p in self.group["points"] if p["phase"] == "live")
        self.assertEqual((point["call"], point["compared"], point["wrong"], round(point["bound"], 4)), (7324, 1043, 34, 0.0472))

    def test_the_server_shows_the_page_and_says_that_it_is_a_replay(self):
        server = demo.serve(0)
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        try:
            replies = []
            for method, path in (("GET", "/"), ("GET", "/history"), ("POST", "/v1/chat/completions")):
                connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
                connection.request(method, path, "{}" if method == "POST" else None)
                reply = connection.getresponse()
                replies.append((reply.status, reply.read()))
                connection.close()
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual([status for status, _ in replies], [200, 200, 404])
        self.assertIn(b"Watch a tiny AI take over the work.", replies[0][1])
        self.assertIn("a replay of a recorded test from 2026-12-16 and not live", json.loads(replies[1][1])["replay"])


    def test_a_taken_port_gives_a_free_one(self):
        taken, started = demo.serve(0), []
        out, err = io.StringIO(), io.StringIO()
        try:
            with mock.patch.object(LocalServer, "serve_forever", autospec=True, side_effect=started.append), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                demo.main([str(taken.server_port)])
        finally:
            taken.server_close()
            for server in started:
                server.server_close()
        port = started[0].server_port
        self.assertNotEqual(port, taken.server_port)
        self.assertIn(f"port {taken.server_port} cannot be used", err.getvalue())
        self.assertEqual(out.getvalue(),
                         f"Watch a tiny AI take over the work: http://127.0.0.1:{port}\nThis is a replay of a recorded run. Ctrl-C stops it\n")


class Page(unittest.TestCase):
    def test_no_name_in_a_function_hides_a_function_of_the_page(self):
        """A const named words hid words(). The page then stopped at the first move of a prompt and never loaded again."""
        with open(PAGE, encoding="utf-8") as f:
            page = f.read()
        functions = set(re.findall(r"^function (\w+)", page, re.M))
        self.assertIn("words", functions)
        hidden = {name for line in re.findall(r"^ +.*?\b(?:const|let) (.*)", page, re.M) for name in re.findall(r"(?:^|, )(\w+) =", line)}
        self.assertEqual(functions & hidden, set())

    def test_it_tells_a_working_call_without_a_system_prompt_from_no_call(self):
        with open(PAGE, encoding="utf-8") as f:
            page = f.read()
        self.assertLess(page.index("data.ungrouped_calls ?"), page.index("No calls yet."))

    def test_it_loads_nothing_from_elsewhere(self):
        with open(PAGE, encoding="utf-8") as f:
            page = f.read()
        self.assertEqual(set(re.findall(r"https?://[^\"' ]+", re.sub(r'<a [^>]*href="https://[^"]+"', "", page))), {"http://www.w3.org/2000/svg"})
        self.assertNotIn("innerHTML", page)


class Points(unittest.TestCase):
    def test_a_long_history_is_thinned_but_keeps_the_moves(self):
        with tempfile.TemporaryDirectory() as folder:
            store = Store(os.path.join(folder, "state"))
            for i in range(5000):
                store.point("a", dict(call=i, phase="live" if 2001 <= i < 2004 else "waiting"))
                store.point("b", dict(call=-i, phase="cold"))
            points = store.points("a", 100)
            store.close()
        calls = [p["call"] for p in points]
        self.assertLess(len(calls), 110)
        self.assertEqual(calls, sorted(calls))
        self.assertLessEqual({0, 2000, 2001, 2003, 2004, 4999}, set(calls))


if __name__ == "__main__":
    unittest.main()
