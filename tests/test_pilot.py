"""The config of docs/pilot.md does what the page says."""
import json
import os
import re

from .test_proxy import SYSTEM, ProxyTest

ADMIN, APP = "admin-key-0123456789", "app-key-0123456789"


class Pilot(ProxyTest):
    def config(self):
        with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "pilot.md"), encoding="utf-8") as f:
            page = json.loads(re.search(r"```json\n(.*?)```", f.read(), re.S)[1])
        with open(os.path.join(self.folder.name, "teams.txt"), "w") as f:
            f.write(f"ops {ADMIN} admin\nshop {APP}\n")
        page["groups"][0]["match"] = "Sort the"
        del page["big_model"]  # the one of the test
        return page

    def chat(self, system, text, **more):
        messages = [dict(role="system", content=system), dict(role="user", content=text)]
        return self.http("POST", "/v1/chat/completions", json.dumps(dict(model="auto", messages=messages, **more)))

    def test_only_the_calls_of_the_pilot_are_kept(self):
        self.key = APP
        self.start(wait=False, **self.config())
        self.assertEqual(self.chat(SYSTEM, "kept words")[0], 200)
        self.assertEqual(self.chat("Another prompt about secretplans.", "xyzzy one")[0], 200)
        self.assertEqual(self.chat(SYSTEM, "xyzzy two", tools=[dict(type="function", function=dict(name="f"))])[0], 200)
        self.assertEqual(len(self.big.seen), 3)
        status = self.status()
        self.assertEqual(([g["name"] for g in status["groups"]], status["private_calls"], status["ungrouped_calls"]), (["pilot"], 1, 1))
        for route in ("/approve", "/train", "/rollback"):
            self.assertEqual(self.http("POST", route, b'{"group": "pilot"}')[0], 403, route)
        for route in ("/status", "/history", "/metrics", "/models"):
            self.assertNotRegex(self.http("GET", route)[2], b"kept words|Sort the|secretplans|xyzzy", route)
        self.key = ADMIN
        self.assertEqual(self.http("POST", "/rollback", b'{"group": "pilot", "to": "big"}')[0], 200)
        self.stop()
        state = os.path.join(self.folder.name, "state")
        self.assertEqual(os.stat(state).st_mode & 0o777, 0o700)
        found = b""
        for root, _, names in os.walk(state):
            for name in names:
                with open(os.path.join(root, name), "rb") as f:
                    found += f.read()
        self.assertIn(b"kept words", found)
        self.assertNotRegex(found, b"secretplans|xyzzy")
        self.assertEqual([line["team"] for line in self.audit() if line["event"] == "refused"], ["shop"] * 3)
