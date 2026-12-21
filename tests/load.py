"""How much time promptjit adds to a call. A made-up big AI on this computer answers after 0.3 seconds, so it costs nothing.

python3 -m tests.load            # whole replies
python3 -m tests.load --stream   # the time to the first piece of a streamed reply

Each takes about a minute and is not part of the unit tests. All calls of one size start at the same moment. Each size runs three
times, straight to the big AI and through promptjit in turns, and the table shows the middle run. The small model is not used.
"""
import asyncio
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

WAIT = 0.3  # seconds until the made-up big AI answers
SIZES = (1, 10, 50, 100, 200)  # calls at once
RUNS = 3
SYSTEM = "You sort messages from bank customers into one intent. " * 20
USAGE = dict(prompt_tokens=300, completion_tokens=5, total_tokens=305)


# The made-up big AI, in a process of its own

async def big_ai(reader, writer):
    try:
        while True:
            head = (await reader.readuntil(b"\r\n\r\n")).lower()
            body = json.loads(await reader.readexactly(int(head.split(b"content-length:")[1].split(b"\r\n")[0])))
            await asyncio.sleep(WAIT)
            if body.get("stream"):
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
                for i, text in enumerate(["card", "_", "lost", ""]):
                    choice = dict(index=0, delta=dict(content=text), finish_reason=None if text else "stop")
                    writer.write(b"data: " + json.dumps(dict(id="b1", model="big", choices=[choice])).encode() + b"\n\n")
                    await writer.drain()
                    await asyncio.sleep(0.02)
                writer.write(b"data: [DONE]\n\n")
                await writer.drain()
                break
            choice = dict(index=0, message=dict(role="assistant", content="card_lost"), finish_reason="stop")
            data = json.dumps(dict(id="b1", object="chat.completion", model="big", choices=[choice], usage=USAGE)).encode()
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(data) + data)
            await writer.drain()
    except (asyncio.IncompleteReadError, ConnectionError):
        pass  # the caller closed the connection
    finally:
        writer.close()


async def serve_big_ai():
    server = await asyncio.start_server(big_ai, "127.0.0.1", 0, backlog=1024)
    print(server.sockets[0].getsockname()[1], flush=True)
    await server.serve_forever()


# The app

async def app(port, calls, stream, seconds, failed):
    """One user of the app, who makes one call after the other and keeps the connection while the server does."""
    reader = writer = None
    for call in calls:
        messages = [dict(role="system", content=SYSTEM), dict(role="user", content=f"I lost my card number {call} on the way to town {call * 7}")]
        body = json.dumps(dict(model="big", messages=messages, stream=stream)).encode()
        started = time.perf_counter()
        try:
            if writer is None:
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\n"
                         b"Content-Length: %d\r\n\r\n" % (port, len(body)) + body)
            head = await reader.readuntil(b"\r\n\r\n")
            if stream:
                data = await reader.readuntil(b"\n\n")
                took = time.perf_counter() - started
                data += await reader.read()
                writer.close()
                writer = None
            else:
                data = await reader.readexactly(int(head.lower().split(b"content-length:")[1].split(b"\r\n")[0]))
                took = time.perf_counter() - started
            if b" 200 " not in head.split(b"\r\n")[0] or (b"[DONE]" if stream else b"card_lost") not in data:
                raise ValueError(head)
            seconds.append(took)
        except (OSError, ValueError, IndexError, EOFError) as e:
            failed.append(repr(e))
            if writer:
                writer.close()
            writer = None
    if writer:
        writer.close()


async def run(port, users, first, stream):
    """(median, 95th percentile, calls a second, failures) of `users` calls at once. first: the number of the first call."""
    each = 8 if users == 1 else 4
    seconds, failed, started = [], [], time.perf_counter()
    await asyncio.gather(*(app(port, range(first + u * each, first + (u + 1) * each), stream, seconds, failed) for u in range(users)))
    whole, seconds = time.perf_counter() - started, sorted(seconds) or [float("nan")]
    return statistics.median(seconds), seconds[int(0.95 * len(seconds))], users * each / whole, failed


def main():
    stream = "--stream" in sys.argv
    with tempfile.TemporaryDirectory() as folder:
        big = subprocess.Popen([sys.executable, "-m", "tests.load", "big-ai"], stdout=subprocess.PIPE, text=True)
        promptjit = None
        try:
            big_port = int(big.stdout.readline())
            path = os.path.join(folder, "config.json")
            with open(path, "w") as f:
                json.dump(dict(port=0, state_dir="state", big_model=dict(base_url=f"http://127.0.0.1:{big_port}/v1", model="big", key_env=None)), f)
            promptjit = subprocess.Popen([sys.executable, "-m", "promptjit", path], stdout=subprocess.PIPE, text=True)
            port = int(promptjit.stdout.readline().split("/v1")[0].rsplit(":", 1)[1])
            measure(big_port, port, stream)
        finally:
            for process in (promptjit, big):
                if process:
                    process.terminate()
                    process.wait(30)


def measure(big_port, port, stream):
    print("Milliseconds to the " + ("first piece of a streamed reply" if stream else "whole reply") + ", the middle one of three runs")
    print("at once   big AI alone   with promptjit   added   added at the slowest 5%   calls a second   failed")
    first = 0
    for users in SIZES:
        direct, through = [], []
        for _ in range(RUNS):
            for to, found in ((big_port, direct), (port, through)):
                found.append(asyncio.run(run(to, users, first, stream)))
                first += 1000
        failed = [f for *_, found in direct + through for f in found]
        (alone, alone_slow, *_), (median, slow, rate, _) = sorted(direct)[RUNS // 2], sorted(through)[RUNS // 2]
        print(f"{users:7} {1000 * alone:14.1f} {1000 * median:16.1f} {1000 * (median - alone):7.1f} {1000 * (slow - alone_slow):25.1f} "
              f"{rate:16.0f} {len(failed):8}", flush=True)
        for f in sorted(set(failed)):
            print("        ", f)


if __name__ == "__main__":
    asyncio.run(serve_big_ai()) if "big-ai" in sys.argv else main()
