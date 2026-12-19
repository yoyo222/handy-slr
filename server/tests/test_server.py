import asyncio
import json

from server import dispatch


class FakeSession:
    def __init__(self):
        self.functions = {"echo": self.echo, "stream": self.stream, "fail": self.fail}
        self.async_functions = {"stream"}

    def echo(self, value):
        return value

    async def stream(self, n):
        for i in range(n):
            yield i

    def fail(self, name):
        raise ValueError(f"Invalid name: {name!r}")


def run(message):
    async def collect():
        return [json.loads(r) async for r in dispatch(FakeSession(), message)]

    return asyncio.run(collect())


def test_sync_call_echoes_function_name():
    assert run({"function": "echo", "args": [3]}) == [{"result": 3, "function": "echo"}]


def test_async_call_streams():
    replies = run({"function": "stream", "kwargs": {"n": 3}})
    assert [r["result"] for r in replies] == [0, 1, 2]


def test_unknown_function():
    assert run({"function": "nope"}) == [{"error": "Function not found"}]


def test_handler_errors_become_error_replies():
    [reply] = run({"function": "fail", "args": ["../x"]})
    assert "Invalid name" in reply["error"]
