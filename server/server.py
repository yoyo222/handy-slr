"""Websocket server for the Handy web app.

Every message is JSON: ``{"function": name, "args": [...], "kwargs": {...}}``.
Replies echo the function name: ``{"result": ..., "function": name}``, or
``{"error": message}``. See docs/ARCHITECTURE.md for the full protocol.
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator

import websockets

from auth import Accounts, LoginSession
from handy.session import Session

HOST, PORT = "127.0.0.1", 8765
MAX_MESSAGE_BYTES = 10_000_000

log = logging.getLogger("handy")

accounts = Accounts()

# Sessions load MediaPipe, the encoder and the sign database, which takes
# seconds, so they are cached per user and kept across reconnects.
sessions: dict[str, Session] = {}

# The server is single-user and bound to localhost, so "remember me" lives in
# process memory rather than in a token.
remembered_user: str | None = None


def get_session(user: str) -> Session:
    if user not in sessions:
        log.info("creating session for %s", user)
        sessions[user] = Session(user)
    return sessions[user]


async def dispatch(session, message: dict) -> AsyncIterator[str]:
    """Run one request against ``session`` and yield the JSON replies."""
    name = message.get("function")
    if name not in session.functions:
        yield json.dumps({"error": "Function not found"})
        return
    func = session.functions[name]
    args, kwargs = message.get("args", []), message.get("kwargs", {})
    try:
        if name in session.async_functions:
            async for chunk in func(*args, **kwargs):
                yield json.dumps({"result": chunk, "function": name})
        else:
            yield json.dumps({"result": func(*args, **kwargs), "function": name})
    except (TypeError, ValueError, OSError) as e:
        log.warning("%s failed: %s", name, e)
        yield json.dumps({"error": str(e), "function": name})


async def handler(websocket) -> None:
    global remembered_user

    login = LoginSession(accounts)
    session = None
    if remembered_user is not None:
        login.user, login.remember_me = remembered_user, True
        session = get_session(remembered_user)

    # Pushed unprompted: true means a remembered user was restored.
    await websocket.send(json.dumps({"result": session is not None, "function": "onOpen"}))

    try:
        async for raw in websocket:
            try:
                message = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send(json.dumps({"error": "Invalid JSON"}))
                continue
            if not isinstance(message, dict) or "function" not in message:
                await websocket.send(json.dumps({"error": "Invalid message format"}))
                continue

            name = message["function"]
            if name == "logout":
                remembered_user = None
                break
            if name == "onOpen":
                await websocket.send(json.dumps({"result": session is not None, "function": "onOpen"}))
                continue
            if name in login.functions:
                ok = login.functions[name](*message.get("args", []), **message.get("kwargs", {}))
                if ok:
                    session = get_session(login.user)
                    remembered_user = login.user if login.remember_me else None
                await websocket.send(json.dumps({"result": ok, "function": name}))
                continue
            if session is None:
                await websocket.send(json.dumps({"error": "Not authenticated"}))
                continue

            async for reply in dispatch(session, message):
                await websocket.send(reply)
    except websockets.exceptions.ConnectionClosed:
        pass


async def main() -> None:
    async with websockets.serve(handler, HOST, PORT, max_size=MAX_MESSAGE_BYTES):
        await asyncio.Future()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    asyncio.run(main())
