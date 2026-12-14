"""Length-prefixed messages over a same-user, machine-local Unix socket."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

from rsi_efficiency.api.types import ApiFailure, Failure, PoolError
from rsi_efficiency.common import ROOT, digest

HEADER = struct.Struct("!I")
MAX_FRAME_BYTES = 128 * 1024 * 1024


def address(root: Path = ROOT) -> str:
    # Linux abstract sockets are local to the machine even on a shared checkout.
    return f"\0rsi-api-v1-{os.getuid()}-{digest(str(root.resolve()))[:24]}"


def _frame(message: dict) -> bytes:
    data = json.dumps(message, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > MAX_FRAME_BYTES:
        raise PoolError("Pool message exceeds the local IPC frame limit")
    return HEADER.pack(len(data)) + data


def _size(header: bytes) -> int:
    (size,) = HEADER.unpack(header)
    if not 0 < size <= MAX_FRAME_BYTES:
        raise PoolError("Invalid local pool message size")
    return size


def _decode(data: bytes) -> dict:
    row = json.loads(data)
    if not isinstance(row, dict):
        raise PoolError("Pool messages must be objects")
    return row


def send(sock: socket.socket, message: dict) -> None:
    sock.sendall(_frame(message))


def receive(sock: socket.socket) -> dict:
    def read(size: int) -> bytes:
        data = bytearray()
        while len(data) < size:
            chunk = sock.recv(size - len(data))
            if not chunk:
                raise EOFError("Local API broker closed the connection")
            data.extend(chunk)
        return data

    return _decode(read(_size(read(HEADER.size))))


async def receive_async(reader: asyncio.StreamReader) -> dict:
    header = await reader.readexactly(HEADER.size)
    return _decode(await reader.readexactly(_size(header)))


def write_async(writer: asyncio.StreamWriter, message: dict) -> None:
    writer.write(_frame(message))


async def send_async(writer: asyncio.StreamWriter, message: dict) -> None:
    write_async(writer, message)
    await writer.drain()


def _connect(path: str) -> socket.socket:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(path)
    except OSError:
        sock.close()
        raise
    return sock


def connect(path: str, *, start: bool = False) -> socket.socket:
    try:
        return _connect(path)
    except (FileNotFoundError, ConnectionRefusedError):
        if not start:
            raise PoolError("Local API broker is not running") from None
    folder = ROOT / ".cache/api-pool"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{socket.gethostname()}.log").open("ab") as log:
        subprocess.Popen(
            [sys.executable, "-B", "-m", "rsi_efficiency.api.broker"],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
    cutoff = time.monotonic() + 10
    while time.monotonic() < cutoff:
        try:
            return _connect(path)
        except (FileNotFoundError, ConnectionRefusedError):
            time.sleep(0.04)
    raise PoolError(f"Local API broker could not start; see {folder.relative_to(ROOT)}")


def response(sock: socket.socket) -> dict:
    try:
        row = receive(sock)
    except (OSError, EOFError) as error:
        raise PoolError("Local API broker disconnected") from error
    if "failure" in row:
        raise ApiFailure(Failure.from_wire(row["failure"]))
    if "error" in row:
        raise PoolError(row["error"])
    return row
