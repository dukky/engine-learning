"""Label positions with a UCI engine at a fixed node count -> `.rdpol` shard.

Input is a text file of FENs, one per line.  Two line formats are accepted:

* datagen text from Rustduck:  ``<FEN> | <score_cp white view> | <result>``
  (the FEN before the first `` | `` is used), or
* a plain FEN line.

For each position the engine is asked for ``go nodes N``; the returned best move
becomes the label and the engine's last ``score cp/mate`` (side-to-move view)
is stored as an i16 score for future value/action-value work.

Example:
    python gen_labels.py --engine /path/to/rustduck --nodes 1000 \
        --input pos.txt.gz --out out/labels.rdpol --workers 4
"""

from __future__ import annotations

import argparse
import gzip
import os
import re
import shlex
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import chess

import dataset

_SCORE_RE = re.compile(r"\bscore (cp|mate) (-?\d+)")


def open_text(path: str):
    if path == "-":
        return sys.stdin
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    return open(path, "rt", encoding="utf-8", errors="ignore")


def iter_fens(paths: list[str], limit: int | None = None):
    n = 0
    for path in paths:
        with open_text(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                fen = line.split(" | ", 1)[0].strip() if " | " in line else line
                yield fen
                n += 1
                if limit is not None and n >= limit:
                    return


class UciEngine:
    def __init__(self, cmd: list[str], nodes: int):
        self.nodes = nodes
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._send("uci")
        self._read_until("uciok")
        self._send("isready")
        self._read_until("readyok")

    def _send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _read_until(self, prefix: str) -> str:
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if line == "":
                raise RuntimeError("engine exited unexpectedly")
            if line.startswith(prefix):
                return line.strip()

    def label(self, fen: str) -> tuple[str, int] | None:
        self._send(f"position fen {fen}")
        self._send(f"go nodes {self.nodes}")
        score = 0
        best = None
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if line == "":
                raise RuntimeError("engine exited during search")
            m = _SCORE_RE.search(line)
            if m and line.startswith("info"):
                kind, val = m.group(1), int(m.group(2))
                if kind == "cp":
                    score = max(-30000, min(30000, val))
                else:  # mate distance in moves; encode as a near-mate score
                    score = 30000 if val > 0 else -30000
            if line.startswith("bestmove"):
                parts = line.split()
                best = parts[1] if len(parts) > 1 else None
                break
        if not best or best == "(none)":
            return None
        return best, score

    def close(self) -> None:
        try:
            self._send("quit")
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


_ENGINE: UciEngine | None = None


def _init_worker(cmd: list[str], nodes: int) -> None:
    global _ENGINE
    _ENGINE = UciEngine(cmd, nodes)


def _label_chunk(fens: list[str]) -> tuple[list[bytes], int]:
    global _ENGINE
    assert _ENGINE is not None
    records: list[bytes] = []
    skipped = 0
    for fen in fens:
        try:
            board = chess.Board(fen)
            if not board.is_valid() or board.is_game_over():
                skipped += 1
                continue
            res = _ENGINE.label(fen)
            if res is None:
                skipped += 1
                continue
            move_uci, score = res
            try:
                mv = chess.Move.from_uci(move_uci)
            except ValueError:
                skipped += 1
                continue
            if mv not in board.legal_moves:
                skipped += 1
                continue
            records.append(dataset.encode_record(board, mv, score))
        except Exception:
            skipped += 1
    return records, skipped


def chunks(iterable, size: int):
    chunk: list[str] = []
    for item in iterable:
        chunk.append(item)
        if len(chunk) >= size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", required=True, help="UCI engine command (shell-quoted allowed)")
    ap.add_argument("--nodes", type=int, default=1000, help="go nodes N per position")
    ap.add_argument("--input", nargs="+", required=True, help="FEN/datagen text files (- for stdin, .gz ok)")
    ap.add_argument("--out", required=True, help="output .rdpol shard")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--chunk-size", type=int, default=100)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cmd = shlex.split(args.engine)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    total = 0
    skipped = 0
    with open(args.out, "wb") as out:
        out.write(dataset.MAGIC)
        fens = iter_fens(args.input, args.limit)
        with ProcessPoolExecutor(
            max_workers=max(1, args.workers),
            initializer=_init_worker,
            initargs=(cmd, args.nodes),
        ) as pool:
            for records, sk in pool.map(_label_chunk, chunks(fens, args.chunk_size)):
                for rec in records:
                    out.write(rec)
                    total += 1
                skipped += sk
    print(f"wrote {total} labelled positions to {args.out} (skipped {skipped})")


if __name__ == "__main__":
    main()
