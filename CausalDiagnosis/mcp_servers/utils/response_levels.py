"""The levels of the parameter response_format that the servers of this project share: the level a call asks for, the text of a
shorter level as JSON without indentation, and the key that opens a repeated answer. A repeated answer is one whose text an
earlier call of the same tool in the episode returned; the transcript of the episode (transcript.py) holds the hash of every
answer, so a process of a server per call, as the Plan-Execute runner starts, finds it as a long lived one does, and a replay of
the episode, which writes the transcript again in order, writes the same key."""
import json
import os
import threading
from pathlib import Path

from CausalDiagnosis.mcp_servers.utils import transcript

RAW = "raw"  # the level whose answer holds every field, which a reader that takes the answer apart field by field asks for
LEVELS = ("headline", "concise", "detailed", RAW)
DEFAULT_LEVEL = "concise"
UNCHANGED = "unchanged since your call at step {}"


def level_of(response_format):
    """The level a call asks for, the default for an empty string as branch_detail reads it, or None for any other value."""
    level = response_format.strip() or DEFAULT_LEVEL if isinstance(response_format, str) else None
    return level if level in LEVELS else None


def level_error():
    return f"response_format must be one of {', '.join(LEVELS)}"


def text_of(answer, ensure_ascii=True):
    return json.dumps(answer, separators=(",", ":"), ensure_ascii=ensure_ascii)


class _Calls:
    """What first_step has read of the transcript at path under one key of its lines: the bytes of line 0, the byte offset
    after the last complete line it read, the bytes of that line, the number of calls up to it, and the step of the first call
    of each server, tool and hash under the key."""

    def __init__(self, path, key):
        self.path, self.key = path, key
        self.restart()

    def restart(self):
        self.offset, self.head, self.last, self.count, self.first = 0, b"", b"", 0, {}

    def read(self, f):
        """Read the lines that the open file holds after the offset. A file that no longer opens with the line 0 read, or whose
        bytes before the offset no longer end with the last line read, holds the transcript of a new episode in the folder
        (transcript.begin writes it in place), read from its start. Line 0 holds the clock reading of the episode's start and
        the SHA-256 of its released file, so a new episode passes both checks only when it starts at the same clock reading
        with the same released file and its lines up to the offset have the same length and end with the same line; such a
        transcript is still taken for the old one."""
        f.seek(0)
        head = f.read(len(self.head))
        f.seek(self.offset - len(self.last))
        if head != self.head or f.read(len(self.last)) != self.last:
            self.restart()
            f.seek(0)
        data = f.read()
        end = data.rfind(b"\n") + 1  # text after the last line feed belongs to an append in progress
        if end == 0:
            return
        lines = data[:end].splitlines(keepends=True)
        for text in lines:
            line = json.loads(text)
            if line.get("kind") == "call":
                self.count += 1
                self.first.setdefault((line.get("server"), line.get("tool"), line.get(self.key)), self.count)
        if self.offset == 0:
            self.head = lines[0]
        self.offset, self.last = self.offset + end, lines[-1]


# the reading that first_step keeps for each key of the lines, of the last folder read under that key: a server process serves
# the episode of one folder (the diagnostics server the folder of the released file it starts with, main.py, and the task server
# the folder of its state file, StateFileSessions), so one reading per key serves it, and a process that serves episodes one
# after another keeps the memory of one; a caller that alternates folders under one key reads each from its first line again
_READ = {}
_LOCK = threading.Lock()


def first_step(folder, server, tool, text, key="answer_sha256"):
    """The step of the first call of the tool in the transcript of the episode folder whose answer, under key of its line, was
    this text, counting every call of every server of the episode, one step per tool call, or None. Each call reads only the
    lines written since the last call under the same key, when that call read the same folder, so the calls of a long lived
    server read the transcript of the episode once in all."""
    if folder is None:
        return None
    path = Path(folder) / transcript.NAME
    if not path.is_file():
        return None
    place = os.path.abspath(path)
    with _LOCK:
        calls = _READ.get(key)
        if calls is None or calls.path != place:
            calls = _READ[key] = _Calls(place, key)
        with open(path, "rb") as f:
            calls.read(f)
        return calls.first.get((server, tool, transcript.text_sha256(text)))


def marked(answer, step):
    """A repeated answer: the same answer, opened by the key unchanged, so that its text stays one JSON object."""
    return {"unchanged": UNCHANGED.format(step), **answer}


def repeat_marked(folder, server, tool, answer, key="answer_sha256", ensure_ascii=True):
    """A shorter answer as a server returns it: the answer and its text, opened by the key unchanged where an earlier call of the
    tool in the episode returned the same text (first_step), and that text without the key, whose hash the transcript keeps
    under key."""
    text = text_of(answer, ensure_ascii)
    step = first_step(folder, server, tool, text, key)
    if step is None:
        return answer, text, text
    answer = marked(answer, step)
    return answer, text_of(answer, ensure_ascii), text
