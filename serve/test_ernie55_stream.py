"""serve/test_ernie55_stream.py - ERNIE-5.5-Flash's tool calls stream as the model writes them (ErnieRewriter): a
long string argument reaches the client piece by piece before its end tag, the streamed text is the held text however
the deltas split it, the final call is the same, and an answer cut inside a value still gives JSON a client parses.

    python -m unittest serve.test_ernie55_stream

Offline, no GPU.
"""
from __future__ import annotations

import json
import os
import random
import threading
import unittest
from unittest import mock

from serve.frontend import ErnieRewriter, OutputParser, openai_to_messages
from serve.test_ernie55 import ASK, CALL_CLOSE, CALL_OPEN, TOOLS, service

WRITE = {"type": "function", "function": {
    "name": "write_file", "description": "Write a file",
    "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "integer"},
        "opts": {"type": "object"}}, "required": ["path", "content"]}}}
TOOLS2 = TOOLS + [WRITE]
LINE = "def f(a, b):\n    return a < b and \"q\" != 'x'  # \u00fc \u2713 \\ </p> <b>\t\n"
_R = random.Random(3)
_WORDS = ["alpha", "beta", "gamma", "<b>", "</p>", '"q"', "\\", "\u00fc", "\u2713", "\t", "x < y", "it's", "{}", "[1, 2]",
          "</par", "delta", "omega", "#", "\u00e9t\u00e9", "None"]
LINES = [LINE] + ["%03d " % i + " ".join(_R.choice(_WORDS) for _ in range(9)) + "\n" for i in range(60)]
LONG = "".join(LINES)     # (no line repeats: a repeated block would be the server's loop guard's)
HEAD = CALL_OPEN + '\n<invoke name="write_file">\n<parameter name="path">src/a.py</parameter>\n<parameter name="content">'
BLOCK = (HEAD + LONG + '</parameter>\n<parameter name="mode">420</parameter>\n'
         '<parameter name="opts">{"force": true, "tag": "<b>"}</parameter>\n</invoke>\n'
         '<invoke name="get_weather"><parameter name="city">Lyon</parameter></invoke>\n'
         '<invoke name="unknown_tool"><parameter name="n">7</parameter><parameter name="s">x"y</parameter></invoke>\n'
         + CALL_CLOSE)
WANT = [("write_file", {"path": "src/a.py", "content": LONG, "mode": 420, "opts": {"force": True, "tag": "<b>"}}),
        ("get_weather", {"city": "Lyon"}), ("unknown_tool", {"n": "7", "s": 'x"y'})]


def rewrite(text, sizes, stream):
    rw = ErnieRewriter(TOOLS2, stream=stream)
    out, i, k = [], 0, 0
    while i < len(text):
        n = sizes[k % len(sizes)]
        out.append(rw.feed(text[i:i + n]))
        i, k = i + n, k + 1
    return "".join(out) + rw.finish()


def parse(pieces, env=None):
    with mock.patch.dict(os.environ, env or {}):
        p = OutputParser(thinking=False, tools=TOOLS2, stream_tools=True, ernie=True)
    evs = []
    for x in pieces:
        evs += p.feed(x)
    return evs, p


def args_of(evs):
    return "".join(e.text for e in evs if e.kind == "tool_args")


class Rewriter(unittest.TestCase):
    def test_streamed_text_is_the_held_text_however_it_splits(self):
        text = "First the file." + "</ernie:think>" + "Writing it.\n" + BLOCK + "\nDone."
        held = rewrite(text, [len(text)], False)
        self.assertIn('<tool_call>write_file<arg_key>path</arg_key><arg_value>"src/a.py"</arg_value>', held)
        self.assertIn("<arg_key>mode</arg_key><arg_value>420</arg_value>", held)
        self.assertIn('<arg_value>{"force": true, "tag": "\\u003cb>"}</arg_value>', held)
        self.assertIn('<tool_call>unknown_tool<arg_key>n</arg_key><arg_value>"7"</arg_value>', held)
        self.assertNotIn("</p>", held)       # (a value's `<` is \u003c: its text never closes a tag)
        self.assertEqual(rewrite(text, [1], True), held)
        rng = random.Random(7)
        for _ in range(40):
            self.assertEqual(rewrite(text, [rng.randint(1, 12) for _ in range(64)], True), held)

    def test_a_string_value_goes_out_before_its_end_tag(self):
        rw = ErnieRewriter(TOOLS2, stream=True)
        out = rw.feed(HEAD) + rw.feed(LINE)
        self.assertTrue(out.startswith('<tool_call>write_file<arg_key>path</arg_key><arg_value>"src/a.py"</arg_value>'
                                       '<arg_key>content</arg_key><arg_value>"'), out)
        self.assertEqual(json.loads(out[out.rindex('<arg_value>"') + 11:] + '"'), LINE)
        held = ErnieRewriter(TOOLS2, stream=False)
        self.assertEqual(held.feed(HEAD) + held.feed(LINE), "")

    def test_tags_inside_a_value_are_its_text(self):
        val = 'a </invoke> b </tool_call> c </arg_value> d <parameter name="x"> e </parameter'
        text = (CALL_OPEN + '<invoke name="write_file"><parameter name="path">p</parameter><parameter name="content">'
                + val + '</parameter></invoke>' + CALL_CLOSE + "after")
        evs, p = parse(list(text))           # (a character at a time)
        evs += p.finish()
        self.assertEqual(json.loads(args_of(evs)), {"path": "p", "content": val})
        self.assertEqual([e.call.name for e in evs if e.kind == "tool_call"], ["write_file"])
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "after")

    def test_an_invoke_the_block_leaves_open_ends_with_it(self):
        text = CALL_OPEN + '<invoke name="get_weather"><parameter name="city">Lyon</parameter>' + CALL_CLOSE
        self.assertEqual(rewrite(text, [3], True),
                         '<tool_call>get_weather<arg_key>city</arg_key><arg_value>"Lyon"</arg_value></tool_call>')


class Parser(unittest.TestCase):
    def test_arguments_stream_while_the_value_is_written(self):
        evs, p = parse([HEAD] + LINES)
        self.assertEqual([e.call.name for e in evs if e.kind == "tool_start"], ["write_file"])
        self.assertFalse([e for e in evs if e.kind == "tool_call"])
        sofar = args_of(evs)
        self.assertEqual(json.loads(sofar + '"}'), {"path": "src/a.py", "content": LONG})   # (all of it, already)
        rest = BLOCK[len(HEAD) + len(LONG):] + "\nDone."
        more = p.feed(rest) + p.finish()
        calls = [e for e in evs + more if e.kind == "tool_call"]
        self.assertEqual([(e.call.name, e.call.arguments) for e in calls], WANT)
        starts = [e.call.id for e in evs + more if e.kind == "tool_start"]
        self.assertEqual(starts, [e.call.id for e in calls])     # (each call announced, then ended)
        first = "".join(e.text for e in evs + more if e.kind == "tool_args" and e.call.id == starts[0])
        self.assertEqual(json.loads(first), WANT[0][1])

    def test_held_blocks_give_the_same_calls(self):
        text = "Writing it.\n" + BLOCK
        streamed, p = parse([text[i:i + 5] for i in range(0, len(text), 5)])
        streamed += p.finish()
        held, p = parse([text[i:i + 5] for i in range(0, len(text), 5)], {"MAYA_DS4_ERNIE_STREAM_TOOLS": "0"})
        held += p.finish()
        calls = lambda evs: [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
        self.assertEqual(calls(streamed), WANT)
        self.assertEqual(calls(held), WANT)
        n_args = lambda evs: len([e for e in evs if e.kind == "tool_args"])
        self.assertGreater(n_args(streamed), 3 * n_args(held))

    def test_an_answer_cut_inside_a_value(self):
        evs, p = parse([HEAD, "print('a < b')\nx = </para"])
        evs += p.finish()
        self.assertEqual(json.loads(args_of(evs)),
                         {"path": "src/a.py", "content": "print('a < b')\nx = </para"})
        self.assertEqual([e.kind for e in evs if e.kind in ("tool_start", "tool_call")], ["tool_start", "tool_call"])


class Server(unittest.TestCase):
    def test_a_long_call_streams_through_the_server(self):
        svc, _, _ = service(BLOCK)
        msgs, tools, kw = openai_to_messages({"messages": ASK, "tools": TOOLS2, "reasoning_effort": "none"})
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, 8000)
        sampling = {k: kw.get(k) for k in ("_prefill", "_blocked", "_think_resume")}
        evs = [x for kind, x in svc.run(ids, thinking, tools, max_new, sampling, threading.Event()) if kind == "event"]
        calls = [e for e in evs if e.kind == "tool_call"]
        self.assertEqual([(e.call.name, e.call.arguments) for e in calls], WANT)
        first = calls[0].call.id
        pieces = [e for e in evs if e.kind == "tool_args" and e.call.id == first]
        self.assertGreater(len(pieces), 100)                     # (the file went out as it was written)
        self.assertEqual(json.loads("".join(e.text for e in pieces)), WANT[0][1])
        self.assertLess(evs.index(pieces[-2]), evs.index(calls[0]))


if __name__ == "__main__":
    unittest.main()
