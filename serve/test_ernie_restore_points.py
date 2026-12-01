"""(local) ernie_restore_points: ERNIE-5.5's restore points from a prompt's ids - no GPU, no engine."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import server  # noqa: E402

S, U, T, Y, A, NL, END, MASK = 7, 4244, 18283, 18492, 106298, 1401, 8, 9
ROLES = {"user": U, "tool": T, "system": Y, "assistant": A}


def turn(role, n):
    return [S, role, NL] + [1000 + (i % 50) for i in range(n)] + [END, NL]


class ErnieRestorePoints(unittest.TestCase):
    def pts(self, ids, **kw):
        return server.ernie_restore_points(ids, S, ROLES, **{"tail": 512, "least": 1024, **kw})

    def test_shared_last_and_prev(self):
        ids = [MASK] + turn(Y, 2000)
        first = len(ids)
        ids += turn(U, 1500)
        prev = len(ids)
        ids += turn(A, 600)
        last = len(ids)
        ids += turn(U, 300) + [S, A, NL]
        p = self.pts(ids)
        self.assertEqual(p["shared"], first)
        self.assertEqual(p["marks"], [prev, last])
        self.assertNotIn("tail", p)          # (the last turn is shorter than the tail)

    def test_tool_turn_and_tail(self):
        ids = [MASK] + turn(Y, 1500)
        first = len(ids)
        ids += turn(U, 200)
        prev = len(ids)
        ids += turn(A, 100)
        ids += turn(T, 3000) + [S, A, NL]
        p = self.pts(ids)
        self.assertEqual(p["shared"], first)
        self.assertEqual(p["marks"], [prev])   # (the tool turn's start is < RESTORE_NEAR past the short answer's)
        self.assertEqual(p["tail"], len(ids) - 512)

    def test_short_start_left_out(self):
        ids = [MASK] + turn(Y, 100) + turn(U, 100) + [S, A, NL]
        self.assertEqual(self.pts(ids), {})

    def test_text_never_a_turn(self):
        ids = [MASK] + turn(Y, 2000) + [U, A, T] * 10 + turn(U, 50) + [S, A, NL]
        p = self.pts(ids)
        self.assertEqual(p.get("shared"), 2006 + 30)

    def test_no_prev(self):
        ids = [MASK] + turn(Y, 2000) + turn(U, 1500) + turn(A, 600) + turn(U, 300) + [S, A, NL]
        self.assertEqual(len(self.pts(ids, prev=False)["marks"]), 1)


if __name__ == "__main__":
    unittest.main()
