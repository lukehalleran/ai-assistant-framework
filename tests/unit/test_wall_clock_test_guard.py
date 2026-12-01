"""Repo-wide guard (2026-10-15): tests must not build "now minus a few minutes"
timestamps without saying why a midnight crossing cannot change the outcome.

Incident: ``test_read_time_markers_formatter_strip`` went red on master CI at
00:00 UTC because ``datetime.now() - timedelta(minutes=5)`` is *yesterday* for
the first five minutes of every day, and the formatter treats a date change as
a session boundary. The same shape in ``test_gatherer_memory_user_stated_ranking`` and
``test_gatherer_memory_user_stated_candidates`` flipped a same-session ranking assertion. The
audit (docs: lane CLOCK handoff) found every other hit compared an elapsed
duration only.

Rule: a line of the shape ``datetime.now() - timedelta(minutes|seconds=...)``
(or ``utcnow()``) in a test must carry ``# clock-safe: <reason>`` on that line
-- the reason states why a date/session boundary cannot change the assertion.
If the code under test DOES treat a date change differently, do not mark it:
pin the clock the deployed code reads (monkeypatch the module's ``datetime``
name, or pass ``now=``) and build the timestamps from the same instant.
Ceiling 0. class: wall-clock-dependent test (candidate; see lane CLOCK handoff).
Violations report path and line only.

Extended 2026-10-23 (lane TIME, BC-94 residue): the same mark is required on
``datetime.now() - timedelta(... hours=N ...)`` (or ``utcnow()``) and on
``time.time() - <number>``. Audit: every such fixture was run with the clock
forced to seven instants (00:00:30, 03:00, 06:00, 12:00, 18:00, 23:30, 23:59:50;
the run starting at 23:59:50 crossed midnight); one file was at risk (the STM
probe-window test, fixed by pinning the clock the deployed session helper reads)
and the 75 marked lines compare elapsed time only.

Extended 2026-11-30 (BC-94, third incident): master CI went red at 00:49 UTC on
2026-12-01 because ``test_token_manager_probe_visibility`` bound the wall clock to a
variable first (``now = datetime.now()`` ... ``now - timedelta(minutes=70)``), the one
shape the line patterns above cannot see. The second detector below reads the syntax
tree: a name assigned from ``datetime.now(...)``/``utcnow()`` anywhere in a test file is
wall-clock-bound in that file, and ``<that name> - timedelta(minutes|seconds|hours=...)``
needs the mark on its line, also inside a helper that receives the value as a parameter
of the same name. A name never assigned from the wall clock (a fixed ``NOW`` constant, a
pinned fixture value) is not matched. Audit: the 13 files / 49 lines of this shape were
run with the clock forced to nine instants (00:00:30, 00:10, 00:40, 01:20, 03:00, 12:00,
18:00, 23:30, 23:59:50); two files were at risk and now pin the clock the deployed code
reads (``helpers_fakes.pinned_datetime``): the probe-visibility test above and
``test_corpus_manager_test_turns_not_recalled`` (8 tests failed at 00:00:30); 38 lines
are marked. Still not covered: a multi-line ``timedelta(`` call under the line patterns,
and a wall-clock value handed to a helper under a DIFFERENT parameter name.

2026-12-01, same lane after merging master: PRs #120 and #122 had added two files of the
bound-name shape after the lane was cut (``test_answer_prompt_evidence_survival``,
``test_main_prompt_evidence_under_budget``), so the detector failed on the combined tree
(5 lines). Both files pass at the same nine instants unchanged: their checks are "each
record whole, marked-trimmed or absent, under its own date and role label", which holds
whichever session a turn falls in. Six lines marked (the five, plus one the detector cannot
see). Also not covered: a conditional expression as the right operand
(``now - (timedelta(minutes=5) if cond else timedelta(days=2))``).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

TESTS_ROOT = Path(__file__).resolve().parents[1]
THIS_FILE = Path(__file__).resolve()

_NOW_MINUS_RE = re.compile(
    r"datetime\.(?:utc)?now\(\)\s*-\s*timedelta\([^)]*\b(?:minutes|seconds)\s*="
)
_NOW_MINUS_HOURS_RE = re.compile(
    r"datetime\.(?:utc)?now\(\)\s*-\s*timedelta\([^)]*\bhours\s*="
)
_TIME_MINUS_RE = re.compile(r"\btime\.time\(\)\s*-\s*[0-9]")
_PATTERNS = (_NOW_MINUS_RE, _NOW_MINUS_HOURS_RE, _TIME_MINUS_RE)
_MARK = "# clock-safe:"
MAX_UNMARKED = 0


def _violations(text: str) -> list[int]:
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if any(r.search(line) for r in _PATTERNS) and _MARK not in line:
            out.append(n)
    return out


_DELTA_UNITS = {"minutes", "seconds", "hours"}


def _is_wall_clock_now(node: ast.AST) -> bool:
    """``datetime.now(...)`` / ``datetime.utcnow()`` (also ``<module>.datetime.now()``)."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("now", "utcnow")):
        return False
    owner = node.func.value
    return (isinstance(owner, ast.Name) and owner.id in ("datetime", "_dt", "dt")) or (
        isinstance(owner, ast.Attribute) and owner.attr == "datetime")


def _bound_now_violations(text: str) -> list[int]:
    """Lines subtracting a sub-day ``timedelta`` from a name the file binds to the wall clock."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    bound = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and _is_wall_clock_now(node.value):
            bound |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    if not bound:
        return []
    lines = text.splitlines()
    out = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub)
                and isinstance(node.left, ast.Name) and node.left.id in bound
                and isinstance(node.right, ast.Call)):
            continue
        func = node.right.func
        if getattr(func, "id", getattr(func, "attr", "")) != "timedelta":
            continue
        if any(k.arg in _DELTA_UNITS for k in node.right.keywords) and _MARK not in lines[node.lineno - 1]:
            out.add(node.lineno)
    return sorted(out)


def test_wall_clock_variable_minus_delta_needs_clock_safe_reason():
    found = []
    for path in sorted(TESTS_ROOT.rglob("*.py")):
        if path.resolve() == THIS_FILE:
            continue
        for n in _bound_now_violations(path.read_text(encoding="utf-8", errors="replace")):
            found.append(f"{path.relative_to(TESTS_ROOT)}:{n}")
    assert len(found) <= MAX_UNMARKED, (
        "unmarked `<name bound to datetime.now()> - timedelta(minutes|seconds|hours=...)` in tests "
        "(add `# clock-safe: <reason>`, or pin the clock with helpers_fakes.pinned_datetime and "
        "build the timestamps from the pinned value): " + ", ".join(found)
    )


def test_bound_name_detector_flags_the_variable_shape():
    incident = "now = datetime.now()\nts = now - timedelta(minutes=70)\n"
    assert _bound_now_violations(incident) == [2]
    assert _bound_now_violations(incident.replace("minutes=70)", "minutes=70)  # clock-safe: elapsed only")) == []
    # the value handed to a helper under the same name (the 2026-12-01 file's exact shape)
    helper = ("def _entries(now):\n    return [now - timedelta(minutes=100)]\n\n"
              "def test_x():\n    now = datetime.now()\n    _entries(now)\n")
    assert _bound_now_violations(helper) == [2]
    assert _bound_now_violations("t = datetime.now(timezone.utc)\nold = t - timedelta(hours=5)\n") == [2]
    assert _bound_now_violations("t = datetime.utcnow()\nold = (t - timedelta(seconds=9)).isoformat()\n") == [2]


def test_bound_name_detector_leaves_fixed_and_day_scale_values_alone():
    # a fixed constant, a pinned fixture value, a whole-day offset, a later-than-now offset
    assert _bound_now_violations("NOW = datetime(2026, 1, 1)\nx = NOW - timedelta(hours=3)\n") == []
    assert _bound_now_violations("def test_x(now):\n    x = now - timedelta(minutes=5)\n") == []
    assert _bound_now_violations("now = datetime.now()\nx = now - timedelta(days=3)\n") == []
    assert _bound_now_violations("now = datetime.now()\nx = now + timedelta(minutes=5)\n") == []
    assert _bound_now_violations("not python (") == []


def test_now_minus_delta_needs_clock_safe_reason():
    found = []
    for path in sorted(TESTS_ROOT.rglob("*.py")):
        if path.resolve() == THIS_FILE:
            continue
        for n in _violations(path.read_text(encoding="utf-8", errors="replace")):
            found.append(f"{path.relative_to(TESTS_ROOT)}:{n}")
    assert len(found) <= MAX_UNMARKED, (
        "unmarked `datetime.now() - timedelta(minutes|seconds|hours=...)` or "
        "`time.time() - <number>` in tests "
        "(add `# clock-safe: <reason>` or pin the clock): " + ", ".join(found)
    )


def test_detector_flags_unmarked_and_accepts_marked():
    bad = "ts = (datetime.now() - timedelta(minutes=5)).isoformat()"
    good = bad + "  # clock-safe: elapsed gap only"
    assert _violations(bad) == [1]
    assert _violations(good) == []
    assert _violations("x = datetime.utcnow() - timedelta(seconds=9)") == [1]
    assert _violations("x = datetime.now() - timedelta(days=3)") == []


def test_detector_covers_hours_and_time_time_fixtures():
    assert _violations("old = datetime.now() - timedelta(hours=5)") == [1]
    assert _violations("old = datetime.utcnow() - timedelta(days=2, hours=5)") == [1]
    assert _violations("ts = (datetime.now() - timedelta(hours=(E + H) / 2))") == [1]
    assert _violations("old = time.time() - 100") == [1]
    assert _violations("   old = time.time() - 14 * 86400") == [1]
    assert _violations("old = datetime.now() - timedelta(hours=5)  # clock-safe: TTL") == []
    assert _violations("old = time.time() - 100  # clock-safe: elapsed only") == []
    # not wall-clock now-minus: a fixed anchor, a bare variable, or a later-than-now offset
    assert _violations("x = T0 + timedelta(hours=3)") == []
    assert _violations("x = NOW - timedelta(hours=3)") == []
    assert _violations("x = time.time() + 3600") == []
    assert _violations("x = time.time()") == []
