"""Routing guard of the question-answering module.

The decision head only chooses among offered options that describe behaviour or scene content in
words. It never reads coordinates, waypoints or trajectory numbers as options, and it answers one
correct option per question. A question is routed to generation by the backbone (Qwen-Drive-1.0)
when any of the following holds:

  item level    the answer is free text, a box, a traffic graph, a trajectory or several options;
                fewer than 2 or more than 26 options; more than 16 images; an empty option
  option level  any option contains numeric geometry:
                  coord_tuple           2 or 3 numbers in brackets, "(1.2, 3.4)", "[3, -4, 0.5]"
                  number_sequence       3 or more numbers in a comma or semicolon separated run
                  xy_assignment         "x=3.2", "y: -1"
                  keyword_with_numbers  trajectory / waypoint / coordinate words with 2 or more numbers
                  numeric_dense         6 or more numbers, or 4 or more of which 2 are decimal or signed
                  bracket_pair          a bracket followed by two numbers, "[12.5, -3.0"
                  decimal_pair          two decimal numbers separated by a comma, "1.25, 0.40"
                  path_with_number      waypoint / trajectory / path followed by a number within 40 characters

Times of day ("7:00-9:00") and thousands separators ("1,000") are not geometry.

    from drivejev.guard import route
    route(answer_format="single_choice", options=[...], n_images=1)   # -> ("head", []) or ("generate", reasons)
"""
from __future__ import annotations

import re

HEAD_FORMATS = {"single_choice"}
MAX_OPTIONS = 26
MAX_IMAGES = 16

_NUM = r"[-+]?(?:\d+\.\d+|\d+|\.\d+)"
_THOUSANDS = re.compile(r"(?<![\d.])\d{1,3}(?:,\d{3})+(?![\d.,]*\d)")
_CLOCK = re.compile(r"(?<![\d.:])\d{1,2}:\d{2}(?::\d{2})?(?![\d.:])")
_NUM_TOKEN = re.compile(rf"(?<![\w.]){_NUM}(?![\w])")
# English words, plus the Chinese words for trajectory, waypoint, coordinate, pose and route point (as escapes)
_KEYWORDS = re.compile(r"(?i)(trajector|waypoint|way\s*point|coordinat|\bpose\b|\bposes\b|path\s*points?|"
                       "future\\s+positions?|\u8f68\u8ff9|\u8def\u70b9|\u5750\u6807|\u4f4d\u59ff|\u822a\u70b9)")
_RULES = [
    ("coord_tuple", re.compile(rf"[\(\[\{{]\s*{_NUM}\s*[,;]\s*{_NUM}(?:\s*[,;]\s*{_NUM})?\s*[\)\]\}}]")),
    ("number_sequence", re.compile(rf"(?<![\w.]){_NUM}(?:\s*[,;]\s*{_NUM}){{2,}}")),
    ("xy_assignment", re.compile(rf"(?i)(?<![a-z])[xyz]\s*[=:]\s*{_NUM}")),
]
# checked on the raw option text
_GEOMETRY = [
    ("bracket_pair", re.compile(r"[\[\(]\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?")),
    ("decimal_pair", re.compile(r"-?\d+\.\d+\s*,\s*-?\d+\.\d+")),
    ("path_with_number", re.compile(r"(?:waypoint|trajector|path)[^.]{0,40}?-?\d", re.I)),
]


def option_rules(text):
    """Names of the geometry rules an option text triggers (empty list = a plain option)."""
    text = str(text)
    hits = {name for name, rx in _GEOMETRY if rx.search(text)}
    t = _CLOCK.sub(" TIME ", _THOUSANDS.sub(lambda m: m.group(0).replace(",", ""), text))
    hits |= {name for name, rx in _RULES if rx.search(t)}
    nums = _NUM_TOKEN.findall(t)
    if _KEYWORDS.search(t) and len(nums) >= 2:
        hits.add("keyword_with_numbers")
    precise = [n for n in nums if "." in n or n[0] in "+-"]
    if (len(nums) >= 4 and len(precise) >= 2) or len(nums) >= 6:
        hits.add("numeric_dense")
    return sorted(hits)


def route(answer_format, options, n_images=0):
    """("head", []) when the decision head may answer the question, else ("generate", reasons)."""
    reasons = set()
    options = list(options or [])
    if answer_format not in HEAD_FORMATS:
        reasons.add(f"format_{answer_format}")
    if len(options) < 2:
        reasons.add("too_few_options")
    if len(options) > MAX_OPTIONS:
        reasons.add("too_many_options")
    if n_images > MAX_IMAGES:
        reasons.add("too_many_images")
    for o in options:
        if not isinstance(o, str) or not o.strip():
            reasons.add("empty_option")
        else:
            reasons.update(option_rules(o))
    return ("head", []) if not reasons else ("generate", sorted(reasons))


def route_row(row):
    """route() for a benchmark row {"answer_format", "options", "images"}."""
    return route(row.get("answer_format", "single_choice"), row.get("options"), len(row.get("images") or []))
