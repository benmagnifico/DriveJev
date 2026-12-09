"""Questions of the NAVSIM held-out set from labelled moments.

Every choice that is random in spirit (question type, number of options, distractors, option order, wording, stem) is
fixed by sha256 hashes of the item key, so the build is deterministic:

  H(s)          = int(sha256(s).hexdigest()[:8], 16)
  question type = H(key) % 100: rare lateral moment -> lateral if < 70 else combined; rare longitudinal moment ->
                  longitudinal if < 70 else combined; both axes rare -> combined; otherwise < 40 longitudinal,
                  < 80 lateral, else combined; lateral axis not labelled -> longitudinal
  n options k   = lo + H(key + "|k") % (hi - lo + 1), lo = max(4, |acceptable| + 1), hi = min(10, axis size 7/9/55)
  distractors   = remaining classes (combined: legal pairs) ranked by H(key + "|d|" + class); combined: first
                  ceil(n_d / 2) from the pairs sharing exactly one axis with the primary pair, the rest from all
  order         = options sorted by sha256(key + "|o|" + class)
  wording       = bank[class][H(key + class) % 4]; combined template = H(key + "|tmpl") % 2
  stem          = stems[type][H(key + "|stem") % 3]

An answer is correct when the chosen option is in the acceptable set.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

KEY_PREFIX = "m4b_meta_v31:"      # hash salt fixed when the set was built: key = KEY_PREFIX + frame token
RARE_LAT = ["change_lane_left", "change_lane_right", "nudge_left", "nudge_right", "borrow_left", "borrow_right"]
RARE_LON = ["decelerate_to_stop", "yield"]
RARE = RARE_LAT + RARE_LON


def sha_hex(s):
    return hashlib.sha256(s.encode()).hexdigest()


def H(s):
    return int(sha_hex(s)[:8], 16)


def lower_first(s):
    return s[:1].lower() + s[1:]


def question_type(key, lon, lat):
    h = H(key) % 100
    if lat is None:
        return "longitudinal"
    if lon in RARE and lat in RARE:
        return "combined"
    if lat in RARE:
        return "lateral" if h < 70 else "combined"
    if lon in RARE:
        return "longitudinal" if h < 70 else "combined"
    return "longitudinal" if h < 40 else ("lateral" if h < 80 else "combined")


class QuestionBank:
    def __init__(self, path=Path(__file__).with_name("question_bank.json")):
        qb = json.loads(Path(path).read_text())
        self.lon = qb["taxonomy"]["longitudinal"]
        self.lat = qb["taxonomy"]["lateral"]
        self.pairs = [f"{a}+{b}" for a in self.lon for b in self.lat if a != "stop_or_hold" or b == "keep_lane"]
        assert len(self.lon) == 7 and len(self.lat) == 9 and len(self.pairs) == 55
        self.stems = qb["stems"]
        self.templates = qb["combined_templates"]
        self.bank = qb["wording_bank"]
        self.ctx_tpl = qb["context_template"]
        self.nav = qb["navigation_texts"]

    def word(self, key, axis, cls):
        b = self.bank[axis][cls]
        return b[H(key + cls) % len(b)]

    def text(self, key, qtype, cls):
        if qtype == "longitudinal":
            return self.word(key, "longitudinal", cls)
        if qtype == "lateral":
            return self.word(key, "lateral", cls)
        lo, la = cls.split("+")
        t = self.templates[H(key + "|tmpl") % len(self.templates)]
        return t.format(lon=self.word(key, "longitudinal", lo), lat=self.word(key, "lateral", la),
                        lon_lc=lower_first(self.word(key, "longitudinal", lo)), lat_lc=lower_first(self.word(key, "lateral", la)))

    def build(self, key, qtype, primary, acceptable):
        """(option classes, option texts, stem, index of the primary class, indices of the acceptable classes)."""
        universe = {"longitudinal": self.lon, "lateral": self.lat, "combined": self.pairs}[qtype]
        acc = [a for a in universe if a in set(acceptable)]
        assert primary in acc, (key, primary, acc)
        lo = max(4, len(acc) + 1)
        hi = min(10, len(universe))
        k = lo + H(key + "|k") % (hi - lo + 1)
        nd = k - len(acc)
        rank = lambda c: H(key + "|d|" + c)  # noqa: E731
        if qtype == "combined":
            plo, pla = primary.split("+")
            hard = sorted([p for p in universe if p not in acc and ((p.split("+")[0] == plo) != (p.split("+")[1] == pla))], key=rank)
            take = hard[:min(len(hard), (nd + 1) // 2)]
            rest = sorted([p for p in universe if p not in acc and p not in take], key=rank)
            dis = take + rest[:nd - len(take)]
        else:
            dis = sorted([c for c in universe if c not in acc], key=rank)[:nd]
        classes = sorted(acc + dis, key=lambda c: sha_hex(key + "|o|" + c))
        options = [self.text(key, qtype, c) for c in classes]
        stem = self.stems[qtype][H(key + "|stem") % len(self.stems[qtype])]
        return classes, options, stem, classes.index(primary), sorted(classes.index(a) for a in acc)

    def context(self, v, a, cmd):
        return self.ctx_tpl.format(v=v, a=a, nav=self.nav[cmd])

    def question(self, token, moment):
        """Question of one labelled moment (a row of labeler.label_log)."""
        key = KEY_PREFIX + token
        qtype = question_type(key, moment["lon"], moment["lat"])
        if qtype == "longitudinal":
            primary, acc = moment["lon"], moment["lon_acc"]
        elif qtype == "lateral":
            primary, acc = moment["lat"], moment["lat_acc"]
        else:
            primary, acc = f"{moment['lon']}+{moment['lat']}", moment["pair_acc"]
        classes, options, stem, label, accept = self.build(key, qtype, primary, acc)
        return {"qtype": qtype, "classes": classes, "options": options, "stem": stem, "label_index": label, "accept_set": accept}
