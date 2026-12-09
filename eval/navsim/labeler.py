"""Meta-action labels of NAVSIM moments from the logged future (the rules of the NAVSIM held-out set).

For every 2 Hz moment t of a NAVSIM/OpenScene log the labeller derives, from the logged ego motion over the next
seconds, the surrounding 3-D boxes and the nuPlan vector map:

  longitudinal  one of accelerate, keep_speed, decelerate, decelerate_to_stop, stop_or_hold, creep, yield
  lateral       one of keep_lane, turn_left, turn_right, change_lane_left/right, nudge_left/right, borrow_left/right
  acceptable    the set of answers counted as correct on each axis (boundary cases accept both neighbours), and the
                acceptable (longitudinal, lateral) pairs for combined questions

Images are never opened. Coordinates are the map UTM frame (= NAVSIM ego2global). d is the signed lateral offset of
the ego centre from the lane chain (left positive) and hw the half lane width of the chain at that point.

Quality filters skip a moment when the frame gaps are not 0.5 s, the ego reverses, or poses and logged speeds disagree.
Longitudinal rules use the 3 s speed profile (thresholds below). Turns use the 3 s heading change. Lane changes,
in-lane nudges and lane borrowing are measured against the lane chain the ego drives on:
  RP1  chain = predecessors (fit to the history t-1.5..t-0.5) + start element + successors (fit to the future); start
       element = aligned candidate whose chain fits t-1.5..t+4 s best. Every history frame must lie within hw + 0.5 m
       of the chain, else no lane-change / nudge / borrow label
  RP2  chain resampled at 1 m and averaged over +-4 m; nudge/borrow need the heading-integrated shift >= 0.5 x the
       projected shift, same sign
  RP3  lateral speed at t = (d(t) - d(t-1 s)) / 1 s. If |v| >= 0.3 m/s the baseline is d(t-1.5 s) and the motion at t
       must point the same way as the peak; otherwise baseline = mean of d(t-1), d(t-0.5), d(t). Recent lane change
       look-back 2 s
  RP4  nudge object: alongside the ego within +-2 s of the peak, on the side opposite to the shift, gap to the ego
       body <= 1.5 m (road users) / 1.0 m (static objects reaching within 0.3 m of the lane line; barrier boxes > 6 m
       excluded), speed <= max(2, v_ego - 1.5). Borrow object: centre inside the original lane, speed
       <= max(2, 0.5 v_ego), alongside the ego while the ego is out by >= half the peak
  RP5  excursion onset = first frame with (d - baseline) >= 0.25 m in the direction of the peak, within 4 s
  RP6  borrow needs a >= 1 m shift from the baseline and >= 1 m body over the line after subtracting the baseline overlap
  RP7  nudge with a >= 1.5 m shift also accepts borrow
  P1   lane change needs net shift >= max(2.0 m, original half width) and peak 1 s lateral speed >= 0.3 m/s; original
       half width > 2.2 m -> {change_lane, keep_lane}
  P2   < 1 s in the original exit lane after a junction connector before the crossing: approach-lane half width
       > 2.2 m -> no label, otherwise {change_lane, keep_lane}
  P3   centre back inside the original lane before t+12 s: with a borrow object -> also borrow; without one and a dwell
       in the new lane < 5 s -> no label
  YP1  not yield if a chain connector within 50 m ahead is red at any frame t..t+2 s
  YP2  not yield if the crosser is beyond a slow (<= 2 m/s) vehicle ahead in the ego corridor
  YP3  the ego must respond to the crosser (stays stopped, or slows by >= 1 m/s)
  YP4  every crosser's track over t..t+6 s must reach the ego path and cross it at 30-150 deg (vehicles: their own lane
       direction, or cutting across; pedestrians and cyclists: lateral speed >= 0.3 m/s)

Needs numpy, shapely and the nuPlan maps (eval/navsim/maps.py).
"""
from __future__ import annotations

import math
import os
from collections import defaultdict
from functools import lru_cache

import numpy as np
import shapely
from shapely.geometry import LineString, Point

RULES_VERSION = "meta_action_v3.1"

# ---------------- timing ----------------
DT = 0.5                      # NAVSIM logs are 2 Hz
DT_LO, DT_HI = 0.45, 0.55     # frame-gap quality filter 
MAX_STEP_SPEED = 45.0         # any 0.5 s step faster than 45 m/s -> skip
MAX_SPEED_MISMATCH = 2.0      # |mean step speed - mean logged speed| > 2 m/s -> skip
JUMP_MIN_SPEED = 3.0          # for steps at >= 3 m/s ...
JUMP_MAX_ANGLE_DEG = 20.0     # ... displacement direction vs heading > 20 deg = pose jump -> skip
HIST_FR = 3                   # 1.5 s history needed (4 front frames t-1.5..t)
FUT_FR = 16                   # 8 s future needed (lateral window 6-8 s)
LONG_FR = 6                   # 3 s longitudinal window
STOP_EXT_FR = 9               # 4.5 s: "stops a bit later" boundary for decelerate_to_stop

# ---------------- longitudinal ----------------
HOLD_V = 0.5                  # stationary: v0 < 0.5 and max v over 3 s < 0.5  -> stop_or_hold
STOPPED_V = 0.3               # "came to rest" speed
DTS_MIN_V0 = 0.5              # decelerate_to_stop needs to be moving at t
CREEP_VMAX = 2.5              # creep: max speed over 3 s <= 2.5 m/s ...
CREEP_VMEAN_LO, CREEP_VMEAN_HI = 0.3, 2.0   # ... and mean speed in [0.3, 2.0] m/s, never at rest
ACC_DV = 1.5                  # dv over 3 s >= +1.5 m/s (mean +0.5 m/s^2) -> accelerate
DEC_DV = 1.5                  # dv <= -1.5 m/s -> decelerate
KEEP_DV = 1.0                 # |dv| < 1.0 -> keep_speed; 1.0..1.5 = boundary band (both accepted)
CREEP_HOLD_VMAX = 0.8         # creep with max speed < 0.8 also accepts stop_or_hold
LR_ACC_DV = 1.0               # rolling start from rest with dv >= 1.0 also accepts accelerate
# yield
YIELD_LOOK_FR = 8             # agent must enter the ego corridor within 4 s
CORRIDOR_HALF = 1.5           # m, half width of the ego corridor around the chain
CORRIDOR_MIN, CORRIDOR_MAX = 12.0, 50.0   # corridor length = clip(10 + 4 s * v0)
CROSS_MIN_DEG, CROSS_MAX_DEG = 30.0, 150.0
VRU_LAT_SPEED = 0.3           # pedestrian / bicycle lateral speed across the corridor
AGENT_MOVING = 0.3            # m/s
YIELD_KIN = ("decelerate", "decelerate_to_stop", "stop_or_hold", "creep")

# ---------------- lateral ----------------
EGO_HALF_W = 1.15             # nuPlan ego (Pacifica) width 2.297 m
TURN_DEG = 20.0               # heading threshold over 3 s
TURN_BAND_DEG = 15.0          # 15..20 deg: {turn, keep_lane}
MIN_PATH_LAT = 3.0            # < 3 m path over 3 s -> keep_lane
LC_CROSS_MAX_S = 8.0          # lane change: centre crosses into the adjacent same-direction lane within 8 s
LC_CROSS_SURE_S = 4.5         # crossing after 4.5 s (up to 8 s): {change_lane, keep_lane}
LC_STAY_FR = 2                # ... and stays out of the original lane for >= 1 s and until 8 s
LC_RECENT_FR = 4              # RP3: crossed into the current lane within the last 2 s: {keep_lane, change_lane}
LC_PERSIST_FR = 6             # stays in the new lane >= 3 s after the crossing (frames past 8 s used if logged)
BORROW_RETURN_MAX_FR = 24     # long borrow may return up to 12 s after t
DRIFT_MAX_PEAK = 1.0          # unreturned shift < 1.0 m with body over the line < 1.0 m = keep_lane (drift)
START_FIT_FR = 8              # start-lane choice by fit over the first 4 s
CHAIN_MISMATCH_M = 8.0        # |d| > 8 m anywhere = the chain is not the ego's road -> discard
ALIGN_DEG = 30.0              # same-direction lane: heading within 30 deg of the chain
OPPOSITE_DEG = 120.0
NUDGE_MIN = 0.5               # in-lane nudge: offset excursion >= 0.5 m from the offset at t
KEEP_EXC = 0.3                # < 0.3 m excursion = keep_lane; 0.3..0.5 with an obstacle = {keep_lane, nudge}
EXC_START_MAX_S = 4.0         # the excursion must start (|delta| >= 0.25 m) within 4 s
RETURN_TOL = 0.25             # return: |delta| <= max(0.25 m, 0.4 * peak) later in the window
RETURN_FRAC = 0.4
NUDGE_MAX_OVERLAP = 0.3       # body over the lane line <= 0.3 m -> nudge
BORROW_MIN_OVERLAP = 1.0      # body over the line >= 1.0 m and back -> borrow; 0.3..1.0 = {nudge, borrow}
OBS_SIDE_GAP = 1.5            # nudge obstacle: near edge at most 1.5 m outside the lane line on the other side
OBS_S_PAD = 5.0               # m around the excursion span
OBS_SIDE_GAP_STATIC = 0.5     # static objects (cone, barrier, sign, generic) must be within 0.5 m of the line
PASS_DV = 1.5                 # nudge obstacle is being passed: speed <= max(2 m/s, v_ego - 1.5 m/s)
BORROW_OBS_SLOW = 2.0         # borrow obstacle: in the original lane and slower than max(2 m/s, 0.5 v_ego)
CHAIN_PAD = 30.0
# ---------------- chain, lane change, nudge and borrow details ----------------
HIST_TOL_M = 0.5              # RP1: history frames t-1.5..t must lie within hw + 0.5 m of the chain
CHAIN_BACK_PAD = 15.0         # RP1: backward chain length = history path + 15 m
STEADY_VLAT = 0.3             # RP3: |lateral speed at t| (over t-1..t) < 0.3 m/s for a nudge/borrow onset
LC_NET_MIN_M = 2.0            # P1: net lateral displacement >= max(2.0 m, original half width)
LC_ONSET_VLAT = 0.15          # sweep onset = last frame before the crossing with lateral speed < 0.15 m/s (recorded)
LC_EXIT_MIN_FR = 2            # P2: < 1 s inside the original exit lane between leaving a junction connector and the crossing:
                              #     approach lane half width > LC_WIDE_HW (one wide lane feeding several exits) -> discard,
                              #     otherwise {change_lane, keep_lane}
LC_MIN_DWELL_S = 5.0          # P3: back in the original lane < 5 s after the crossing (no borrow object) -> discard
LC_MIN_RATE = 0.3             # P1: peak lateral speed (1 s difference) >= 0.3 m/s
LC_WIDE_HW = 2.2              # P1: original lane half width > 2.2 m -> {change_lane, keep_lane}
LC_STANDSTILL_V = 1.0         # P4: flag only
CHAIN_SMOOTH_M = 4.0          # RP2: chain resampled at 1 m, moving average over +-4 m
KIN_MIN_FRAC = 0.5            # RP2: heading-integrated shift >= 0.5 x projected shift (same sign)
KIN_MIN_SHIFT = 0.3           # RP2: check applied when the projected shift is >= 0.3 m
EGO_LEN = 5.2                 # RP4: nuPlan ego length (Pacifica 5.18 m)
ALONG_PAD = 1.0               # RP4: alongside = |s_o - s_ego| <= EGO_LEN/2 + L_o/2 + 1 m
PEAK_WIN_FR = 4               # RP4: alongside within +-2 s of the peak
OBS_GAP_AGENT = 1.5           # RP4: object near edge to ego body side <= 1.5 m (road users)
OBS_GAP_STATIC = 1.0          # RP4: ... <= 1.0 m (static objects)
STATIC_LANE_PAD = 0.3         # RP4: static objects must reach within 0.3 m of the lane line
BARRIER_MAX_LEN = 6.0         # RP4: barrier boxes longer than 6 m (continuous rails) never count
BORROW_MIN_REL_PEAK = 1.0     # RP6: borrow needs >= 1 m shift from the baseline
NUDGE_WIDE_PEAK = 1.5         # RP7: nudge shift >= 1.5 m also accepts borrow
# yield
RED_LOOK_M = 50.0             # YP1: red on a chain connector (or, if it is not listed, on a sibling from the same approach lane)
RED_WINDOW_FR = 4             #      within 50 m ahead at any frame t..t+2 s -> waiting for the signal, not yielding
YIELD_TRACK_FR = 12           # YP4: crosser track looked at over t..t+6 s
OWN_LANE_DEV_DEG = 30.0       # YP4: a vehicle moving >= 30 deg off its own lane direction is cutting across (counts as crossing)
LEAD_MAX_V = 2.0              # YP2: slow or stopped vehicle ahead in the corridor ...
LEAD_MAX_DEG = 45.0           # ... moving roughly along the lane (< 45 deg) or standing -> crosser must be between ego and it
YIELD_STATIONARY_ENTER_S = 2.0  # YP3: ego stopped at t: crosser enters within 2 s ...
YIELD_HOLD_FR = 1             # ... ego stays < 0.3 m/s until 0.5 s after the entry and moves off later (not parked) ...
YIELD_RESP_FR = 4             # ... (moving ego: look at t .. entry + 2 s)
YIELD_DECEL_DV = 1.0          # YP3: moving ego slows by >= 1 m/s (or to < 0.3 m/s) by entry + 2 s and is not faster at entry

AGENT_CLASSES = ("vehicle", "pedestrian", "bicycle")
OBST_CLASSES = ("vehicle", "pedestrian", "bicycle", "traffic_cone", "barrier", "czone_sign", "generic_object")

LONG7 = ["accelerate", "keep_speed", "decelerate", "decelerate_to_stop", "stop_or_hold", "creep", "yield"]
LAT9 = ["keep_lane", "turn_left", "turn_right", "change_lane_left", "change_lane_right",
        "nudge_left", "nudge_right", "borrow_left", "borrow_right"]


def wrap(a):
    return (np.asarray(a, dtype=float) + math.pi) % (2 * math.pi) - math.pi


def yaw_wxyz(q):
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


# =============================== map ===============================
class CityMap:
    def __init__(self, city: str):
        from eval.navsim import maps as M
        self.city = city
        lanes = M.vector_layer(city, "lanes_polygons")
        conns = M.vector_layer(city, "lane_connectors")
        cpoly = M.vector_layer(city, "gen_lane_connectors_scaled_width_polygons")
        base = M.vector_layer(city, "baseline_paths")
        lane_base, conn_base = {}, {}
        for lf, cf, g in zip(base["lane_fid"].to_numpy(), base["lane_connector_fid"].to_numpy(), base.geometry.to_numpy()):
            if lf == lf and lf is not None:
                lane_base[str(int(lf))] = g
            elif cf == cf and cf is not None:
                conn_base[str(int(cf))] = g
        self.elems = {}          # eid -> dict(kind, fid, group, index, poly, line, hw, succ)
        self.group_lanes = defaultdict(dict)
        geoms, ids = [], []
        for fid, grp, idx, poly in zip(lanes["fid"], lanes["lane_group_fid"], lanes["lane_index"], lanes.geometry):
            fid = str(fid)
            ln = lane_base.get(fid)
            if ln is None or ln.length < 0.5:
                continue
            eid = "L" + fid
            self.elems[eid] = {"kind": "lane", "fid": fid, "group": str(int(grp)), "index": int(idx), "poly": poly, "line": ln,
                               "hw": max(1.2, min(3.5, poly.area / ln.length / 2)), "succ": [], "pred": []}
            self.group_lanes[str(int(grp))][int(idx)] = eid
            geoms.append(poly); ids.append(eid)
        cpoly_by = {str(int(c)): g for c, g in zip(cpoly["lane_connector_fid"], cpoly.geometry)}
        for fid, ex, en in zip(conns["fid"], conns["exit_lane_fid"], conns["entry_lane_fid"]):
            fid = str(fid)
            ln = conn_base.get(fid)
            if ln is None or ln.length < 0.2:
                continue
            eid = "C" + fid
            poly = cpoly_by.get(fid)
            hw = max(1.2, min(3.5, poly.area / ln.length / 2)) if poly is not None and ln.length > 1 else 1.8
            lx = "L" + str(int(ex)) if ex == ex else None
            self.elems[eid] = {"kind": "conn", "fid": fid, "group": None, "index": None, "poly": poly, "line": ln, "hw": hw,
                               "succ": ["L" + str(int(en))] if en == en else [], "pred": [lx] if lx else []}
            if lx in self.elems:
                self.elems[lx]["succ"].append(eid)
            if poly is not None:
                geoms.append(poly); ids.append(eid)
        for eid, e in self.elems.items():
            if e["kind"] == "conn":
                for en in e["succ"]:
                    if en in self.elems:
                        self.elems[en]["pred"].append(eid)
        for e in self.elems.values():
            e["succ"] = [s for s in e["succ"] if s in self.elems]
            e["pred"] = [s for s in e["pred"] if s in self.elems]
        self.tree = shapely.STRtree(geoms)
        self.tree_ids = np.array(ids)

    @staticmethod
    def tangent(line, s):
        L = line.length
        a, b = line.interpolate(max(0.0, s - 0.5)), line.interpolate(min(L, s + 0.5))
        return math.atan2(b.y - a.y, b.x - a.x)

    def locate_many(self, xs, ys, yaws):
        """Per pose: (eid, align) with align in {'aligned','opposite','cross', None}."""
        pts = shapely.points(xs, ys)
        pi, gi = self.tree.query(pts, predicate="intersects")
        cand = defaultdict(list)
        for p, g in zip(pi, gi):
            cand[int(p)].append(self.tree_ids[g])
        out = []
        for k in range(len(xs)):
            best = None
            for eid in cand.get(k, []):
                e = self.elems[eid]
                s = e["line"].project(pts[k])
                dh = abs(float(wrap(yaws[k] - self.tangent(e["line"], s))))
                dist = e["line"].distance(pts[k])
                al = "aligned" if dh < math.radians(60) else ("opposite" if dh > math.radians(OPPOSITE_DEG) else "cross")
                key = (0 if al == "aligned" else 1, 0 if e["kind"] == "lane" else 1, dist)
                if best is None or key < best[0]:
                    best = (key, eid, al)
            out.append((best[1], best[2]) if best else (None, None))
        return out

    def aligned_candidates(self, x, y, yaw):
        p = Point(x, y)
        res = []
        for g in self.tree.query(p, predicate="intersects"):
            eid = self.tree_ids[g]
            e = self.elems[eid]
            dh = abs(float(wrap(yaw - self.tangent(e["line"], e["line"].project(p)))))
            if dh < math.radians(60):
                res.append(eid)
        return res

    def neighbours(self, eid):
        e = self.elems[eid]
        if e["kind"] != "lane":
            return set()
        g = self.group_lanes[e["group"]]
        return {g[i] for i in (e["index"] - 1, e["index"] + 1) if i in g}

    def build_chain31(self, start, hist_pts, fut_pts, need_back, need_fwd):
        """Chain through predecessors (fit to the history) and successors (fit to the future), resampled at 1 m
        and smoothed over +-CHAIN_SMOOTH_M; half width interpolated between element midpoints."""
        back, blen, cur = [], 0.0, start
        for _ in range(20):
            if blen >= need_back:
                break
            pred = [p for p in self.elems[cur]["pred"] if p not in back and p != start]
            if not pred:
                break
            nxt = pred[0] if len(pred) == 1 else min(pred, key=lambda q: sum(min(10.0, self.elems[q]["line"].distance(p)) for p in hist_pts))
            back.insert(0, nxt)
            blen += self.elems[nxt]["line"].length
            cur = nxt
        fwd = self.build_chain(start, fut_pts, need_fwd, raw=True)
        if fwd is None:
            return None
        elems = back + fwd
        coords, bounds, acc = [], [], 0.0
        for eid in elems:
            c = list(self.elems[eid]["line"].coords)
            if coords and math.hypot(coords[-1][0] - c[0][0], coords[-1][1] - c[0][1]) < 1e-3:
                c = c[1:]
            coords.extend(c)
            acc += self.elems[eid]["line"].length
            bounds.append(acc)
        if len(coords) < 2:
            return None
        raw = LineString(coords)
        L = raw.length
        n = max(2, int(L) + 1)
        ss = np.linspace(0.0, L, n)
        P = shapely.get_coordinates(shapely.line_interpolate_point(raw, ss))
        w = int(round(CHAIN_SMOOTH_M / (ss[1] - ss[0]))) if n > 2 else 0
        if w >= 1 and n > 2 * w + 1:
            ker = np.ones(2 * w + 1) / (2 * w + 1)
            Q = P.copy()
            Q[w:-w, 0] = np.convolve(P[:, 0], ker, mode="valid")
            Q[w:-w, 1] = np.convolve(P[:, 1], ker, mode="valid")
            P = Q
        hw = np.array([self.elems[e]["hw"] for e in elems])
        b = np.array(bounds)
        mids = b - np.array([self.elems[e]["line"].length for e in elems]) / 2
        return {"elems": elems, "set": set(elems), "line": LineString(P), "bounds": b, "mids": mids,
                "hw": hw, "kinds": [self.elems[e]["kind"] for e in elems], "n_back": len(back), "back_len": blen}

    def build_chain(self, start, fut_pts, need_len, raw=False):
        elems, total = [start], self.elems[start]["line"].length
        cur, guard = start, 0
        while total < need_len and guard < 40:
            guard += 1
            succ = self.elems[cur]["succ"]
            if not succ:
                break
            if len(succ) == 1:
                nxt = succ[0]
            else:
                nxt = min(succ, key=lambda s: sum(min(10.0, self.elems[s]["line"].distance(p)) for p in fut_pts))
            if nxt in elems:
                break
            elems.append(nxt)
            total += self.elems[nxt]["line"].length
            cur = nxt
        if raw:
            return elems
        coords, bounds, acc = [], [], 0.0
        for eid in elems:
            c = list(self.elems[eid]["line"].coords)
            if coords and math.hypot(coords[-1][0] - c[0][0], coords[-1][1] - c[0][1]) < 1e-3:
                c = c[1:]
            coords.extend(c)
            acc += self.elems[eid]["line"].length
            bounds.append(acc)
        if len(coords) < 2:
            return None
        return {"elems": elems, "set": set(elems), "line": LineString(coords), "bounds": np.array(bounds),
                "hw": np.array([self.elems[e]["hw"] for e in elems]), "kinds": [self.elems[e]["kind"] for e in elems]}


@lru_cache(maxsize=4)
def city_map(city):
    return CityMap(city)


def chain_frame(chain, x, y):
    """(s, d, hw, heading, at_end) of point (x, y) w.r.t. the chain."""
    ln = chain["line"]
    p = Point(x, y)
    s = ln.project(p)
    q = ln.interpolate(s)
    h = CityMap.tangent(ln, s)
    d = -(x - q.x) * math.sin(h) + (y - q.y) * math.cos(h)
    if "mids" in chain:                                   # interpolate between element midpoints (no steps)
        hwv = float(np.interp(s, chain["mids"], chain["hw"]))
    else:
        k = int(np.searchsorted(chain["bounds"], s, side="left"))
        k = min(k, len(chain["hw"]) - 1)
        hwv = float(chain["hw"][k])
    return s, d, hwv, h, (s >= ln.length - 0.5 or s <= 0.01)


def chain_elem_at(chain, s):
    k = int(np.searchsorted(chain["bounds"], s, side="left"))
    return min(k, len(chain["elems"]) - 1)


# =============================== agents ===============================
def frame_agents(f, ego_yaw):
    a = f["anns"]
    b = np.asarray(a["gt_boxes"], dtype=float)
    if len(b) == 0:
        return {}
    E = np.asarray(f["ego2global"], dtype=float)
    P = (E[:3, :3] @ b[:, :3].T).T + E[:3, 3]
    v = np.asarray(a["gt_velocity_3d"], dtype=float)
    c, s = math.cos(ego_yaw), math.sin(ego_yaw)
    vgx, vgy = c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]
    out = {}
    for k, (tok, name) in enumerate(zip(a["track_tokens"], a["gt_names"])):
        out[tok] = (str(name), P[k, 0], P[k, 1], ego_yaw + b[k, 6], b[k, 3], b[k, 4], vgx[k], vgy[k])
    return out


def lateral_half_extent(length, width, rel_yaw):
    return 0.5 * (abs(width * math.cos(rel_yaw)) + abs(length * math.sin(rel_yaw)))


# =============================== labelling ===============================
def longitudinal(sp, i):
    w = sp[i:i + LONG_FR + 1]
    v0, v3 = float(w[0]), float(w[-1])
    dv = v3 - v0
    vmax, vmin, vmean = float(w.max()), float(w[1:].min()), float(w.mean())
    m = {"v0": round(v0, 3), "v3": round(v3, 3), "dv": round(dv, 3), "a_mean": round(dv / 3.0, 3), "vmax": round(vmax, 3),
         "vmin": round(vmin, 3), "vmean": round(vmean, 3)}
    ext = sp[i:i + STOP_EXT_FR + 1]
    if v0 < HOLD_V and vmax < HOLD_V:
        return "stop_or_hold", ["stop_or_hold"], "LH", m
    if v0 >= DTS_MIN_V0 and vmin < STOPPED_V and v3 < 1.0:
        acc = ["decelerate_to_stop"] + (["stop_or_hold"] if v0 < 1.0 else [])
        return "decelerate_to_stop", acc, "LS", m
    if v0 < HOLD_V:                                                   # rolling start from (near) rest
        if vmax <= CREEP_VMAX:
            acc = ["creep"]
            if dv >= LR_ACC_DV:
                acc.append("accelerate")
            if vmax < CREEP_HOLD_VMAX:
                acc.append("stop_or_hold")
            return "creep", acc, "LR", m
        return "accelerate", ["accelerate"], "LR+", m
    if vmax <= CREEP_VMAX and CREEP_VMEAN_LO <= vmean <= CREEP_VMEAN_HI and vmin >= STOPPED_V:
        acc = ["creep"]
        if vmax < CREEP_HOLD_VMAX:
            acc.append("stop_or_hold")
        if dv >= ACC_DV:                                              # creep that clearly speeds up / slows down
            acc.append("accelerate")
        elif dv <= -DEC_DV:
            acc.append("decelerate")
        return "creep", acc, "LC", m
    if vmin < STOPPED_V:                                              # stopped inside 3 s but moving again (stop-and-go)
        m["stop_and_go"] = True
    if v0 >= DTS_MIN_V0 and vmin >= STOPPED_V and float(ext[LONG_FR + 1:].min()) < STOPPED_V:   # first stop in (3, 4.5] s
        return "decelerate", ["decelerate", "decelerate_to_stop"], "LD+", m
    if dv >= ACC_DV:
        return "accelerate", ["accelerate"], "LA", m
    if dv <= -DEC_DV:
        return "decelerate", ["decelerate"], "LD", m
    if dv >= KEEP_DV:
        return "keep_speed", ["keep_speed", "accelerate"], "LK+", m
    if dv <= -KEEP_DV:
        return "keep_speed", ["keep_speed", "decelerate"], "LK-", m
    return "keep_speed", ["keep_speed"], "LK", m


def label_log(fr, cam_ok, city):
    """fr: list of frames (one log). cam_ok: per-frame bool (CAM_F0 file exists). Returns list of moment dicts + skips."""
    cm = city_map(city)
    n = len(fr)
    ts = np.array([f["timestamp"] for f in fr], dtype=np.int64)
    gx = np.array([f["ego2global_translation"][0] for f in fr], dtype=float)
    gy = np.array([f["ego2global_translation"][1] for f in fr], dtype=float)
    gyaw = np.array([yaw_wxyz(f["ego2global_rotation"]) for f in fr])
    eds = np.array([f["ego_dynamic_state"] for f in fr], dtype=float)
    sp = np.hypot(eds[:, 0], eds[:, 1])
    loc = cm.locate_many(gx, gy, gyaw)
    agents = [frame_agents(f, gyaw[k]) for k, f in enumerate(fr)]
    red = [{str(c) for c, r in f["traffic_lights"] if r} for f in fr]
    listed = [{str(c) for c, r in f["traffic_lights"]} for f in fr]
    out, skips = [], defaultdict(int)
    for i in range(HIST_FR, n - FUT_FR):
        idx = range(i - HIST_FR, i + FUT_FR + 1)
        dts = np.diff(ts[list(idx)]) / 1e6
        if np.any(dts < DT_LO) or np.any(dts > DT_HI):
            skips["Q1_time_gap"] += 1
            continue
        if np.any(eds[i:i + FUT_FR + 1, 0] < -0.3):
            skips["Q3_reverse"] += 1
            continue
        q4 = list(range(i - HIST_FR, min(n, i + BORROW_RETURN_MAX_FR + 1)))   # every frame the labels use
        qdt = np.diff(ts[q4]) / 1e6
        if np.any(qdt <= 0):
            skips["Q4_pose_speed_inconsistent"] += 1
            continue
        qdx, qdy = np.diff(gx[q4]), np.diff(gy[q4])
        step = np.hypot(qdx, qdy) / qdt
        vmid = (sp[q4][1:] + sp[q4][:-1]) / 2
        if np.any(step > MAX_STEP_SPEED) or abs(float(np.mean(step)) - float(np.mean(vmid))) > MAX_SPEED_MISMATCH:
            skips["Q4_pose_speed_inconsistent"] += 1
            continue
        hmid = gyaw[q4][:-1] + wrap(gyaw[q4][1:] - gyaw[q4][:-1]) / 2
        ang = np.abs(wrap(np.arctan2(qdy, qdx) - hmid))
        if np.any((vmid >= JUMP_MIN_SPEED) & (ang > math.radians(JUMP_MAX_ANGLE_DEG))):
            skips["Q4b_pose_jump"] += 1
            continue
        lon, lon_acc, lon_rule, lm = longitudinal(sp, i)
        rec = {"i": i, "token": fr[i]["token"], "cam_frames_ok": bool(all(cam_ok[j] for j in range(i - HIST_FR, i + 1))),
               "cmd": int(np.argmax(fr[i]["driving_command"])) if np.asarray(fr[i]["driving_command"]).sum() > 0 else 3,
               "lon": lon, "lon_acc": lon_acc, "lon_rule": lon_rule, "lon_m": lm, "flags": []}
        # ---- lateral ----
        fut = list(range(i, i + FUT_FR + 1))
        x3 = np.interp(3.0, (ts[fut] - ts[i]) / 1e6, gx[fut]); y3 = np.interp(3.0, (ts[fut] - ts[i]) / 1e6, gy[fut])
        path3 = float(np.sum(np.hypot(np.diff(gx[i:i + LONG_FR + 1]), np.diff(gy[i:i + LONG_FR + 1]))))
        dpsi3 = math.degrees(float(np.unwrap(gyaw[i:i + LONG_FR + 1])[-1] - gyaw[i]))
        lat, lat_acc, lat_rule, latm = None, None, None, {"dpsi3_deg": round(dpsi3, 2), "path3_m": round(path3, 2)}
        e0, al0 = loc[i]
        loc_m = loc
        chain = None
        if lon == "stop_or_hold" or path3 < MIN_PATH_LAT and float(np.sum(np.hypot(np.diff(gx[fut]), np.diff(gy[fut])))) < MIN_PATH_LAT:
            lat, lat_acc, lat_rule = "keep_lane", ["keep_lane"], "T0"
        elif abs(dpsi3) >= TURN_DEG and path3 >= MIN_PATH_LAT:          # T1 checks the 3 s path as written
            d = "turn_left" if dpsi3 > 0 else "turn_right"
            lat, lat_acc, lat_rule = d, [d], "T1"
        if e0 is not None and al0 == "aligned":
            futx = list(range(i, min(n, i + max(FUT_FR + LC_PERSIST_FR, BORROW_RETURN_MAX_FR) + 1)))
            path8 = float(np.sum(np.hypot(np.diff(gx[futx]), np.diff(gy[futx]))))
            fut_pts = [Point(gx[j], gy[j]) for j in futx[2::2]]
            cands = cm.aligned_candidates(gx[i], gy[i], gyaw[i])
            if e0 not in cands:
                cands.append(e0)
            hist = list(range(i - HIST_FR, i))
            hist_pts = [Point(gx[j], gy[j]) for j in hist]
            back_len = float(np.sum(np.hypot(np.diff(gx[i - HIST_FR:i + 1]), np.diff(gy[i - HIST_FR:i + 1])))) + CHAIN_BACK_PAD
            best = None
            for c in cands:                                   # RP1: fit over history AND the first 4 s
                ch = cm.build_chain31(c, hist_pts, fut_pts, back_len, cm.elems[c]["line"].project(Point(gx[i], gy[i])) + path8 + CHAIN_PAD)
                if ch is None:
                    continue
                fr_ = [chain_frame(ch, gx[j], gy[j]) for j in hist + list(range(i, min(n, i + START_FIT_FR + 1)))]
                fit = float(np.mean([abs(f_[1]) if not f_[4] else 10.0 for f_ in fr_]))
                key = (fit + (0.0 if cm.elems[c]["kind"] == "lane" else 0.05), c)
                if best is None or key[0] < best[0]:
                    best = (key[0], c, ch)
            if best is not None:
                chain = best[2]
                if best[1] != e0:
                    e0 = best[1]
                    loc_m = list(loc)
                    loc_m[i] = (e0, "aligned")
        if lat is None:
            if chain is None:
                lat, lat_rule = None, "X_no_lane_at_t" if e0 is None else "X_not_aligned_at_t"
            else:
                lat, lat_acc, lat_rule, extra = lateral_maneuver(cm, chain, fr, loc_m, agents, gx, gy, gyaw, sp, i, dpsi3)
                latm.update(extra)
        if lat == "keep_lane" and lat_rule != "T0" and TURN_BAND_DEG <= abs(dpsi3) < TURN_DEG:   # band for every moving keep_lane
            d = "turn_left" if dpsi3 > 0 else "turn_right"
            if d not in lat_acc:
                lat_acc = list(lat_acc) + [d]
            lat_rule = lat_rule + "~T1"
        rec.update({"lat": lat, "lat_acc": lat_acc, "lat_rule": lat_rule, "lat_m": latm})
        # ---- yield ----
        if lon in YIELD_KIN and chain is not None:
            y = yield_check(cm, chain, agents, red, listed, gx, gy, sp, i)
            y["tl_data_at_t"] = len(fr[i]["traffic_lights"]) > 0
            y["stationary"] = lon == "stop_or_hold"
            rec["yield_m"] = y
            if y["yield"]:
                rec["lon_kin"] = lon
                rec["lon_kin_acc"] = list(lon_acc)
                rec["lon"] = "yield"
                rec["lon_acc"] = ["yield", lon]                 # {yield, kinematic primary}
                rec["lon_rule"] = "LY"
        elif lon in YIELD_KIN:
            rec["flags"].append("yield_unknown_no_chain")
        if rec["lon"] in ("stop_or_hold",) and rec["lat"] not in (None, "keep_lane"):
            rec["flags"].append("stop_lateral_collapsed")
            rec["lat_raw"] = rec["lat"]
            rec["lat"], rec["lat_acc"] = "keep_lane", ["keep_lane"]
        if rec["lat"] is not None:                                   # combined acceptable = legal pairs only
            pairs = [f"{a}+{b}" for a in rec["lon_acc"] for b in rec["lat_acc"] if a != "stop_or_hold" or b == "keep_lane"]
            assert f"{rec['lon']}+{rec['lat']}" in pairs and len(rec["lon_acc"]) <= 2 and len(rec["lat_acc"]) <= 3, rec
            rec["pair_acc"] = pairs
        out.append(rec)
    return out, dict(skips)


def lateral_maneuver(cm, chain, fr, loc, agents, gx, gy, gyaw, sp, i, dpsi3):
    """Lateral manoeuvre labelling (rules in the module header)."""
    n = len(gx)
    JH = list(range(i - HIST_FR, i))                                             # history frames t-1.5..t-0.5
    JX = list(range(i, min(n, i + max(FUT_FR + LC_PERSIST_FR, BORROW_RETURN_MAX_FR) + 1)))
    def frame_arrays(js):
        S, D, HW, H, END = [], [], [], [], []
        for j in js:
            s, d, hw, h, end = chain_frame(chain, gx[j], gy[j])
            S.append(s); D.append(d); HW.append(hw); H.append(h); END.append(end)
        return np.array(S), np.array(D), np.array(HW), H, END
    Sh, Dh, HWh, Hh, ENDh = frame_arrays(JH)
    S, D, HW, H, END = frame_arrays(JX)
    in_chain_x = [loc[j][0] in chain["set"] for j in JX]
    nW = FUT_FR + 1
    extra = {"d0": round(float(D[0]), 3), "hw0": round(float(HW[0]), 3)}
    if any(END[1:nW]):
        return None, None, "X_chain_end", extra
    if float(np.max(np.abs(D[:nW]))) > CHAIN_MISMATCH_M:
        return None, None, "X_chain_mismatch", extra
    # ---- RP1: does the chain explain the past?  RP3: lateral speed at t and baseline ----
    hist_ok = (not any(ENDh)) and bool(np.all(np.abs(Dh) <= HWh + HIST_TOL_M))
    vlat = float((D[0] - Dh[1]) / (2 * DT)) if not ENDh[1] else float("nan")
    d_base = float(np.mean([Dh[1], Dh[2], D[0]])) if not (ENDh[1] or ENDh[2]) else float(D[0])
    extra.update({"hist_ok": hist_ok, "vlat_t": None if vlat != vlat else round(vlat, 3), "d_base": round(d_base, 3),
                  "hist_max_out_m": round(float(np.max(np.abs(Dh) - HWh)), 3)})
    J = JX[:nW]
    in_chain = in_chain_x[:nW]
    kinds_x = [cm.elems[loc[j][0]]["kind"] if loc[j][0] else None for j in JX]
    kinds = kinds_x[:nW]
    kinds_h = [cm.elems[loc[j][0]]["kind"] if loc[j][0] else None for j in JH]

    def same_dir_other_lane(k):
        e, al = loc[J[k]]
        if e is None or e in chain["set"] or cm.elems[e]["kind"] != "lane":
            return False
        hl = CityMap.tangent(cm.elems[e]["line"], cm.elems[e]["line"].project(Point(gx[J[k]], gy[J[k]])))
        return abs(float(wrap(hl - H[k]))) < math.radians(ALIGN_DEG)

    # ---- recent lane change into the current lane (look back 2 s) ----
    recent = None
    e_now = loc[i][0]
    for back in range(1, LC_RECENT_FR + 1):
        eb = loc[i - back][0] if i - back >= 0 else None
        if eb and eb != e_now and eb in cm.neighbours(e_now):
            recent = "change_lane_left" if cm.elems[eb]["index"] > cm.elems[e_now]["index"] else "change_lane_right"
            break
    # ---- lane change ----
    for k in range(1, len(J)):
        if (k * DT) > LC_CROSS_MAX_S:
            break
        if not in_chain[k] and same_dir_other_lane(k) and abs(D[k]) > HW[k]:
            sgn = 1 if D[k] > 0 else -1
            q_end = min(len(JX) - 1, k + LC_PERSIST_FR)
            q_last = min(len(JX) - 1, max(q_end, len(J) - 1))
            stay = all((not in_chain_x[q]) and (np.sign(D[q]) == sgn) and abs(D[q]) > HW[q] - 0.3 and not END[q]
                       for q in range(k, q_last + 1))
            if not (stay and len(JX) - 1 - k >= LC_STAY_FR and kinds[k - 1] == "lane"):
                break
            d = "change_lane_left" if sgn > 0 else "change_lane_right"
            extra.update({"t_cross_s": k * DT, "d_end": round(float(D[len(J) - 1]), 2),
                          "multi_lane": bool(abs(D[len(J) - 1]) > 3 * HW[len(J) - 1] + 0.5)})
            if q_end < k + LC_PERSIST_FR:
                extra["persist_truncated"] = True
            if not hist_ok:                                                         # RP1
                return None, None, "X_chain_history", extra
            # P2: exit-lane choice right after a junction
            d_ref = float(Dh[0]) if not ENDh[0] else float(D[0])
            all_k = kinds_h + kinds_x                                               # index 0 = t-1.5 s
            DA = list(Dh) + list(D)
            kx = HIST_FR + k                                                        # crossing index in DA
            kc = max([q for q in range(0, kx) if all_k[q] == "conn"], default=None)
            onset = kx
            while onset > 0 and (DA[onset] - DA[onset - 1]) * sgn / DT >= LC_ONSET_VLAT:
                onset -= 1
            extra["lc_onset_t"] = (onset - HIST_FR) * DT
            if kc is not None:
                extra["lc_time_on_exit_lane_s"] = (kx - kc - 1) * DT
            short_exit = kc is not None and kx - kc - 1 < LC_EXIT_MIN_FR
            if short_exit:                                                          # P2: exit-lane choice?
                ce = loc[(JH + JX)[kc]][0]
                appr = max([cm.elems[q]["hw"] for q in cm.elems[ce]["pred"]], default=0.0) if ce in cm.elems else 0.0
                extra["lc_approach_hw"] = round(appr, 3)
                if appr > LC_WIDE_HW:
                    return None, None, "X_lc_junction_exit", extra
            # heading-integrated lateral shift from the onset to the settle frame (recorded; P3 diagnostics)
            JA, HA = JH + JX, list(Hh) + list(H)
            q_set = HIST_FR + q_last
            kin_lc = 0.0
            for q in range(onset, q_set):
                ds = math.hypot(gx[JA[q + 1]] - gx[JA[q]], gy[JA[q + 1]] - gy[JA[q]])
                psi = gyaw[JA[q]] + float(wrap(gyaw[JA[q + 1]] - gyaw[JA[q]])) / 2
                hq = HA[q] + float(wrap(HA[q + 1] - HA[q])) / 2
                kin_lc += ds * math.sin(float(wrap(psi - hq)))
            extra["lc_kin_shift_m"] = round(kin_lc, 3)
            extra["lc_proj_shift_m"] = round(float(DA[q_set] - DA[onset]), 3)
            # P1: net displacement and lateral speed
            d_settle = float(np.median(D[max(k, q_last - 2):q_last + 1]))
            net = abs(d_settle - d_ref)
            DD = np.concatenate([Dh, D[:q_last + 1]])
            rate = float(np.max(np.abs(DD[2:] - DD[:-2]) / (2 * DT))) if len(DD) > 2 else 0.0
            need = max(LC_NET_MIN_M, float(HW[0]))
            extra.update({"lc_net_m": round(net, 2), "lc_net_need_m": round(need, 2), "lc_peak_rate": round(rate, 2)})
            if net < need or rate < LC_MIN_RATE:
                return None, None, "X_lc_weak_shift", extra
            acc = [d] if (k * DT <= LC_CROSS_SURE_S and HW[0] <= LC_WIDE_HW and not short_exit) else [d, "keep_lane"]
            rule = "T2" if acc == [d] else "T2~"
            if HW[0] > LC_WIDE_HW:
                extra["wide_lane"] = True
            if sp[i] < LC_STANDSTILL_V:
                extra["lc_from_standstill"] = True
            # P3 / S11: coming back to the original lane before t+12 s
            rk = next((q for q in range(q_last + 1, len(JX)) if abs(D[q]) < HW[q] - 0.3 and not END[q]), None)
            if rk is not None:                                                      # centre back well inside the original lane
                st = next((q for q in range(0, k + 1) if (D[q] - D[0]) * sgn >= 0.25), k)
                nud_, bor_ = find_obstacles(chain, agents, JX, S, D, st, rk, sgn, float(np.max(sp[JX[st]:JX[rk] + 1])), d_base)
                extra.update({"s11_return_t": rk * DT, "lc_dwell_s": (rk - k) * DT})
                if bor_:
                    acc = acc + [f"borrow_{'left' if sgn > 0 else 'right'}"]
                    rule = rule + "+B"
                elif (rk - k) * DT < LC_MIN_DWELL_S:
                    return None, None, "X_lc_returned", extra                       # P3
            return d, acc, rule, extra
    # ---- excursion analysis (nudge / borrow) ----
    Dx, HWx, Sx = D, HW, S
    D, HW, S = D[:nW], HW[:nW], S[:nW]
    moving = (vlat == vlat) and abs(vlat) >= STEADY_VLAT
    if moving and not ENDh[0]:                                                      # RP3: already moving at t ->
        d_base = float(Dh[0])                                                       # baseline before the motion (t-1.5 s)
        extra["d_base_pre_motion"] = round(d_base, 3)
    delta = D - d_base                                                              # RP3: baseline over t-1..t
    kpk = int(np.argmax(np.abs(delta)))
    peak = float(delta[kpk])
    sgn = 1 if peak > 0 else -1
    start_k = next((k for k in range(len(J)) if delta[k] * sgn >= 0.25), None)      # RP5: same direction as the peak
    ret_k = None
    if kpk > 0:
        tol = max(RETURN_TOL, RETURN_FRAC * abs(peak))
        ret_k = next((k for k in range(kpk + 1, len(J)) if abs(delta[k]) <= tol and in_chain[k]), None)
    ov_base = abs(d_base) + EGO_HALF_W - HW[0]
    overlap = float(abs(D[kpk]) + EGO_HALF_W - HW[kpk])
    eff_overlap = overlap - max(0.0, ov_base)                                        # RP6
    max_overlap = float(np.max(np.abs(D) + EGO_HALF_W - HW))
    extra.update({"exc_peak_m": round(peak, 3), "exc_peak_t": kpk * DT, "body_over_line_m": round(overlap, 3),
                  "eff_body_over_line_m": round(eff_overlap, 3),
                  "exc_start_t": None if start_k is None else start_k * DT, "exc_return_t": None if ret_k is None else ret_k * DT})
    if abs(peak) < KEEP_EXC:
        if recent:
            return "keep_lane", ["keep_lane", recent], "T3r", extra
        return "keep_lane", ["keep_lane"], "T3", extra
    shaped = start_k is not None and start_k * DT <= EXC_START_MAX_S and ret_k is not None
    on_lanes = shaped and all(kinds[q] == "lane" for q in range(start_k, ret_k + 1))
    extra["max_body_over_line_m"] = round(max_overlap, 3)
    if not shaped:
        if recent:
            return "keep_lane", ["keep_lane", recent], "T3r", extra
        if abs(peak) < NUDGE_MIN or max_overlap <= NUDGE_MAX_OVERLAP or (abs(peak) < DRIFT_MAX_PEAK and max_overlap < BORROW_MIN_OVERLAP):
            return "keep_lane", ["keep_lane"], "T3d", extra
        long_ok = False
        if start_k is not None and start_k * DT <= EXC_START_MAX_S and max_overlap >= BORROW_MIN_OVERLAP and not any(END[nW:]):
            tol = max(RETURN_TOL, RETURN_FRAC * abs(peak))
            rk = next((k for k in range(nW, len(JX)) if abs(Dx[k] - d_base) <= tol and in_chain_x[k]), None)
            if rk is not None:
                J = JX[:rk + 1]
                D, HW, S = Dx[:rk + 1], HWx[:rk + 1], Sx[:rk + 1]
                kinds = kinds_x[:rk + 1]
                delta = D - d_base
                kpk = int(np.argmax(np.abs(delta)))
                peak = float(delta[kpk])
                sgn = 1 if peak > 0 else -1
                ret_k = rk
                overlap = float(abs(D[kpk]) + EGO_HALF_W - HW[kpk])
                eff_overlap = overlap - max(0.0, ov_base)
                on_lanes = all(kinds[q] == "lane" for q in range(start_k, ret_k + 1))
                long_ok = eff_overlap >= BORROW_MIN_OVERLAP and abs(peak) >= BORROW_MIN_REL_PEAK and np.sign(D[kpk] - d_base) == sgn
                extra.update({"long_borrow": True, "exc_return_t": ret_k * DT, "exc_peak_m": round(peak, 3),
                              "body_over_line_m": round(overlap, 3), "eff_body_over_line_m": round(eff_overlap, 3)})
        if not long_ok:
            return None, None, "X_unreturned_shift", extra
    if not on_lanes:
        if max_overlap <= NUDGE_MAX_OVERLAP:
            return "keep_lane", ["keep_lane"], "T3j", extra
        return None, None, "X_excursion_in_junction", extra
    # ---- manoeuvre preconditions ----
    if not hist_ok:                                                                 # RP1
        return None, None, "X_chain_history", extra
    if vlat != vlat or (moving and np.sign(vlat) != sgn):                           # RP3: motion at t in the other direction
        if recent:                                                                  # = return phase of something earlier
            return "keep_lane", ["keep_lane", recent], "T3r", extra
        return None, None, "X_lateral_motion_at_t", extra
    # RP2b: the projected shift must show in the ego's own heading relative to the lane
    proj = float(D[kpk] - D[0])
    if abs(proj) >= KIN_MIN_SHIFT:
        kin = 0.0
        for q in range(kpk):
            ds = math.hypot(gx[J[q + 1]] - gx[J[q]], gy[J[q + 1]] - gy[J[q]])
            psi = gyaw[J[q]] + float(wrap(gyaw[J[q + 1]] - gyaw[J[q]])) / 2
            hq = H[q] + float(wrap(H[q + 1] - H[q])) / 2
            kin += ds * math.sin(float(wrap(psi - hq)))
        extra["kin_shift_m"] = round(kin, 3)
        if kin * proj <= 0 or abs(kin) < KIN_MIN_FRAC * abs(proj):
            return None, None, "X_geometry_artifact", extra
    # RP2a: excursion across a lane-element change with a large half-width jump (map element boundary artefact)
    e_lo = chain_elem_at(chain, S[max(0, start_k - 2)])
    e_hi = chain_elem_at(chain, S[ret_k])
    jumps = [abs(chain["hw"][q + 1] - chain["hw"][q]) for q in range(e_lo, e_hi)]
    extra["seg_hw_jump"] = round(max(jumps), 3) if jumps else 0.0              # recorded only (RP2)
    v_ego = float(np.max(sp[J[start_k]:J[ret_k] + 1]))
    nud, bor = find_obstacles(chain, agents, J, S, D, start_k, ret_k, sgn, v_ego, d_base, kpk)
    extra.update({"obs_nudge_classes": nud, "obs_borrow_classes": bor})
    side = "left" if sgn > 0 else "right"
    if eff_overlap >= BORROW_MIN_OVERLAP and abs(peak) >= BORROW_MIN_REL_PEAK:      # RP6
        btype = sorted({("same_dir" if loc[J[q]][1] == "aligned" else loc[J[q]][1] or "off_lane")
                        for q in range(start_k, ret_k + 1) if loc[J[q]][0] not in chain["set"]})
        extra["borrowed_lane_type"] = btype
        if bor:
            return f"borrow_{side}", [f"borrow_{side}"], "T5L" if extra.get("long_borrow") else "T5", extra
        return None, None, "X_borrow_no_obstacle", extra
    if extra.get("long_borrow"):
        return None, None, "X_unreturned_shift", extra
    if abs(peak) >= NUDGE_MIN:
        if eff_overlap > NUDGE_MAX_OVERLAP:
            if bor or nud:
                return f"nudge_{side}", [f"nudge_{side}", f"borrow_{side}"], "T4~T5", extra
            return None, None, "X_nudge_no_obstacle", extra
        if nud:
            if abs(peak) >= NUDGE_WIDE_PEAK:                                        # RP7
                return f"nudge_{side}", [f"nudge_{side}", f"borrow_{side}"], "T4w", extra
            return f"nudge_{side}", [f"nudge_{side}"], "T4", extra
        return None, None, "X_nudge_no_obstacle", extra
    if nud or (eff_overlap > NUDGE_MAX_OVERLAP and bor):
        return "keep_lane", ["keep_lane", f"nudge_{side}"], "T3~T4", extra
    return "keep_lane", ["keep_lane"], "T3", extra


def find_obstacles(chain, agents, J, S, D, start_k, ret_k, sgn, v_ego, d_base, kpk=None):
    """RP4. Nudge object: alongside the ego within +-2 s of the peak, on the side opposite to the shift
    relative to the ego at that moment, gap to the ego body <= 1.5 m (road users) / 1.0 m (static), static objects
    reaching within 0.3 m of the lane line, barrier boxes > 6 m excluded, being passed.  Borrow object: centre in the
    original lane, slow, and alongside the ego while the ego is out (>= half the peak shift)."""
    if kpk is None:
        kpk = int(np.argmax(np.abs(np.asarray(D[:ret_k + 1]) - d_base)))
    peak = abs(float(D[kpk] - d_base))
    obs_nudge, obs_borrow = set(), set()
    for q in range(start_k, ret_k + 1):
        near_peak = abs(q - kpk) <= PEAK_WIN_FR
        out = abs(float(D[q] - d_base)) >= 0.5 * peak
        if not (near_peak or out):
            continue
        for tok, (name, ax, ay, ayaw, L, W, vx, vy) in agents[J[q]].items():
            if name not in OBST_CLASSES:
                continue
            if name == "barrier" and max(L, W) > BARRIER_MAX_LEN:
                continue
            s_o, d_o, hw_o, h_o, end_o = chain_frame(chain, ax, ay)
            if end_o:
                continue
            alongside = abs(s_o - S[q]) <= EGO_LEN / 2 + max(L, W) / 2 + ALONG_PAD
            if not alongside:
                continue
            he = lateral_half_extent(L, W, float(wrap(ayaw - h_o)))
            v_o = math.hypot(vx, vy)
            static = name not in AGENT_CLASSES
            gap = abs(d_o - D[q]) - he - EGO_HALF_W
            if (near_peak and (d_o - D[q]) * sgn < 0 and gap <= (OBS_GAP_STATIC if static else OBS_GAP_AGENT)
                    and (not static or abs(d_o) - he <= hw_o + STATIC_LANE_PAD)
                    and v_o <= max(BORROW_OBS_SLOW, v_ego - PASS_DV)):
                obs_nudge.add(name)
            if out and abs(d_o) <= hw_o and v_o <= max(BORROW_OBS_SLOW, 0.5 * v_ego):
                obs_borrow.add(name)
    return sorted(obs_nudge), sorted(obs_borrow)


def agent_lane_heading(cm, x, y, motion_yaw):
    """Direction of the map lane / connector that contains (x, y) and is aligned (< 60 deg) with the agent's motion."""
    p = Point(x, y)
    best = None
    for g in cm.tree.query(p, predicate="intersects"):
        e = cm.elems[cm.tree_ids[g]]
        h = CityMap.tangent(e["line"], e["line"].project(p))
        dh = abs(float(wrap(motion_yaw - h)))
        if dh < math.radians(60) and (best is None or dh < best[0]):
            best = (dh, h)
    return None if best is None else best[1]


def yield_check(cm, chain, agents, red, listed, gx, gy, sp, i):
    """Yield check (YP1-YP4, see the module header)."""
    n = len(gx)
    v0 = float(sp[i])
    s0, d0, _, _, _ = chain_frame(chain, gx[i], gy[i])
    Lc = min(CORRIDOR_MAX, max(CORRIDOR_MIN, 10.0 + 4.0 * v0))
    s_end = s0 + Lc
    # YP1: red light for the ego's own movement through the next junction, at any frame t..t+4 s
    red_ahead, red_via = False, None
    qmax = min(n - 1, i + YIELD_LOOK_FR)
    for eid, b in zip(chain["elems"], chain["bounds"]):
        e = cm.elems[eid]
        if e["kind"] != "conn" or b < s0 or b - e["line"].length > s0 + RED_LOOK_M:
            continue
        sib = set()
        for ap in e["pred"]:
            sib |= {cm.elems[c]["fid"] for c in cm.elems[ap]["succ"] if c in cm.elems and cm.elems[c]["kind"] == "conn"}
        for q in range(i, min(n - 1, i + RED_WINDOW_FR) + 1):
            if e["fid"] in red[q]:
                red_ahead, red_via = True, f"chain@{(q - i) * DT}"
                break
            if e["fid"] not in listed[q] and sib & red[q]:
                red_ahead, red_via = True, f"sibling@{(q - i) * DT}"
                break
        if red_ahead:
            break
    # tracks of moving road users over t..t+6 s in the chain frame
    tracks = defaultdict(list)
    for q in range(i, min(n - 1, i + YIELD_TRACK_FR) + 1):
        for tok, (name, ax, ay, ayaw, L, W, vx, vy) in agents[q].items():
            if name in AGENT_CLASSES:
                tracks[tok].append(q)
    best, reasons, detail = None, defaultdict(int), []
    for q in range(i, qmax + 1):
        s_e, _, _, _, _ = chain_frame(chain, gx[q], gy[q])
        cand, leads = [], []
        for tok, (name, ax, ay, ayaw, L, W, vx, vy) in agents[q].items():
            if name not in AGENT_CLASSES:
                continue
            s_o, d_o, _, h_o, end_o = chain_frame(chain, ax, ay)
            if end_o or not (s_e + 0.5 <= s_o <= s_end):
                continue
            he = lateral_half_extent(L, W, float(wrap(ayaw - h_o)))
            if abs(d_o) - he > CORRIDOR_HALF:
                continue
            v_o = math.hypot(vx, vy)
            mv = math.atan2(vy, vx) if v_o >= AGENT_MOVING else ayaw
            rel_motion = abs(math.degrees(float(wrap(mv - h_o))))
            if name == "vehicle" and v_o <= LEAD_MAX_V and (rel_motion < LEAD_MAX_DEG or v_o < AGENT_MOVING):
                leads.append(s_o)                                                   # YP2: slow / stopped vehicle ahead in the corridor
            if v_o >= AGENT_MOVING and s_o >= s_e + 2.0:
                cand.append((tok, name, s_o, d_o, h_o, v_o, mv, rel_motion))
        for tok, name, s_o, d_o, h_o, v_o, mv, rel_motion in cand:
            # YP4: crossing judged on the agent's own lane direction (vehicles) and on its track reaching the ego path
            dd, gaps = [], []
            for qq in tracks.get(tok, []):
                _, ax2, ay2, ayaw2, L2, W2, _, _ = agents[qq][tok]
                s2, d2, _, h2, e2 = chain_frame(chain, ax2, ay2)
                if not e2:
                    dd.append(d2)
                    gaps.append(abs(d2) - lateral_half_extent(L2, W2, float(wrap(ayaw2 - h2))))
            # reaches the ego's own swept width (body overlap) or crosses the ego path centre line
            reaches = bool(dd) and (min(gaps) <= EGO_HALF_W or (min(dd) < 0 < max(dd)))
            if name == "vehicle":
                lh = agent_lane_heading(cm, *agents[q][tok][1:3], mv)
                if lh is None:
                    ang = abs(math.degrees(float(wrap(mv - h_o))))
                    crossing = CROSS_MIN_DEG <= ang <= CROSS_MAX_DEG and reaches
                else:
                    ang = abs(math.degrees(float(wrap(lh - h_o))))                 # its lane vs the ego lane at that point
                    dev = abs(math.degrees(float(wrap(mv - lh)))) if v_o >= AGENT_MOVING else 0.0
                    crossing = (CROSS_MIN_DEG <= ang <= CROSS_MAX_DEG or dev >= OWN_LANE_DEV_DEG) and reaches
            else:
                ang = rel_motion
                crossing = abs(v_o * math.sin(math.radians(rel_motion))) >= VRU_LAT_SPEED and reaches
            if not crossing:
                reasons["not_crossing"] += 1
                if len(detail) < 6:
                    detail.append([name, (q - i) * DT, "not_crossing", round(ang, 1), bool(reaches), round(min(abs(x) for x in dd), 2) if dd else None])
                continue
            if any(s_l < s_o - 1.0 for s_l in leads if abs(s_l - s_o) > 0.5):         # YP2: crosser beyond a slow lead vehicle
                reasons["behind_lead"] += 1
                if len(detail) < 6:
                    detail.append([name, (q - i) * DT, "behind_lead", round(ang, 1)])
                continue
            # YP3: the ego must actually respond (slow down or keep waiting) and, if waiting, move off later
            t_enter = (q - i) * DT
            if v0 < STOPPED_V:
                hold = all(sp[qq] < STOPPED_V for qq in range(i, min(n - 1, q + YIELD_HOLD_FR) + 1))
                moves_off = any(sp[qq] >= 0.5 for qq in range(q + 1, min(n - 1, i + BORROW_RETURN_MAX_FR) + 1))
                ok = t_enter <= YIELD_STATIONARY_ENTER_S and hold and moves_off
            else:
                w = sp[i:min(n, q + YIELD_RESP_FR) + 1]
                ok = float(np.min(w)) <= max(STOPPED_V, v0 - YIELD_DECEL_DV) and float(sp[q]) <= v0 + 0.3
            if not ok:
                reasons["no_ego_response"] += 1
                if len(detail) < 6:
                    detail.append([name, t_enter, "no_ego_response", round(ang, 1)])
                continue
            best = {"agent": name, "t_enter_s": t_enter, "rel_heading_deg": round(ang, 1), "ahead_m": round(s_o - s_e, 1)}
            break
        if best:
            break
    return {"yield": bool(best) and not red_ahead, "red_light_ahead": red_ahead, "agent": best, "corridor_m": round(Lc, 1),
            "rejected": dict(reasons), "rejected_detail": detail, "red_via": red_via}
