"""
DRIVER MODE - "I am in the car, where do I charge?"
====================================================
You are ME-1. Tell it your distance_to_empty and your location (L1, L2, ...).
It shows the road, your reachable stations (top 3 nearest), and then runs QAOA
against the other EVs competing for the same plugs to pick your BEST station+slot.

Run:  python driver.py            (interactive, just press Enter for defaults)
      python driver.py 10 L1      (non-interactive)
"""

import sys

from qiskit.primitives import StatevectorSampler # Sampler
from qiskit_algorithms import QAOA
from qiskit_algorithms.optimizers import COBYLA
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.algorithms import MinimumEigenOptimizer

# =====================================================================
# THE WORLD  - named stops along one road
# =====================================================================
LOCATIONS = {"L1": 0, "L2": 3, "L3": 6, "L4": 9, "L5": 12, "L6": 15, "L7": 18, "L8": 21}

STATIONS = [
    {"id": "CS-A", "at": "L2", "total": 2, "avail": 1, "cost": 12},  # cost = rate per hour
    {"id": "CS-B", "at": "L3", "total": 3, "avail": 2, "cost": 7},
    {"id": "CS-C", "at": "L4", "total": 2, "avail": 2, "cost": 9},
    {"id": "CS-D", "at": "L6", "total": 2, "avail": 2, "cost": 6},
]

# other drivers already on the road, fighting you for the same plugs
RIVALS = [
    {"id": "EV-2", "dte": 8, "at": "L2", "dur": 20},
    {"id": "EV-3", "dte": 14, "at": "L3", "dur": 45},
    {"id": "EV-4", "dte": 11, "at": "L6", "dur": 30},
    {"id": "EV-5", "dte": 20, "at": "L6", "dur": 25},
    {"id": "EV-6", "dte": 9, "at": "L4", "dur": 60},
]

SLOTS = [
    {"name": "NOW  (day)", "mult": 2.0, "delay": 0},    # instant, but tariff is doubled
    {"name": "LATER(night)", "mult": 1.0, "delay": 90},  # cheap, but you wait 90 min
]

W_DIST, W_ENERGY, W_WAIT = 0.6, 1.0, 0.8
ME = "ME-1"
S = {s["id"]: s for s in STATIONS}


# =====================================================================
# CLASSICAL PRE-PROCESSING
# =====================================================================
def km(loc):
    return LOCATIONS[loc]


def distance(v, sid):
    """distance_mapping: |vehicle_location - station_location|."""
    return abs(km(v["at"]) - km(S[sid]["at"]))


def nearest_stations(v, top=3):
    """Top-3 stations you can actually REACH, nearest first."""
    return sorted((distance(v, s["id"]), s["id"]) for s in STATIONS
                  if distance(v, s["id"]) < v["dte"])[:top]


def urgency(v):
    return round(1.3 - v["dte"] / 25, 2)


def cost(v, sid, t):
    energy = S[sid]["cost"] * SLOTS[t]["mult"] * v["dur"] / 60
    waiting = SLOTS[t]["delay"] / 60 * urgency(v)
    return round(W_DIST * distance(v, sid) / 3 + W_ENERGY * energy + W_WAIT * waiting, 3)


# =====================================================================
# THE DASHBOARD  - what the driver sees
# =====================================================================
def battery_bar(dte, full=25):
    filled = max(1, round(10 * dte / full))
    return "[" + "#" * filled + "-" * (10 - filled) + f"] {dte} km to empty"


def road_map(me):
    stops = list(LOCATIONS)
    at_stop = {s["at"]: s["id"] for s in STATIONS}
    line1 = line2 = line3 = ""
    for stop in stops:
        tag = "YOU" if stop == me["at"] else ""
        line1 += f"{tag:<9}"
        line2 += f"{at_stop.get(stop, '') :<9}"
        line3 += f"{stop}/{km(stop)}km".ljust(9)
    reach = int(9 * sum(1 for s in stops if km(s) - km(me["at"]) < me["dte"] and km(s) >= km(me["at"])))
    offset = 9 * stops.index(me["at"])
    print("\n" + line1 + "\n" + line2)
    print("--o------" * len(stops))
    print(line3)
    print(" " * offset + "<" + "=" * max(0, reach - 2) + ">  you can reach this far "
          f"({me['dte']} km)")


# =====================================================================
# QUANTUM LAYER - QAOA picks your station AND your time slot
# =====================================================================
def contenders(me, cand):
    """Rivals that want one of YOUR candidate stations -> your real competition."""
    rank = []
    for r in RIVALS:
        overlap = [s for _, s in nearest_stations(r, 3) if s in cand]
        if overlap:
            rank.append((r["dte"], r["dur"], r))  # priority: least range, least duration
    return [r for _, _, r in sorted(rank, key=lambda x: (x[0], x[1]))[:1]]


def optimise(fleet, cand_of, free):
    qp = QuadraticProgram("who_charges_where")
    obj = {}
    for v in fleet:
        for sid in cand_of[v["id"]]:
            for t in range(len(SLOTS)):
                name = f"x_{v['id']}_{sid}_{t}"
                qp.binary_var(name)
                obj[name] = cost(v, sid, t)
    qp.minimize(linear=obj)

    for v in fleet:  # every car charges at exactly one place and time
        qp.linear_constraint({n: 1 for n in obj if n.startswith(f"x_{v['id']}_")},
                             "==", 1, f"one_{v['id']}")
    for sid in S:  # never oversubscribe a station-slot
        for t in range(len(SLOTS)):
            group = [n for n in obj if n.endswith(f"_{sid}_{t}")]
            if len(group) > free[(sid, t)]:
                qp.linear_constraint({n: 1 for n in group}, "<=", free[(sid, t)],
                                     f"cap_{sid}_{t}")

    qaoa = QAOA(sampler=StatevectorSampler(), # Sampler(), 
                optimizer=COBYLA(maxiter=100), reps=2)
    return MinimumEigenOptimizer(qaoa).solve(qp)


# =====================================================================
# MAIN
# =====================================================================
def ask():
    args = sys.argv[1:]
    if len(args) >= 2:
        return int(args[0]), args[1].upper()
    try:
        dte = input("Your distance_to_empty in km [10]: ").strip() or "10"
        loc = (input(f"Your location {list(LOCATIONS)} [L1]: ").strip() or "L1").upper()
    except EOFError:
        dte, loc = "10", "L1"
    return int(dte), loc


def main():
    dte, loc = ask()
    if loc not in LOCATIONS:
        sys.exit(f"unknown location {loc}, pick one of {list(LOCATIONS)}")
    me = {"id": ME, "dte": dte, "at": loc, "dur": 40}

    print("\n" + "=" * 70)
    print(f"  DRIVER: {ME}   parked at {loc} ({km(loc)} km mark)")
    print(f"  BATTERY: {battery_bar(dte)}")
    print("=" * 70)
    road_map(me)

    # --- step 1: classical filter, nearest_station top 3 -------------
    near = nearest_stations(me, 3)
    print("\n" + "-" * 70)
    print("STEP 1 (classical)  NEAREST STATIONS YOU CAN REACH")
    print("-" * 70)
    if not near:
        sys.exit("\n  !! No station within range. Call roadside assistance.")
    print(f"  {'#':<3}{'station':<8}{'at':<6}{'distance':>9}{'free now':>10}{'rate/h':>8}"
          f"{'range left after':>18}")
    for i, (d, sid) in enumerate(near, 1):
        st = S[sid]
        print(f"  {i:<3}{sid:<8}{st['at']:<6}{str(d)+' km':>9}"
              f"{str(st['avail'])+'/'+str(st['total']):>10}{st['cost']:>8}"
              f"{str(dte - d)+' km':>18}")
    out = [s["id"] for s in STATIONS if s["id"] not in [x[1] for x in near]]
    if out:
        print(f"  (out of range / too far: {', '.join(out)})")

    cand = [sid for _, sid in near[:2]]

    # --- step 2: who else wants these plugs --------------------------
    rivals = contenders(me, cand)
    print("\n" + "-" * 70)
    print("STEP 2 (classical)  WHO ELSE IS HEADING TO THE SAME PLUGS")
    print("-" * 70)
    for r in rivals:
        print(f"  {r['id']} at {r['at']}: {r['dte']} km left, needs {r['dur']} min "
              f"-> competes for {[s for _, s in nearest_stations(r, 3) if s in cand]}")
    if not rivals:
        print("  nobody - the road is yours")

    # --- step 3: quantum decides -------------------------------------
    fleet = [me] + rivals
    cand_of = {v["id"]: [s for _, s in nearest_stations(v, 3)[:2]] for v in fleet}
    free = {(s["id"], t): s["avail"] for s in STATIONS for t in range(len(SLOTS))}
    print("\n" + "-" * 70)
    print("STEP 3 (quantum)  QAOA SOLVES YOU + RIVALS TOGETHER")
    print("-" * 70)
    print(f"  cars in the problem: {[v['id'] for v in fleet]}")
    print(f"  your options: {cand_of[ME]} x {[s['name'].strip() for s in SLOTS]}")
    result = optimise(fleet, cand_of, free)
    print(f"  QAOA objective = {result.fval:.3f}   status = {result.status.name}")

    plan = {}
    for name, val in result.variables_dict.items():
        if val > 0.5:
            _, vid, sid, t = name.split("_")
            plan[vid] = (sid, int(t))

    # --- step 4: the recommendation card ------------------------------
    sid, t = plan[ME]
    st, slot = S[sid], SLOTS[t]
    bill = round(st["cost"] * slot["mult"] * me["dur"] / 60, 2)
    d = distance(me, sid)
    print("\n" + "=" * 70)
    print("  >>> GO TO " + sid + " <<<")
    print("=" * 70)
    print(f"  drive        : {d} km to {st['at']}  (you arrive with {dte - d} km to spare)")
    print(f"  charge at    : {slot['name'].strip()}   waiting {slot['delay']} min")
    print(f"  plug time    : {me['dur']} min at {st['cost']} x{slot['mult']:g} per hour")
    print(f"  you pay      : {bill}")
    print(f"  why not #2   : " + ", ".join(
        f"{s}={cost(me, s, tt):.2f}" for s in cand_of[ME] for tt in range(len(SLOTS))
    ) + "  <- QAOA minimises this jointly, not just for you")
    for r in rivals:
        rs, rt = plan[r["id"]]
        print(f"  meanwhile    : {r['id']} was routed to {rs} {SLOTS[rt]['name'].strip()} "
              f"so you both get a plug")
    print("=" * 70)


if __name__ == "__main__":
    main()