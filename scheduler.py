"""
Station recommender used by the web app.

Classical pre-processing  ->  QUBO  ->  QAOA (qiskit-optimization).
Falls back to the plain classical ranking if qiskit is not installed.
"""

# named road positions L1..L12, 6 km apart
POSITIONS = {f"L{i}": (i - 1) * 6 for i in range(1, 13)}
LOCS = list(POSITIONS)

SLOTS = [
    {"name": "NOW (day)", "mult": 2.0, "delay": 0},      # instant, tariff doubled
    {"name": "LATER (night)", "mult": 1.0, "delay": 90},  # cheap, but you wait
]

W_DIST, W_ENERGY, W_WAIT = 0.6, 1.0, 0.8


def distance(v_loc, s_loc):
    """distance_mapping: |vehicle_location - station_location| in km."""
    return abs(POSITIONS[v_loc] - POSITIONS[s_loc])


def nearest_stations(vehicle, stations, top=3):
    """Top-3 stations with distance < distance_to_empty, ascending."""
    reach = [(distance(vehicle["loc"], s["loc"]), s["id"]) for s in stations
             if distance(vehicle["loc"], s["loc"]) < vehicle["dte"]]
    return sorted(reach)[:top]


def urgency(vehicle):
    return round(1.3 - min(vehicle["dte"], 40) / 40, 2)


def cost(vehicle, station, t):
    energy = station["cost"] * SLOTS[t]["mult"] * vehicle["dur"] / 60
    waiting = SLOTS[t]["delay"] / 60 * urgency(vehicle)
    travel = distance(vehicle["loc"], station["loc"])
    return round(W_DIST * travel / 6 + W_ENERGY * energy + W_WAIT * waiting, 3)


def _rival(me, cand, others, stations):
    """The other driver most likely to take one of my candidate plugs."""
    pool = []
    for o in others:
        mine = [s for _, s in nearest_stations(o, stations, 3) if s in cand]
        if mine:
            pool.append((o["dte"], o["dur"], o))
    pool.sort(key=lambda x: (x[0], x[1]))
    return pool[0][2] if pool else None


def _qaoa(fleet, cand_of, free, smap):
    from qiskit.primitives import Sampler
    from qiskit_algorithms import QAOA
    from qiskit_algorithms.optimizers import COBYLA
    from qiskit_optimization import QuadraticProgram
    from qiskit_optimization.algorithms import MinimumEigenOptimizer

    qp = QuadraticProgram("charging")
    obj = {}
    for v in fleet:
        for sid in cand_of[v["id"]]:
            for t in range(len(SLOTS)):
                name = f"x_{v['id']}_{sid}_{t}"
                qp.binary_var(name)
                obj[name] = cost(v, smap[sid], t)
    qp.minimize(linear=obj)

    for v in fleet:  # every car gets exactly one station+slot
        qp.linear_constraint({n: 1 for n in obj if n.startswith(f"x_{v['id']}_")},
                             "==", 1, f"one_{v['id']}")
    for sid in {s for c in cand_of.values() for s in c}:  # respect live available_slots
        for t in range(len(SLOTS)):
            group = [n for n in obj if n.endswith(f"_{sid}_{t}")]
            if len(group) > free.get(sid, 0):
                qp.linear_constraint({n: 1 for n in group}, "<=", free.get(sid, 0),
                                     f"cap_{sid}_{t}")

    qaoa = QAOA(sampler=Sampler(), optimizer=COBYLA(maxiter=60), reps=1)
    res = MinimumEigenOptimizer(qaoa).solve(qp)
    plan = {}
    for name, val in res.variables_dict.items():
        if val > 0.5:
            _, vid, sid, t = name.split("_")
            plan[vid] = (sid, int(t))
    qubits = qp.get_num_binary_vars()
    return plan, float(res.fval), qubits


def suggest(me, stations, others):
    """Return nearest_station list + suggested_station for one driver."""
    smap = {s["id"]: s for s in stations}
    near = nearest_stations(me, stations, 3)
    if not near:
        return {"nearest": [], "suggested": None, "engine": "-",
                "note": "No station within range. Call roadside assistance."}

    nearest_rows = [{
        "rank": i, "stationid": sid, "loc": smap[sid]["loc"], "km": d,
        "available_slots": smap[sid]["avail"], "total_slots": smap[sid]["total"],
        "charging_cost": smap[sid]["cost"], "range_left": me["dte"] - d,
    } for i, (d, sid) in enumerate(near, 1)]

    cand = [sid for _, sid in near[:2]]
    free = {sid: smap[sid]["avail"] for sid in smap}
    rival = _rival(me, cand, others, stations)
    fleet = [me] + ([rival] if rival else [])
    cand_of = {v["id"]: [s for _, s in nearest_stations(v, stations, 3)[:2]] for v in fleet}
    cand_of[me["id"]] = cand

    engine, objective, qubits, plan = "QAOA (qiskit)", None, None, None
    try:
        plan, objective, qubits = _qaoa(fleet, cand_of, free, smap)
    except Exception as exc:  # qiskit missing or solver failed -> classical ranking
        engine = f"classical fallback ({type(exc).__name__})"

    if not plan or me["id"] not in plan:
        engine = engine if plan is None else "classical fallback (no feasible qubit solution)"
        options = [(cost(me, smap[s], t), s, t) for s in cand for t in range(len(SLOTS))
                   if free[s] > 0] or [(cost(me, smap[s], t), s, t) for s in cand
                                       for t in range(len(SLOTS))]
        _, sid, t = min(options)
    else:
        sid, t = plan[me["id"]]

    st = smap[sid]
    suggested = {
        "stationid": sid, "loc": st["loc"], "km": distance(me["loc"], st["loc"]),
        "slot": SLOTS[t]["name"], "wait_min": SLOTS[t]["delay"],
        "rate": st["cost"], "multiplier": SLOTS[t]["mult"],
        "bill": round(st["cost"] * SLOTS[t]["mult"] * me["dur"] / 60, 2),
        "available_slots": st["avail"], "total_slots": st["total"],
        "range_left": me["dte"] - distance(me["loc"], st["loc"]),
        "score": cost(me, st, t),
    }
    return {
        "nearest": nearest_rows, "suggested": suggested, "engine": engine,
        "objective": objective, "qubits": qubits,
        "rival": (f"{rival['id']} ({rival['dte']} km left) wanted the same plug - "
                  f"solved jointly") if rival else "no competing vehicle right now",
        "options": [{"stationid": s, "slot": SLOTS[tt]["name"],
                     "score": cost(me, smap[s], tt)}
                    for s in cand for tt in range(len(SLOTS))],
    }
