"""
EV Charging Scheduler - Hybrid Quantum-Classical (QAOA, Qiskit)
================================================================
Decides WHERE (station) and WHEN (day/night slot) each EV charges,
minimising energy cost + waiting time + travel, under station capacity.

Run:  pip install -r requirements.txt
      python code.py
"""

import os

from qiskit.primitives import StatevectorSampler #Sampler
from qiskit_algorithms import QAOA
from qiskit_algorithms.optimizers import COBYLA
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit_optimization.converters import QuadraticProgramToQubo

# =====================================================================
# 1. SAMPLE DATA  (loc = named position on one road, see POSITIONS)
# =====================================================================
# every position P* sits at a known km mark along the road
POSITIONS = {"P1": 10, "P2": 15, "P3": 22, "P4": 35, "P5": 40, "P6": 48,
             "P7": 55, "P8": 60, "P9": 68, "P10": 74, "P11": 85, "P12": 90}

VEHICLES = [
    {"id": "EV-1", "dte": 18, "loc": "P1", "dur": 30},   # dte = distance_to_empty (km)
    # {"id": "EV-2", "dte": 45, "loc": "P3", "dur": 45},   # dur = charging_duration (min)
    {"id": "EV-3", "dte": 12, "loc": "P4", "dur": 20},
    # {"id": "EV-4", "dte": 60, "loc": "P6", "dur": 60},
    {"id": "EV-5", "dte": 25, "loc": "P7", "dur": 40},
    # {"id": "EV-6", "dte": 33, "loc": "P9", "dur": 25},
    # {"id": "EV-7", "dte": 15, "loc": "P10", "dur": 50},
    # {"id": "EV-8", "dte": 50, "loc": "P12", "dur": 35},
]
STATIONS = [
    {"id": "CS-A", "loc": "P2", "total": 3, "avail": 2, "cost": 10},  # cost per hour
    {"id": "CS-B", "loc": "P5", "total": 2, "avail": 1, "cost": 7},
    {"id": "CS-C", "loc": "P8", "total": 3, "avail": 2, "cost": 12},
    {"id": "CS-D", "loc": "P11", "total": 2, "avail": 2, "cost": 8},
]
# optional "time" parameter: day tariff x2, night is cheap but you wait for it
SLOTS = [
    {"name": "day", "mult": 2.0, "delay": 0},
    {"name": "night", "mult": 1.0, "delay": 90},
]

USE = ["EV-1", "EV-3", "EV-5"] #, "EV-6", "EV-7", "EV-8"]  # subset actually scheduled
W_DIST, W_ENERGY, W_WAIT = 0.6, 1.0, 0.8               # objective weights
K_CAND, BATCH, REPS = 2, 2, 2                          # 2 EVs x 2 stations x 2 slots = 8 vars

V = {v["id"]: v for v in VEHICLES}
S = {s["id"]: s for s in STATIONS}


# =====================================================================
# 2. CLASSICAL PRE-PROCESSING
# =====================================================================
# distance_mapping: (vehicle_location, station_location) -> |v_km - s_km|
DISTANCE_MAP = {(v["loc"], s["loc"]): abs(POSITIONS[v["loc"]] - POSITIONS[s["loc"]])
                for v in VEHICLES for s in STATIONS}


def distance(vid, sid):
    return DISTANCE_MAP[(V[vid]["loc"], S[sid]["loc"])]


def nearest_stations(vid, top=3):
    """Top-3 stations with distance < distance_to_empty, ascending."""
    return sorted((distance(vid, s["id"]), s["id"]) for s in STATIONS
                  if distance(vid, s["id"]) < V[vid]["dte"])[:top]


def urgency(vid):
    """Less range left => waiting hurts more."""
    return round(1.2 - V[vid]["dte"] / max(v["dte"] for v in VEHICLES), 3)


def cost(vid, sid, t):
    """Scalar cost of charging vid at station sid in slot t."""
    energy = S[sid]["cost"] * SLOTS[t]["mult"] * V[vid]["dur"] / 60
    waiting = SLOTS[t]["delay"] / 60 * urgency(vid)
    return round(W_DIST * distance(vid, sid) / 10 + W_ENERGY * energy + W_WAIT * waiting, 3)


NEAREST = {vid: nearest_stations(vid) for vid in USE}
CAND = {vid: [s for _, s in lst[:K_CAND]] for vid, lst in NEAREST.items()}
# priority: least distance_to_empty first, then least charging_duration
ORDER = [v["id"] for v in sorted((V[i] for i in USE), key=lambda v: (v["dte"], v["dur"]))
         if CAND[v["id"]]]
STRANDED = [vid for vid in USE if not CAND[vid]]


# =====================================================================
# 3. OPTIMISATION MODEL  ->  QUBO  ->  QAOA
# =====================================================================
def build_program(batch, free_slots):
    """Binary x[v,s,t]; one-hot per vehicle; capacity per station-slot."""
    qp = QuadraticProgram("ev_charging")
    obj = {}
    for vid in batch:
        for sid in CAND[vid]:
            for t in range(len(SLOTS)):
                name = f"x_{vid}_{sid}_{t}"
                qp.binary_var(name)
                obj[name] = cost(vid, sid, t)
    qp.minimize(linear=obj)

    for vid in batch:
        qp.linear_constraint({n: 1 for n in obj if n.startswith(f"x_{vid}_")},
                             "==", 1, f"one_{vid}")

    for sid in S:
        for t in range(len(SLOTS)):
            group = [n for n in obj if n.endswith(f"_{sid}_{t}")]
            if len(group) > free_slots[(sid, t)]:  # skip constraints that cannot be broken
                qp.linear_constraint({n: 1 for n in group}, "<=", free_slots[(sid, t)],
                                     f"cap_{sid}_{t}")
    return qp


def solve_with_qaoa(qp, history):
    qaoa = QAOA(sampler=StatevectorSampler(), #Sampler(), 
                optimizer=COBYLA(maxiter=100), reps=REPS,
                callback=lambda *a: history.append(a[2]))
    return MinimumEigenOptimizer(qaoa).solve(qp)


# =====================================================================
# 4. HYBRID PIPELINE
# =====================================================================
def row(vid, sid, t, extra_wait=0):
    return {"vehicle": vid, "station": sid, "slot": SLOTS[t]["name"], "t": t,
            "km": distance(vid, sid), "dur": V[vid]["dur"],
            "cost": round(S[sid]["cost"] * SLOTS[t]["mult"] * V[vid]["dur"] / 60, 2),
            "wait": SLOTS[t]["delay"] + extra_wait}


def greedy_baseline():
    free = {(s["id"], t): s["avail"] for s in STATIONS for t in range(len(SLOTS))}
    out = []
    for vid in ORDER:
        opts = [(cost(vid, s, t), s, t) for s in CAND[vid] for t in range(len(SLOTS))
                if free[(s, t)] > 0]
        if not opts:
            out.append(row(vid, CAND[vid][0], 1, extra_wait=60))
            continue
        _, sid, t = min(opts)
        free[(sid, t)] -= 1
        out.append(row(vid, sid, t))
    return out


def run():
    print("=" * 74, "CLASSICAL PRE-PROCESSING", "=" * 74, sep="\n")
    print("stations: " + ", ".join(f"{s['id']}@{s['loc']}({POSITIONS[s['loc']]}km)"
                                   for s in STATIONS))
    for vid in USE:
        top3 = ", ".join(f"{s}@{S[s]['loc']}({d}km)" for d, s in NEAREST[vid]) or "NONE REACHABLE"
        print(f"{vid}@{V[vid]['loc']:<3}: range={V[vid]['dte']:>3}km dur={V[vid]['dur']:>3}min "
              f"urgency={urgency(vid):.2f} | nearest_station -> [{top3}]")
    print(f"\npriority order (least range, then least duration): {ORDER}")

    free = {(s["id"], t): s["avail"] for s in STATIONS for t in range(len(SLOTS))}
    batches = [ORDER[i:i + BATCH] for i in range(0, len(ORDER), BATCH)]
    schedule, history, last = [], [], None

    print("\n" + "=" * 74, "QUANTUM LAYER - QAOA PER BATCH", "=" * 74, sep="\n")
    for i, batch in enumerate(batches, 1):
        qp = build_program(batch, free)
        qubits = QuadraticProgramToQubo().convert(qp).get_num_binary_vars()
        print(f"\nbatch {i} {batch}: {qp.get_num_binary_vars()} decision vars "
              f"-> {qubits} qubits (incl. slack), reps={REPS}")
        result = solve_with_qaoa(qp, history)
        print(f"  objective={result.fval:.3f}  status={result.status.name}")
        last = (qp, result)

        for name, val in result.variables_dict.items():
            if val > 0.5:
                _, vid, sid, t = name.split("_")
                t = int(t)
                if free[(sid, t)] <= 0:  # safety net: capacity used up by an earlier batch
                    opts = [(cost(vid, s, k), s, k) for s in CAND[vid]
                            for k in range(len(SLOTS)) if free[(s, k)] > 0]
                    if opts:
                        _, sid, t = min(opts)
                free[(sid, t)] -= 1
                schedule.append(row(vid, sid, t))

    for vid in STRANDED:  # no station within range -> mobile charger
        schedule.append({"vehicle": vid, "station": "TOW", "slot": "-", "t": 0,
                         "km": 0, "dur": V[vid]["dur"], "cost": 0, "wait": 120})

    print("\n" + "=" * 74, "FINAL SCHEDULE (suggested_station)", "=" * 74, sep="\n")
    print(f"{'vehicle':<9}{'station':<9}{'slot':<8}{'km':>5}{'cost':>8}{'wait':>7}{'dur':>6}")
    for r in sorted(schedule, key=lambda r: r["vehicle"]):
        print(f"{r['vehicle']:<9}{r['station']:<9}{r['slot']:<8}{r['km']:>5}"
              f"{r['cost']:>8.2f}{r['wait']:>7}{r['dur']:>6}")

    g = greedy_baseline()
    total = lambda s, k: sum(x[k] for x in s)
    print("\n" + "=" * 74, "PERFORMANCE METRICS", "=" * 74, sep="\n")
    print(f"{'metric':<22}{'QAOA hybrid':>13}{'greedy':>10}")
    for k, label in (("cost", "energy cost"), ("wait", "waiting (min)"), ("km", "travel (km)")):
        print(f"{label:<22}{total(schedule, k):>13.2f}{total(g, k):>10.2f}")
    print(f"{'combined objective':<22}{total(schedule,'cost')+total(schedule,'wait')/60:>13.2f}"
          f"{total(g,'cost')+total(g,'wait')/60:>10.2f}")
    print(f"\ncapacity violations: {sum(1 for v in free.values() if v < 0)} | "
          f"station-slots used: {len({(r['station'], r['t']) for r in schedule})}")
    return schedule, history, last


# =====================================================================
# 5. VISUALISATION  (optional - comment out the call in __main__)
# =====================================================================
def visualize(schedule, history, last):
    import matplotlib.pyplot as plt
    from qiskit.circuit.library import QAOAAnsatz

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    os.makedirs(out, exist_ok=True)
    qp, result = last
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))

    ids = [s["id"] for s in STATIONS] + ["TOW"]
    for i, r in enumerate(schedule):
        y = ids.index(r["station"]) + (i % 3) * 0.22 - 0.22
        ax[0].barh(y, r["dur"], left=r["wait"], height=0.2, edgecolor="black",
                   color="#e8871a" if r["t"] == 0 else "#1f77b4")
        ax[0].text(r["wait"] + r["dur"] / 2, y, r["vehicle"], ha="center", va="center",
                   fontsize=7, color="white")
    ax[0].set_yticks(range(len(ids)), ids)
    ax[0].set_xlabel("minutes from now (offset = waiting time)")
    ax[0].set_title("Schedule - orange = day, blue = night")

    ax[1].plot(history, color="#2ca02c")
    ax[1].set_xlabel("COBYLA evaluation (classical optimiser)")
    ax[1].set_ylabel(r"$\langle\psi|H_C|\psi\rangle$")
    ax[1].set_title("QAOA convergence (all batches)")

    top = sorted(result.samples, key=lambda s: -s.probability)[:10]
    ax[2].bar(["".join(str(int(b)) for b in s.x) for s in top],
              [s.probability for s in top], color="#5b2c8d")
    ax[2].tick_params(axis="x", rotation=90, labelsize=7)
    ax[2].set_ylabel("probability")
    ax[2].set_title("Most probable schedules (last batch)")

    plt.tight_layout()
    plt.savefig(os.path.join(out, "results.png"), dpi=120)

    try:
        op, _ = QuadraticProgramToQubo().convert(qp).to_ising()
        QAOAAnsatz(op, reps=REPS).decompose(reps=3).draw(
            "mpl", fold=40, scale=0.55).savefig(os.path.join(out, "qaoa_circuit.png"), dpi=110)
    except Exception as exc:
        print(f"(circuit image skipped: {exc})")
    print(f"\nfigures saved in {out}")
    plt.show()


if __name__ == "__main__":
    schedule, history, last = run()
    # visualize(schedule, history, last)  # <- comment out to run without matplotlib