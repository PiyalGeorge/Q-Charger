"""
EV Charging - live web app (Flask).

Two roles share one in-memory DB, so a driver and a station master can be
logged in at the same time and see each other's effects immediately:
  driver  -> login with vehicleid, DRIVE toggles the trip, FIND STATION asks QAOA
  master  -> login with stationid, ADD / MINUS / RESET change available_slots

Run:  pip install -r requirements.txt
      python app.py        ->  127.0.0.1:5000
"""

import time
import threading

from flask import Flask, jsonify, render_template, request, redirect, url_for

from scheduler import LOCS, POSITIONS, distance, suggest

app = Flask(__name__)
LOCK = threading.Lock()

TICK_SECONDS = 30   # distance_to_empty drops by 1 km every 10 s of driving
MOVE_SECONDS = 60   # vehicle_location advances L1 -> L2 -> L3 every 60 s
LOW_BATTERY = 5     # below this the FIND STATION button is highlighted

# ------------------------------------------------------------------ DB
VEHICLES = {
    "EV-1": {"id": "EV-1", "dte": 18, "loc": "L1", "dur": 30},
    "EV-2": {"id": "EV-2", "dte": 45, "loc": "L3", "dur": 45},
    "EV-3": {"id": "EV-3", "dte": 12, "loc": "L4", "dur": 20},
    "EV-4": {"id": "EV-4", "dte": 60, "loc": "L6", "dur": 60},
    "EV-5": {"id": "EV-5", "dte": 25, "loc": "L7", "dur": 40},
    "EV-6": {"id": "EV-6", "dte": 33, "loc": "L9", "dur": 25},
}
STATIONS = {
    "CS-A": {"id": "CS-A", "loc": "L2", "total": 3, "avail": 2, "cost": 10},
    "CS-B": {"id": "CS-B", "loc": "L5", "total": 2, "avail": 1, "cost": 7},
    "CS-C": {"id": "CS-C", "loc": "L8", "total": 3, "avail": 2, "cost": 12},
    "CS-D": {"id": "CS-D", "loc": "L11", "total": 2, "avail": 2, "cost": 8},
}
for v in VEHICLES.values():  # trip state
    v.update(driving=False, t0=None, dte0=v["dte"], loc0=v["loc"])

EVENTS = []  # shared activity feed, newest first


def log(msg):
    EVENTS.insert(0, {"t": time.strftime("%H:%M:%S"), "msg": msg})
    del EVENTS[40:]


# ----------------------------------------------------- trip simulation
def _live(v):
    """Project the current dte / location from the moment DRIVE was pressed."""
    if not v["driving"]:
        return v["dte"], v["loc"]
    elapsed = time.time() - v["t0"]
    elapsed = min(elapsed, v["dte0"] * TICK_SECONDS)       # the car stops when empty
    dte = max(0, v["dte0"] - int(elapsed // TICK_SECONDS))
    idx = min(len(LOCS) - 1, LOCS.index(v["loc0"]) + int(elapsed // MOVE_SECONDS))
    return dte, LOCS[idx]


def _sync(v):
    """Write the projected values back; auto-park the vehicle at 0 km."""
    v["dte"], v["loc"] = _live(v)
    if v["driving"] and v["dte"] <= 0:
        v["driving"], v["t0"] = False, None
        log(f"{v['id']} ran out of charge at {v['loc']}")
    return v


def vehicle_json(v):
    _sync(v)
    nxt = None
    if v["driving"]:
        used = time.time() - v["t0"]
        nxt = max(0, TICK_SECONDS - int(used) % TICK_SECONDS)
    return {
        "vehicleid": v["id"], "distance_to_empty": v["dte"], "vehicle_location": v["loc"],
        "location_km": POSITIONS[v["loc"]], "charging_duration": v["dur"],
        "driving": v["driving"], "next_drop_in": nxt, "low": v["dte"] < LOW_BATTERY,
        "stations": [station_json(s) for s in STATIONS.values()],
        "events": EVENTS[:8],
    }


def station_json(s):
    return {"stationid": s["id"], "station_location": s["loc"],
            "location_km": POSITIONS[s["loc"]], "total_slots": s["total"],
            "available_slots": s["avail"], "charging_cost": s["cost"],
            "full": s["avail"] <= 0}


# ---------------------------------------------------------------- pages
@app.get("/")
def index():
    return render_template("index.html", vehicles=list(VEHICLES), stations=list(STATIONS))


@app.post("/login")
def login():
    role, uid = request.form["role"], request.form["uid"].strip().upper()
    if role == "driver" and uid in VEHICLES:
        return redirect(url_for("driver_page", vid=uid))
    if role == "master" and uid in STATIONS:
        return redirect(url_for("station_page", sid=uid))
    return redirect(url_for("index", error=f"unknown id {uid}"))


@app.get("/driver/<vid>")
def driver_page(vid):
    if vid not in VEHICLES:
        return redirect(url_for("index"))
    return render_template("driver.html", vid=vid)


@app.get("/station/<sid>")
def station_page(sid):
    if sid not in STATIONS:
        return redirect(url_for("index"))
    return render_template("station.html", sid=sid)


# ------------------------------------------------------------------ API
@app.get("/api/vehicle/<vid>")
def api_vehicle(vid):
    with LOCK:
        return jsonify(vehicle_json(VEHICLES[vid]))


@app.post("/api/vehicle/<vid>/drive")
def api_drive(vid):
    with LOCK:
        v = _sync(VEHICLES[vid])
        if v["driving"]:
            v["driving"], v["t0"] = False, None
            log(f"{v['id']} stopped at {v['loc']} with {v['dte']} km left")
        elif v["dte"] > 0:
            v.update(driving=True, t0=time.time(), dte0=v["dte"], loc0=v["loc"])
            log(f"{v['id']} started driving from {v['loc']}")
        return jsonify(vehicle_json(v))


@app.post("/api/vehicle/<vid>/find")
def api_find(vid):
    with LOCK:
        me = _sync(VEHICLES[vid])
        others = [_sync(o) for o in VEHICLES.values() if o["id"] != vid]
        result = suggest(me, list(STATIONS.values()), others)
    if result.get("suggested"):
        log(f"{vid} was routed to {result['suggested']['stationid']} "
            f"({result['suggested']['slot']})")
    return jsonify(result)


@app.get("/api/station/<sid>")
def api_station(sid):
    with LOCK:
        s = STATIONS[sid]
        data = station_json(s)
        data["queue"] = [vehicle_queue_entry(v, s) for v in VEHICLES.values()
                         if _sync(v)["dte"] < 15]
        data["events"] = EVENTS[:8]
        return jsonify(data)


def vehicle_queue_entry(v, s):
    return {"vehicleid": v["id"], "distance_to_empty": v["dte"],
            "vehicle_location": v["loc"], "km_away": distance(v["loc"], s["loc"]),
            "reachable": distance(v["loc"], s["loc"]) < v["dte"],
            "charging_duration": v["dur"]}


@app.post("/api/station/<sid>/slot")
def api_slot(sid):
    action = request.json.get("action")
    with LOCK:
        s = STATIONS[sid]
        if action == "add":           # a car plugs in -> one less slot free
            s["avail"] = max(0, s["avail"] - 1)
        elif action == "minus":       # a car leaves -> one more slot free
            s["avail"] = min(s["total"], s["avail"] + 1)
        elif action == "reset":
            s["avail"] = s["total"]
        log(f"{sid} {action} -> available_slots = {s['avail']}/{s['total']}")
        return jsonify(station_json(s))


if __name__ == "__main__":
    app.run(debug=True, threaded=True)

