# ⚡ Q-Charger

### Quantum Optimization for EV Charging Stations

> 🏆 Built for the **Qiskit Fall Fest 2026 – Quantum-X Hackathon**

Q-Charger is a quantum-powered EV charging scheduler that helps electric vehicle drivers determine **where and when to charge**. Using **QUBO optimization and QAOA with Qiskit**, the system minimizes waiting time and charging costs while respecting charging station capacity constraints.

## Problem statement

As EV adoption grows, charging stations see periods of high demand. Poor scheduling leads to long waits, under-used infrastructure and higher energy costs. The challenge is to build a quantum optimization model that decides when and where EVs should charge.

Inputs used: vehicle locations, battery levels (distance to empty), charging station locations and capacity, and electricity cost at different times.

## How it works

1. **Classical preprocessing**
   - Road is modelled as locations `L1`–`L12`, 6 km apart. Distance = `|vehicle_location - station_location|`.
   - For each vehicle, the **3 nearest stations** are listed in ascending distance, keeping only those with `distance < distance_to_empty` (reachable).
2. **Competing vehicles**: if another vehicle is likely to want the same plug, it is optimized together with the driver. Priority goes to the vehicle with the **least `distance_to_empty`**, then the **shortest `charging_duration`**.
3. **QUBO formulation**
   - One binary variable per `(vehicle, station, time slot)`.
   - Time slots: **NOW (day)**, with the tariff doubled (×2) and no wait, or **LATER (night)**, with the normal tariff and a 90 min wait.
   - Cost = weighted distance + energy cost + urgency-weighted waiting time.
   - Constraints: each vehicle gets exactly one station and slot, and station `available_slots` is never exceeded.
4. **QAOA** (`qiskit-algorithms`, COBYLA optimizer, `reps=1`) solves it through `MinimumEigenOptimizer`.
5. **Fallback**: if Qiskit isn't installed or no feasible solution is found, a classical ranking is used and the UI says so.

## Data model

| Entity | Fields |
|---|---|
| Vehicle | `vehicleid`, `distance_to_empty`, `vehicle_location`, `charging_duration` (min), `nearest_station`, `suggested_station` |
| Charging station | `stationid`, `station_location`, `total_slots`, `available_slots`, `charging_cost`, time of day (day/night, optional) |
| Distance mapping | `vehicle_location`, `station_location`, `distance` |

## Web app

Two roles share one live in-memory database, so both can be open at the same time:

- **Driver** (log in with a vehicle id, e.g. `EV-1`)
  - **DRIVE** simulates the trip: `distance_to_empty` drops 1 km every 10 s and the vehicle moves along the road.
  - **FIND STATION** runs the optimizer. It shows the top-3 nearest stations, the suggested station, the slot (now or later), the wait, the bill and the QAOA details (engine, qubits, objective).
- **Station master** (log in with a station id, e.g. `CS-A`)
  - **ADD / MINUS / RESET** change `available_slots`.
  - Shows low-battery vehicles that can reach the station.

## Run it

```bash
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>.

Sample ids: vehicles `EV-1` … `EV-6`, stations `CS-A` … `CS-D`.

## Project structure

```
Q-Charger/
├── app.py          # Flask app, in-memory DB, trip simulation, REST API
├── scheduler.py    # preprocessing, QUBO build, QAOA solve, classical fallback
├── templates/      # index (login), driver, station pages
├── static/         # style.css
└── requirements.txt
```

## Tech stack

Python · Flask · Qiskit · qiskit-optimization · qiskit-algorithms

## Metrics shown

Distance to station, range left after reaching it, wait time, charging bill, available slots, optimizer score, number of qubits and QAOA objective value.

## Notes

This is a hackathon prototype. It uses simulated data and a small QAOA instance that runs on a local simulator.