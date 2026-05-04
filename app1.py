import sqlite3
import requests
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans

# -----------------------------
# CONFIG
# -----------------------------

DB_PATH = "traffic.db"
TOMTOM_KEY = "btJ5cQzjRLa5KoreqXC5w9EHlHYUsprg"

CITY_COORDS = {
    "bangalore": (12.9716, 77.5946),
    "hyderabad": (17.3850, 78.4867),
    "chennai": (13.0827, 80.2707)
}

app = Flask(__name__)

LAST_MODEL = {}
LAST_SCALER = {}
SIMULATION_CACHE = {}  # {city: {accidents, ambulances}} for analytics

# -----------------------------
# DB
# -----------------------------

def get_db():
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def init_db():
    con = get_db()
    cur = con.cursor()

    cur.execute("""
    create table if not exists accidents(
        id integer primary key autoincrement,
        city text,
        lat real,
        lon real
    )
    """)

    con.commit()
    con.close()


# -----------------------------
# bootstrap dataset (only once)
# -----------------------------

def bootstrap(city):

    con = get_db()
    cur = con.cursor()

    cur.execute("select count(*) from accidents where city=?", (city,))
    cnt = cur.fetchone()[0]

    if cnt > 0:
        con.close()
        return

    lat0, lon0 = CITY_COORDS[city]

    rows = []
    for _ in range(150):
        rows.append((
            city,
            lat0 + np.random.normal(0,0.03),
            lon0 + np.random.normal(0,0.03)
        ))

    cur.executemany(
        "insert into accidents(city,lat,lon) values (?,?,?)",
        rows
    )

    con.commit()
    con.close()


# -----------------------------
# Load data
# -----------------------------

def load_city(city):
    con = get_db()
    df = pd.read_sql(
        "select lat,lon from accidents where city=?",
        con,
        params=(city,)
    )
    con.close()
    return df


# -----------------------------
# Autoencoder
# -----------------------------

class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(2,16),
            nn.ReLU(),
            nn.Linear(16,2)
        )
        self.dec = nn.Sequential(
            nn.Linear(2,16),
            nn.ReLU(),
            nn.Linear(16,2)
        )

    def forward(self,x):
        z = self.enc(x)
        return self.dec(z), z

autoencoder = AE()


def train_ae(X):

    X = torch.tensor(X, dtype=torch.float32)
    opt = torch.optim.Adam(autoencoder.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()

    for _ in range(150):
        opt.zero_grad()
        out,_ = autoencoder(X)
        loss = loss_fn(out,X)
        loss.backward()
        opt.step()


# -----------------------------
# OSRM
# -----------------------------

def osrm_route(src, dst):

    url = f"http://router.project-osrm.org/route/v1/driving/{src[1]},{src[0]};{dst[1]},{dst[0]}?overview=full&geometries=geojson"

    r = requests.get(url,timeout=10).json()

    try:
        return r["routes"][0]["geometry"]["coordinates"]
    except:
        return None


def osrm_time(src,dst):

    url = f"http://router.project-osrm.org/route/v1/driving/{src[1]},{src[0]};{dst[1]},{dst[0]}?overview=false"
    r = requests.get(url,timeout=10).json()

    try:
        return r["routes"][0]["duration"]
    except:
        return None


# -----------------------------
# Hospitals from API
# -----------------------------

def fetch_hospitals(city):

    lat,lon = CITY_COORDS[city]

    url = "https://api.tomtom.com/search/2/categorySearch/hospital.json"

    params = {
        "key": TOMTOM_KEY,
        "lat": lat,
        "lon": lon,
        "radius": 15000,
        "limit": 10
    }

    r = requests.get(url,params=params,timeout=10)

    if r.status_code != 200:
        return []

    data = r.json()

    res = []

    for p in data.get("results",[]):
        pos = p.get("position")
        if not pos: continue

        res.append({
            "name": p.get("poi",{}).get("name","Hospital"),
            "lat": pos["lat"],
            "lon": pos["lon"]
        })

    return res


# -----------------------------
# ROUTES
# -----------------------------

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/cities")
def cities():
    return jsonify(list(CITY_COORDS.keys()))


# -----------------------------
# Train clusters from dataset
# -----------------------------

@app.route("/api/simulate")
def simulate():

    city = request.args.get("city","").lower()

    if city not in CITY_COORDS:
        return jsonify({"error":"invalid city"})

    bootstrap(city)

    df = load_city(city)

    X = df[["lat","lon"]].values

    scaler = MinMaxScaler()
    Xs = scaler.fit_transform(X)

    train_ae(Xs)

    with torch.no_grad():
        _,Z = autoencoder(torch.tensor(Xs,dtype=torch.float32))

    Z = Z.numpy()

    kmeans = KMeans(n_clusters=3, random_state=0)
    labels = kmeans.fit_predict(Z)

    LAST_MODEL[city] = kmeans
    LAST_SCALER[city] = scaler

    df["cluster"] = labels

    amb = []

    for cid,g in df.groupby("cluster"):
        amb.append({
            "cluster": int(cid),
            "lat": float(g["lat"].mean()),
            "lon": float(g["lon"].mean())
        })

    result = {
        "accidents": df.to_dict("records"),
        "ambulances": amb,
        "center": CITY_COORDS[city]
    }
    SIMULATION_CACHE[city] = result
    return jsonify(result)


# -----------------------------
# Analytics
# -----------------------------

@app.route("/analytics")
def analytics_page():
    return render_template("analytics.html")


@app.route("/api/analytics")
def api_analytics():
    con = get_db()
    cur = con.cursor()
    cur.execute("select city, count(*) from accidents group by city")
    rows = cur.fetchall()
    con.close()

    summary = []
    for city, count in rows:
        cached = SIMULATION_CACHE.get(city, {})
        ambulances = cached.get("ambulances", [])
        summary.append({
            "city": city,
            "accidents": count,
            "ambulances": len(ambulances),
            "high_risk": 0,
            "medium_risk": 0,
            "low_risk": len(ambulances),
        })
    return jsonify({"cities": summary})


# -----------------------------
# LIVE accident → assign cluster
# -----------------------------

@app.route("/api/live_accident")
def live_accident():

    city = request.args.get("city","").lower()

    if city not in LAST_MODEL:
        return jsonify({"error":"run simulation first"})

    lat0,lon0 = CITY_COORDS[city]

    lat = lat0 + np.random.normal(0,0.01)
    lon = lon0 + np.random.normal(0,0.01)

    scaler = LAST_SCALER[city]
    model  = LAST_MODEL[city]

    X = np.array([[lat,lon]])
    Xs = scaler.transform(X)

    with torch.no_grad():
        _,z = autoencoder(torch.tensor(Xs,dtype=torch.float32))

    cluster = int(model.predict(z.numpy())[0])

    return jsonify({
        "lat":lat,
        "lon":lon,
        "cluster":cluster
    })


# -----------------------------
# LIVE accident → route to hospital
# -----------------------------

@app.route("/api/route_to_hospital")
def route_to_hospital():

    city = request.args.get("city")
    lat  = float(request.args.get("lat"))
    lon  = float(request.args.get("lon"))

    hospitals = fetch_hospitals(city)

    best = None
    best_t = 1e18

    for h in hospitals:
        t = osrm_time((lat,lon),(h["lat"],h["lon"]))
        if t and t < best_t:
            best_t = t
            best = h

    if best is None:
        return jsonify({"error":"no hospital"})

    path = osrm_route((lat,lon),(best["lat"],best["lon"]))

    return jsonify({
        "hospital":best,
        "path":path
    })


# -----------------------------
# Ambulance → Accident route
# -----------------------------

@app.route("/api/route_ambulance_to_accident")
def route_ambulance_to_accident():

    city = request.args.get("city","").lower()
    lat = float(request.args.get("lat"))
    lon = float(request.args.get("lon"))

    if city not in SIMULATION_CACHE:
        return jsonify({"error": "run simulation first"})

    ambulances = SIMULATION_CACHE[city].get("ambulances", [])
    if not ambulances:
        return jsonify({"error": "no ambulances"})

    best = None
    best_t = 1e18

    for amb in ambulances:
        a_lat, a_lon = amb.get("lat"), amb.get("lon")
        if a_lat is None:
            a_lat, a_lon = amb.get("latitude"), amb.get("longitude")
        t = osrm_time((a_lat, a_lon), (lat, lon))
        if t and t < best_t:
            best_t = t
            best = amb

    if best is None:
        return jsonify({"error": "could not compute route"})

    a_lat = best.get("lat") or best.get("latitude")
    a_lon = best.get("lon") or best.get("longitude")
    path = osrm_route((a_lat, a_lon), (lat, lon))

    return jsonify({
        "ambulance": {"lat": a_lat, "lon": a_lon, "cluster": best.get("cluster")},
        "path": path,
        "duration_sec": best_t
    })


# -----------------------------
# MAIN
# -----------------------------

if __name__ == "__main__":
    init_db()
    app.run(debug=False, use_reloader=False)
