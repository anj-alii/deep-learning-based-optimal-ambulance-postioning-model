import numpy as np
import pandas as pd
import torch
import joblib
from flask import Flask, jsonify, render_template, request
from sklearn.metrics import pairwise_distances
from sklearn.cluster import KMeans

# =========================
# CONFIG
# =========================
FEATURE_COLUMNS = ["latitude", "longitude"]

CITY_COORDS = {
    "bangalore": (12.9716, 77.5946),
    "hyderabad": (17.3850, 78.4867),
    "chennai": (13.0827, 80.2707),
    "mumbai": (19.0760, 72.8777),
    "delhi": (28.6139, 77.2090),
     "pune": (18.5204, 73.8567),
}

SCALER_PATH = "scaler.pkl"
AUTOENCODER_PATH = "autoencoder.pth"
KMEANS_PATH = "kmeans.pkl"

app = Flask(__name__)

# =========================
# AUTOENCODER
# =========================
class Autoencoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(2, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 2),
        )
        self.decoder = torch.nn.Sequential(
            torch.nn.Linear(2, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 2),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


autoencoder = Autoencoder()
autoencoder.load_state_dict(torch.load(AUTOENCODER_PATH, map_location="cpu"))
autoencoder.eval()

scaler = joblib.load(SCALER_PATH)

# =========================
# IN-MEMORY STATE (CRITICAL)
# =========================
CITY_ACCIDENTS = {}   # fixed accidents per city
CITY_KMEANS = {}      # frozen kmeans per city

# =========================
# CORE FUNCTIONS
# =========================
def simulate_accidents(lat, lon, n=250):
    return pd.DataFrame({
        "latitude": lat + np.random.normal(0, 0.02, n),
        "longitude": lon + np.random.normal(0, 0.02, n),
    })


def encode(X):
    with torch.no_grad():
        _, z = autoencoder(torch.tensor(X, dtype=torch.float32))
    return z.numpy()


# 🚑 MULTI-AMBULANCE, SEVERITY-BASED OPTIMIZATION
def find_best_points(df, labels):
    df = df.copy()
    df["cluster"] = labels
    ambulances = []

    for cid, grp in df.groupby("cluster"):
        accident_count = len(grp)

        # 🔥 Decide severity & ambulance count
        if accident_count <= 30:
            n_amb = 1
            risk = "Low"
        elif accident_count <= 70:
            n_amb = 2
            risk = "Medium"
        else:
            n_amb = 3
            risk = "High"

        coords = grp[FEATURE_COLUMNS].values

        # If very few points, fallback to mean
        if len(coords) <= n_amb:
            centers = coords
        else:
            km_local = KMeans(
                n_clusters=n_amb,
                n_init=10,
                random_state=42
            )
            km_local.fit(coords)
            centers = km_local.cluster_centers_

        for i, c in enumerate(centers):
            ambulances.append({
                "cluster": int(cid),
                "ambulance_id": i,
                "risk": risk,
                "accident_count": int(accident_count),
                "latitude": float(c[0]),
                "longitude": float(c[1]),
            })

    return ambulances


# =========================
# ROUTES
# =========================
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/cities")
def cities():
    return jsonify(sorted(CITY_COORDS.keys()))


@app.route("/api/simulate")
def simulate():
    city = request.args.get("city", "").lower()
    if city not in CITY_COORDS:
        return jsonify({"message": "Invalid city"})

    lat, lon = CITY_COORDS[city]

    # 🔒 Generate accidents ONCE per city
    if city not in CITY_ACCIDENTS:
        CITY_ACCIDENTS[city] = simulate_accidents(lat, lon)

        X = scaler.transform(CITY_ACCIDENTS[city][FEATURE_COLUMNS].values)
        latent = encode(X)

        km = joblib.load(KMEANS_PATH)
        km.fit(latent)
        CITY_KMEANS[city] = km

    df = CITY_ACCIDENTS[city]

    # 🔒 Predict ONLY (no re-fit)
    X = scaler.transform(df[FEATURE_COLUMNS].values)
    latent = encode(X)
    labels = CITY_KMEANS[city].predict(latent)

    df["cluster"] = labels
    ambulances = find_best_points(df, labels)

    return jsonify({
        "message": "Simulation running (stable clusters, severity-based ambulances)",
        "accidents": df.to_dict("records"),
        "ambulances": ambulances,
        "map_center": {"lat": lat, "lon": lon}
    })


@app.route("/analytics")
def analytics():
    return render_template("analytics.html")


@app.route("/api/analytics")
def api_analytics():
    """Summary stats for all simulated cities."""
    summary = []
    for city, df in CITY_ACCIDENTS.items():
        if city not in CITY_KMEANS:
            continue
        X = scaler.transform(df[FEATURE_COLUMNS].values)
        latent = encode(X)
        labels = CITY_KMEANS[city].predict(latent)
        ambulances = find_best_points(df, labels)
        high = sum(1 for a in ambulances if a["risk"] == "High")
        medium = sum(1 for a in ambulances if a["risk"] == "Medium")
        low = sum(1 for a in ambulances if a["risk"] == "Low")
        summary.append({
            "city": city,
            "accidents": len(df),
            "ambulances": len(ambulances),
            "high_risk": high,
            "medium_risk": medium,
            "low_risk": low,
        })
    return jsonify({"cities": summary})


# ➕ ADD ACCIDENT (INCREMENTAL, SAFE)
@app.route("/api/add_accident")
def add_accident():
    city = request.args.get("city", "").lower()
    if city not in CITY_COORDS or city not in CITY_ACCIDENTS:
        return jsonify({"status": "error"})

    lat, lon = CITY_COORDS[city]

    new_point = {
        "latitude": lat + np.random.normal(0, 0.01),
        "longitude": lon + np.random.normal(0, 0.01),
    }

    CITY_ACCIDENTS[city] = pd.concat(
        [CITY_ACCIDENTS[city], pd.DataFrame([new_point])],
        ignore_index=True
    )

    return jsonify({"status": "added"})


if __name__ == "__main__":
    app.run(debug=True)