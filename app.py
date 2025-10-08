# app.py — Technician Routing & Scheduling (Streamlit + Gurobi + Google Maps)
# Version: robust geocoding + secrets fallback + fixed time-window lateness logic

import io
import json
import uuid
import re
from urllib.parse import urlencode, quote_plus
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import googlemaps

# ---- Gurobi ----
try:
    import gurobipy as gp
    from gurobipy import GRB
except Exception:
    gp = None
    GRB = None

# ================== CONFIG ==================
SKILL_OPTIONS = [
    "gas", "electric", "plumbing", "hvac", "carpentry",
    "it", "security", "solar", "roofing", "cleaning",
]
SKILL_SYNONYMS = {
    "aircon": "hvac",
    "air conditioning": "hvac",
    "electrical": "electric",
    "it support": "it",
    "ict": "it",
    "alarm": "security",
    "pv": "solar",
    "roof": "roofing",
    "clean": "cleaning",
}
DEFAULT_TZ_ANCHOR = datetime.today().replace(hour=0, minute=0, second=0, microsecond=0)
COUNTRY_BIAS = "au"
AUTOCOMPLETE_MAX = 7

# ================== Helpers ==================
def to_dt(x):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return None
    try:
        return pd.to_datetime(x).to_pydatetime().replace(tzinfo=None)
    except Exception:
        return None

def fmt_time(dtobj: Optional[datetime]):
    return "" if not dtobj else dtobj.strftime("%Y-%m-%d %H:%M")

def _truthy_skill(val) -> bool:
    if val is None:
        return False
    try:
        if pd.isna(val):
            return False
    except Exception:
        pass
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        try:
            return float(val) != 0.0
        except Exception:
            return False
    if isinstance(val, str):
        v = val.strip().lower()
        return v in {"1", "y", "yes", "true", "t", "x"}
    return False

def _normalize_skill_token(tok: str) -> Optional[str]:
    if not tok:
        return None
    t = tok.strip().lower()
    if t in SKILL_OPTIONS:
        return t
    if t in SKILL_SYNONYMS:
        return SKILL_SYNONYMS[t]
    for s in SKILL_OPTIONS:
        if t == s or t.startswith(s) or s.startswith(t):
            return s
    return None

def extract_skills_from_row(row: dict) -> set:
    """From boolean columns plus an optional 'skills'/'required_skills' text field (comma/semicolon list)."""
    skills = set()
    for s in SKILL_OPTIONS:
        val = None
        for k in row.keys():
            if str(k).strip().lower() == s:
                val = row.get(k)
                break
        if _truthy_skill(val):
            skills.add(s)
    for k in row.keys():
        if str(k).strip().lower() in ("skills", "required_skills"):
            raw = row.get(k)
            if isinstance(raw, str):
                parts = [p for chunk in raw.split(";") for p in chunk.split(",")]
                for p in parts:
                    canon = _normalize_skill_token(p)
                    if canon:
                        skills.add(canon)
    return skills

def haversine_km(lat1, lon1, lat2, lon2):
    import math
    R = 6371.0088
    p = math.pi / 180
    dlat = (lat2 - lat1) * p
    dlon = (lon2 - lon1) * p
    a = 0.5 - math.cos(dlat)/2 + math.cos(lat1*p)*math.cos(lat2*p)*(1 - math.cos(dlon))/2
    return 2 * R * math.asin(math.sqrt(a))

def travel_minutes(lat1, lon1, lat2, lon2, kph=40.0):
    dist_km = haversine_km(lat1, lon1, lat2, lon2)
    hrs = dist_km / max(kph, 1e-6)
    return 60.0 * hrs

def _fmt_latlon(lat, lon):
    return f"{lat:.6f},{lon:.6f}"

# ================== Google Maps (Client, Geocode, Suggestions) ==================
@st.cache_resource(show_spinner=False)
def gmaps_client(api_key: str):
    if not api_key:
        return None
    return googlemaps.Client(key=api_key)

def _components_for_bias():
    if st.session_state.get("relax_bias"):
        return None
    return {"country": COUNTRY_BIAS} if COUNTRY_BIAS else None

def _sanitize_address(addr: str) -> str:
    if not addr:
        return ""
    s = re.sub(r"[\r\n\t]+", " ", addr).strip()
    s = re.sub(r"\s{2,}", " ", s)
    s = s.strip(",;.")
    return s

def _ensure_country_suffix(addr: str) -> str:
    if not addr:
        return addr
    low = addr.lower()
    if any(c in low for c in [" australia", ",au", " new zealand", " united states", " usa", " uk", " england"]):
        return addr
    return addr + ", Australia"

def _try_all_gmaps_methods(api_key: str, raw_addr: str, gm=None) -> tuple[Optional[tuple[float,float]], str]:
    """
    Returns: ( (lat, lon) or None, reason_string )
    Tries multiple strategies and explains which succeeded / why failed.
    """
    if not api_key:
        return None, "Missing API key"
    if not raw_addr or not str(raw_addr).strip():
        return None, "Empty address"

    gm = gm or gmaps_client(api_key)
    if not gm:
        return None, "GM client not initialized"

    addr = _sanitize_address(raw_addr)
    if not addr:
        return None, "Address empty after sanitization"

    components = _components_for_bias()

    # 1) Autocomplete → Place Details
    try:
        preds = None
        try:
            preds = gm.places_autocomplete(input_text=addr, types="geocode", components=components)
        except TypeError:
            preds = gm.places_autocomplete(input=addr, types="geocode", components=components)
        if preds:
            place_id = preds[0].get("place_id")
            if place_id:
                det = gm.place(place_id=place_id, fields=["geometry"])
                loc = det.get("result", {}).get("geometry", {}).get("location")
                if loc and "lat" in loc and "lng" in loc:
                    return (float(loc["lat"]), float(loc["lng"])), "places_details_from_autocomplete"
    except Exception as e:
        last_err = f"autocomplete/details error: {e}"

    # 2) Geocode (with AU components bias)
    try:
        res = gm.geocode(addr, components=components)
        if res and res[0].get("geometry", {}).get("location"):
            loc = res[0]["geometry"]["location"]
            return (float(loc["lat"]), float(loc["lng"])), "geocode_components_bias"
    except Exception as e:
        last_err = f"geocode components error: {e}"

    # 3) Geocode (region='au')
    try:
        res = gm.geocode(addr, region="au")
        if res and res[0].get("geometry", {}).get("location"):
            loc = res[0]["geometry"]["location"]
            return (float(loc["lat"]), float(loc["lng"])), "geocode_region_au"
    except Exception as e:
        last_err = f"geocode region error: {e}"

    # 4) Geocode (append ", Australia")
    try:
        aug = _ensure_country_suffix(addr)
        if aug != addr:
            res = gm.geocode(aug)
            if res and res[0].get("geometry", {}).get("location"):
                loc = res[0]["geometry"]["location"]
                return (float(loc["lat"]), float(loc["lng"])), "geocode_append_country"
    except Exception as e:
        last_err = f"geocode append AU error: {e}"

    # 5) Places Text Search
    try:
        ts = gm.places(addr)
        results = ts.get("results", []) if isinstance(ts, dict) else []
        if results:
            loc = results[0].get("geometry", {}).get("location")
            if loc and "lat" in loc and "lng" in loc:
                return (float(loc["lat"]), float(loc["lng"])), "places_text_search"
    except Exception as e:
        last_err = f"places textsearch error: {e}"

    return None, last_err if 'last_err' in locals() else "ZERO_RESULTS"

@st.cache_data(show_spinner=False, ttl=86400, max_entries=10000)
def geocode_address_gmaps(api_key: str, addr: str) -> Optional[Tuple[float, float]]:
    coord, _reason = _try_all_gmaps_methods(api_key, addr)
    return coord

def geocode_address_gmaps_raw(api_key: str, addr: str) -> Optional[Tuple[float, float]]:
    coord, _reason = _try_all_gmaps_methods(api_key, addr)
    return coord

@st.cache_data(show_spinner=False, ttl=180, max_entries=3000)
def address_suggestions_gmaps(api_key: str, query: str, max_results: int = AUTOCOMPLETE_MAX):
    out = []
    if not api_key or not query or len(query.strip()) < 3:
        return out
    gm = gmaps_client(api_key)
    if not gm:
        return out
    components = _components_for_bias()

    preds = None
    try:
        try:
            preds = gm.places_autocomplete(input_text=query, types="geocode", components=components)
        except TypeError:
            preds = gm.places_autocomplete(input=query, types="geocode", components=components)
    except Exception:
        preds = None

    if preds:
        for p in preds[:max_results]:
            label = p.get("description", "")
            try:
                det = gm.place(place_id=p.get("place_id"), fields=["geometry"])
                loc = det.get("result", {}).get("geometry", {}).get("location")
                if label and loc:
                    out.append({"label": label, "lat": float(loc["lat"]), "lon": float(loc["lng"])})
            except Exception:
                continue

    if not out:
        try:
            ts = gm.places(query, location=None)
            results = ts.get("results", []) if isinstance(ts, dict) else []
            for r in results[:max_results]:
                label = r.get("formatted_address") or r.get("name")
                loc = r.get("geometry", {}).get("location")
                if label and loc:
                    out.append({"label": label, "lat": float(loc["lat"]), "lon": float(loc["lng"])})
        except Exception:
            pass

    if not out:
        try:
            g = gm.geocode(query, components=components)
            for r in g[:max_results]:
                label = r.get("formatted_address")
                loc = r.get("geometry", {}).get("location")
                if label and loc:
                    out.append({"label": label, "lat": float(loc["lat"]), "lon": float(loc["lng"])})
        except Exception:
            pass
    return out

def address_input(label: str, key: str, api_key: str,
                  placeholder: str = "Start typing an address…"):
    """Returns (typed_value, picked_suggestion or '')."""
    typed = st.text_input(label, key=key, placeholder=placeholder)
    picked = ""
    q = (st.session_state.get(key) or "").strip()
    if api_key and len(q) >= 3:
        suggs = address_suggestions_gmaps(api_key, q, max_results=AUTOCOMPLETE_MAX)
        local_ns = f"{key}__{uuid.uuid4().hex[:8]}"
        if suggs:
            labels = [s["label"] for s in suggs]
            picked = st.selectbox(
                "Suggestions",
                labels,
                index=0,
                key=f"{local_ns}_pick",
                help="Pick an address; it will replace the typed value when you submit the form."
            )
        else:
            st.caption("No suggestions. Try a fuller address, relax AU bias, or check API setup.")
    elif not api_key:
        st.caption("⚠️ Paste your Google Maps API key in the sidebar to enable suggestions.")
    return typed, picked

# ===== Geocode repair (with detailed reporting) =====
def geocode_entities_inplace(api_key: str,
                             tech_lists: list[list],
                             cust_lists: list[list],
                             force: bool = False) -> dict:
    """
    Geocode any items that have an address but no lat/lon.
    Returns a detailed report with methods/reasons.
    """
    report = {"techs": 0, "customers": 0, "failed": 0, "changes": [], "failures": []}
    if not api_key:
        return report

    gm = gmaps_client(api_key)

    def _try(addr: str):
        if not addr:
            return None, "Empty address"
        coord, reason = _try_all_gmaps_methods(api_key, addr, gm=gm)
        return coord, reason

    # techs
    for lst in tech_lists:
        for t in lst:
            if (t.depot_lat is None or t.depot_lon is None) and getattr(t, "depot_address", ""):
                old_lat, old_lon = t.depot_lat, t.depot_lon
                coord, reason = _try(t.depot_address)
                if coord:
                    t.depot_lat, t.depot_lon = coord
                    report["techs"] += 1
                    report["changes"].append({
                        "entity": "technician",
                        "name": t.name,
                        "address": t.depot_address,
                        "old_lat": old_lat, "old_lon": old_lon,
                        "new_lat": t.depot_lat, "new_lon": t.depot_lon,
                        "method": reason
                    })
                else:
                    report["failed"] += 1
                    report["failures"].append({
                        "entity": "technician",
                        "name": t.name,
                        "address": t.depot_address,
                        "reason": reason or "No geocode result"
                    })

    # customers
    for lst in cust_lists:
        for c in lst:
            if (c.lat is None or c.lon is None) and getattr(c, "address", ""):
                old_lat, old_lon = c.lat, c.lon
                coord, reason = _try(c.address)
                if coord:
                    c.lat, c.lon = coord
                    report["customers"] += 1
                    report["changes"].append({
                        "entity": "customer",
                        "name": c.name,
                        "address": c.address,
                        "old_lat": old_lat, "old_lon": old_lon,
                        "new_lat": c.lat, "new_lon": c.lon,
                        "method": reason
                    })
                else:
                    report["failed"] += 1
                    report["failures"].append({
                        "entity": "customer",
                        "name": c.name,
                        "address": c.address,
                        "reason": reason or "No geocode result"
                    })
    return report

# ================== Data Models ==================
class Technician:
    def __init__(self, row: dict):
        self.id = str(row.get("id", row.get("name", ""))).strip()
        self.name = str(row.get("name", self.id)).strip()
        self.depot_address = str(row.get("depot_address", row.get("address", ""))).strip()
        self.capacity_min = int(row.get("capacity_min", 480))
        self.skills = extract_skills_from_row(row)
        self.shift_start = to_dt(row.get("shift_start")) or (DEFAULT_TZ_ANCHOR + timedelta(hours=8))
        self.shift_end = to_dt(row.get("shift_end")) or (DEFAULT_TZ_ANCHOR + timedelta(hours=17))
        self.color_hex = str(row.get("color", "")).strip() if row.get("color") else ""
        self.depot_lat = None
        self.depot_lon = None
        self.route = []

class Customer:
    def __init__(self, row: dict):
        self.id = str(row.get("id", row.get("name",""))).strip()
        self.name = str(row.get("name", self.id)).strip()
        self.address = str(row.get("address", "")).strip()
        self.service_min = int(row.get("service_min", 60))
        self.window_start = to_dt(row.get("window_start")) or (DEFAULT_TZ_ANCHOR + timedelta(hours=9))
        self.window_end = to_dt(row.get("window_end")) or (self.window_start + timedelta(hours=6))
        self.required_skills = extract_skills_from_row(row)
        self.priority = int(row.get("priority", 1))
        self.lat = None
        self.lon = None

# ================== Scenario table rows ==================
def tech_to_row_display(t: Technician):
    skills = getattr(t, "skills", set()) or set()
    row = {
        "id": t.id,
        "name": t.name,
        "depot_address": t.depot_address,
        "capacity_min": t.capacity_min,
        "skills": ", ".join(sorted(skills)),
        "shift_start": fmt_time(getattr(t, "shift_start", None)),
        "shift_end": fmt_time(getattr(t, "shift_end", None)),
        "color": getattr(t, "color_hex", "") or "",
        "depot_lat": getattr(t, "depot_lat", None),
        "depot_lon": getattr(t, "depot_lon", None),
    }
    for s in SKILL_OPTIONS:
        row[f"skill_{s}"] = (s in skills)
    return row

def cust_to_row_display(c: Customer):
    req = getattr(c, "required_skills", set()) or set()
    row = {
        "id": c.id,
        "name": c.name,
        "address": c.address,
        "service_min": c.service_min,
        "win_start": fmt_time(getattr(c, "window_start", None)),
        "win_end": fmt_time(getattr(c, "window_end", None)),
        "required_skills": ", ".join(sorted(req)),
        "priority": c.priority,
        "lat": getattr(c, "lat", None),
        "lon": getattr(c, "lon", None),
    }
    for s in SKILL_OPTIONS:
        row[f"req_{s}"] = (s in req)
    return row

# ================== Excel ingest/export ==================
def load_excel(file, api_key: str):
    xl = pd.ExcelFile(file)
    if "customers" not in xl.sheet_names or "technicians" not in xl.sheet_names:
        raise ValueError("Excel must contain sheets named 'customers' and 'technicians'.")

    dfc = pd.read_excel(xl, "customers")
    dft = pd.read_excel(xl, "technicians")
    dfc.columns = [c.strip().lower() for c in dfc.columns]
    dft.columns = [c.strip().lower() for c in dft.columns]

    customers = []
    for _, r in dfc.iterrows():
        c = Customer(r)
        lat = r.get("lat", None) if "lat" in dfc.columns else None
        lon = r.get("lon", None) if "lon" in dfc.columns else None
        if pd.notna(lat) and pd.notna(lon):
            try: c.lat, c.lon = float(lat), float(lon)
            except Exception: pass
        if (c.lat is None or c.lon is None) and api_key and c.address:
            coord = geocode_address_gmaps(api_key, c.address)
            if coord: c.lat, c.lon = coord
        customers.append(c)

    techs = []
    for _, r in dft.iterrows():
        t = Technician(r)
        lat = r.get("depot_lat", None) if "depot_lat" in dft.columns else r.get("lat", None) if "lat" in dft.columns else None
        lon = r.get("depot_lon", None) if "depot_lon" in dft.columns else r.get("lon", None) if "lon" in dft.columns else None
        if pd.notna(lat) and pd.notna(lon):
            try: t.depot_lat, t.depot_lon = float(lat), float(lon)
            except Exception: pass
        if (t.depot_lat is None or t.depot_lon is None) and api_key and t.depot_address:
            coord = geocode_address_gmaps(api_key, t.depot_address)
            if coord: t.depot_lat, t.depot_lon = coord
        techs.append(t)

    return techs, customers, dft, dfc

def export_scenario_to_excel(techs: List[Technician], customers: List[Customer]) -> bytes:
    t_rows = []
    for t in techs:
        row = {
            "id": t.id, "name": t.name, "depot_address": t.depot_address,
            "capacity_min": t.capacity_min, "shift_start": t.shift_start, "shift_end": t.shift_end,
            "color": t.color_hex, "depot_lat": t.depot_lat, "depot_lon": t.depot_lon,
        }
        for s in SKILL_OPTIONS: row[s] = (s in t.skills)
        t_rows.append(row)
    dft = pd.DataFrame(t_rows)

    c_rows = []
    for c in customers:
        row = {
            "id": c.id, "name": c.name, "address": c.address,
            "service_min": c.service_min, "window_start": c.window_start, "window_end": c.window_end,
            "priority": c.priority, "lat": c.lat, "lon": c.lon,
        }
        for s in SKILL_OPTIONS: row[s] = (s in c.required_skills)
        c_rows.append(row)
    dfc = pd.DataFrame(c_rows)

    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as xw:
        dft.to_excel(xw, "technicians", index=False)
        dfc.to_excel(xw, "customers", index=False)
    bio.seek(0)
    return bio.read()

# ================== Google Directions polyline ==================
@st.cache_data(show_spinner=True, ttl=300, max_entries=128)
def fetch_directions_polyline(api_key, origin, waypoints, destination):
    gm = gmaps_client(api_key)
    if not gm:
        return None
    try:
        o = {"lat": origin[0], "lng": origin[1]}
        d = {"lat": destination[0], "lng": destination[1]}
        wps = [{"lat": lat, "lng": lon} for (lat, lon) in waypoints] if waypoints else None
        res = gm.directions(origin=o, destination=d, waypoints=wps, mode="driving")
        if not res:
            return None
        from googlemaps.convert import decode_polyline
        path = []
        if "overview_polyline" in res[0] and res[0]["overview_polyline"]:
            path = decode_polyline(res[0]["overview_polyline"]["points"])
        else:
            for leg in res[0].get("legs", []):
                for step in leg.get("steps", []):
                    seg = decode_polyline(step["polyline"]["points"])
                    path.extend(seg)
        return [[pt["lng"], pt["lat"]] for pt in path] if path else None
    except Exception:
        return None

def google_maps_route_link(tech, return_to_depot=False):
    if not tech.route or tech.depot_lat is None or tech.depot_lon is None:
        return ""
    origin = _fmt_latlon(tech.depot_lat, tech.depot_lon)
    ordered = sorted(tech.route, key=lambda r: r["start"])
    waypoints = [_fmt_latlon(s["lat"], s["lon"]) for s in ordered]
    destination = origin if return_to_depot else (waypoints[-1] if waypoints else origin)
    params = {"api": "1", "origin": origin, "destination": destination, "travelmode": "driving"}
    if waypoints:
        params["waypoints"] = "|".join(waypoints[:-1] if destination == waypoints[-1] else waypoints)
    return "https://www.google.com/maps/dir/?" + urlencode(params, quote_via=quote_plus)

# ============== Embedded Google Map (no pydeck) =================
def render_google_map_embed(api_key: str, techs: List[Technician], return_to_depot: bool):
    if not api_key:
        st.info("Paste your Google Maps API key in the sidebar to view the map.")
        return

    layers = []
    center = None
    for t in techs:
        if t.depot_lat is None or not t.route:
            continue
        steps = sorted(t.route, key=lambda r: r["start"])
        origin = (t.depot_lat, t.depot_lon)
        dest = (steps[-1]["lat"], steps[-1]["lon"])
        waypoints = [(s["lat"], s["lon"]) for s in steps[:-1]] if len(steps) > 1 else []
        polyline = fetch_directions_polyline(api_key, origin, waypoints, dest) or \
                   [[origin[1], origin[0]]] + [[s["lon"], s["lat"]] for s in steps]

        layers.append({
            "tech": t.name,
            "color": t.color_hex or "#1f77b4",
            "depot": {"lat": t.depot_lat, "lon": t.depot_lon},
            "stops": [{"name": s["customer_name"], "lat": s["lat"], "lon": s["lon"],
                       "ts": s["start"].strftime("%H:%M")} for s in steps],
            "path": polyline,
        })
        if center is None:
            center = {"lat": steps[0]["lat"], "lon": steps[0]["lon"]}

    if center is None:
        st.info("No solved routes to display yet.")
        return

    html = f"""
    <html>
      <head>
        <meta name="viewport" content="initial-scale=1, width=device-width" />
        <style>html, body, #map {{ height: 600px; margin: 0; padding: 0; }}</style>
        <script src="https://maps.googleapis.com/maps/api/js?key={api_key}"></script>
      </head>
      <body>
        <div id="map"></div>
        <script>
          const layers = {json.dumps(layers)};
          function init() {{
            const map = new google.maps.Map(document.getElementById('map'), {{
              center: {{lat: {center['lat']}, lng: {center['lon']} }},
              zoom: 11,
              mapTypeId: google.maps.MapTypeId.ROADMAP
            }});
            layers.forEach(layer => {{
              new google.maps.Marker({{
                position: {{lat: layer.depot.lat, lng: layer.depot.lon}},
                map: map,
                label: 'D',
                title: layer.tech + " depot"
              }});
              layer.stops.forEach((s, idx) => {{
                new google.maps.Marker({{
                  position: {{lat: s.lat, lng: s.lon}},
                  map: map,
                  label: String(idx+1),
                  title: s.name + " (" + s.ts + ")"
                }});
              }});
              const path = layer.path.map(p => {{ return {{lat: p[1], lng: p[0]}}; }});
              new google.maps.Polyline({{
                path: path,
                geodesic: true,
                strokeColor: layer.color,
                strokeOpacity: 0.9,
                strokeWeight: 4,
                map: map
              }});
            }});
          }}
          window.onload = init;
        </script>
      </body>
    </html>
    """
    st.components.v1.html(html, height=620, scrolling=False)

# ================== Google Distance Matrix (optional for solver) ==================
@st.cache_data(show_spinner=True, ttl=180, max_entries=64)
def build_duration_matrices_google(api_key, techs, customers):
    gm = gmaps_client(api_key)
    if not gm or not techs or not customers:
        return None, None, None

    depots = [(t.depot_lat, t.depot_lon) for t in techs]
    custs  = [(c.lat, c.lon) for c in customers]
    if any(lat is None or lon is None for lat, lon in depots + custs):
        return None, None, None

    def _dm(origins, destinations):
        def _fmt(ll): return {"lat": ll[0], "lng": ll[1]}
        res = gm.distance_matrix(
            origins=[_fmt(o) for o in origins],
            destinations=[_fmt(d) for d in destinations],
            mode="driving",
            units="metric"
        )
        out = np.zeros((len(origins), len(destinations)), dtype=float)
        for i, row in enumerate(res.get("rows", [])):
            for j, elem in enumerate(row.get("elements", [])):
                if elem.get("status") == "OK" and "duration" in elem:
                    out[i, j] = elem["duration"]["value"] / 60.0
                else:
                    out[i, j] = travel_minutes(origins[i][0], origins[i][1],
                                               destinations[j][0], destinations[j][1], kph=40.0)
        return out

    D_sc = _dm(depots, custs)  # depot->customer
    D_cc = _dm(custs, custs)   # customer->customer
    D_cs = _dm(custs, depots)  # customer->depot

    K = range(len(techs))
    I = range(len(customers))
    t_s_i = {(k, i): float(D_sc[k, i]) for k in K for i in I}
    t_i_j = {(i, j): float(D_cc[i, j]) for i in I for j in I}
    t_i_e = {(k, i): float(D_cs[i, k]) for k in K for i in I}
    return t_s_i, t_i_j, t_i_e

# ================== MILP (Gurobi) ==================
def solve_with_gurobi(techs: List[Technician], customers: List[Customer], avg_kph=40.0,
                      must_serve_all=False, return_to_depot=False,
                      gmaps_api_key=None, use_google_times=False):
    if gp is None:
        raise RuntimeError("Gurobi not available in this environment. Install & license gurobipy.")

    valid_techs = [t for t in techs if (t.depot_lat is not None and t.depot_lon is not None)]
    techs = valid_techs
    if not techs:
        raise RuntimeError("No technicians with valid depot coordinates (check addresses).")

    customers_geocoded = [c for c in customers if (c.lat is not None and c.lon is not None)]
    I = range(len(customers_geocoded))
    K = range(len(techs))
    cust_id_to_i = {customers_geocoded[i].id: i for i in I}
    tech_id_to_k  = {techs[k].id: k for k in K}

    def tmin(a, b):
        return travel_minutes(a[0], a[1], b[0], b[1], kph=avg_kph)
    t_s_i = {(k, i): tmin((techs[k].depot_lat, techs[k].depot_lon), (customers_geocoded[i].lat, customers_geocoded[i].lon))
             for k in K for i in I}
    t_i_j = {(i, j): (0.0 if i == j else tmin((customers_geocoded[i].lat, customers_geocoded[i].lon),
                                              (customers_geocoded[j].lat, customers_geocoded[j].lon)))
             for i in I for j in I}
    t_i_e = {(k, i): tmin((customers_geocoded[i].lat, customers_geocoded[i].lon),
                          (techs[k].depot_lat, techs[k].depot_lon)) for k in K for i in I}

    if use_google_times and gmaps_api_key:
        ts, tij, tie = build_duration_matrices_google(gmaps_api_key, techs, customers_geocoded)
        if ts is not None and tij is not None and tie is not None:
            t_s_i, t_i_j, t_i_e = ts, tij, tie

    a_i = [c.window_start for c in customers_geocoded] or [DEFAULT_TZ_ANCHOR]
    b_i = [c.window_end for c in customers_geocoded] or [DEFAULT_TZ_ANCHOR + timedelta(hours=10)]
    earliest = min(a_i); latest = max(b_i)

    max_travel = max(list(t_i_j.values()) + list(t_s_i.values()) + list(t_i_e.values())) if I else 0.0
    max_service = max([c.service_min for c in customers_geocoded]) if customers_geocoded else 0.0
    M = (latest - earliest).total_seconds()/60.0 + max_travel + max_service + 60.0

    eligible = {(k, i): customers_geocoded[i].required_skills.issubset(techs[k].skills) for k in K for i in I}

    m = gp.Model("tech_routing_tw_address")

    x_ij = m.addVars([(k, i, j) for k in K for i in I for j in I if i != j], vtype=GRB.BINARY, name="x")
    x_s = m.addVars([(k, i) for k in K for i in I], vtype=GRB.BINARY, name="xs")
    x_e = m.addVars([(k, i) for k in K for i in I], vtype=GRB.BINARY, name="xe")
    y = m.addVars(I, vtype=GRB.BINARY, name="y")

    def minutes_from_ref(dt):
        return (dt - earliest).total_seconds()/60.0
    a_min = {i: minutes_from_ref(customers_geocoded[i].window_start) for i in I}
    b_min = {i: minutes_from_ref(customers_geocoded[i].window_end) for i in I}
    T = m.addVars(I, lb=0.0, ub=(max(b_min.values())+600 if I else 1e4), name="T")

    if must_serve_all:
        for i in I:
            y[i].lb = 1.0
            y[i].ub = 1.0

    # coverage
    for i in I:
        incoming = gp.quicksum(x_s[k, i] for k in K) + gp.quicksum(x_ij[k, j, i] for k in K for j in I if j != i)
        outgoing = gp.quicksum(x_e[k, i] for k in K) + gp.quicksum(x_ij[k, i, j] for k in K for j in I if j != i)
        m.addConstr(incoming == y[i])
        m.addConstr(outgoing == y[i])

    # flow + starts/ends per k
    for k in K:
        m.addConstr(gp.quicksum(x_s[k, i] for i in I) <= 1)
        m.addConstr(gp.quicksum(x_e[k, i] for i in I) <= 1)
        for i in I:
            m.addConstr(
                gp.quicksum(x_ij[k, i, j] for j in I if j != i) + x_e[k, i]
                ==
                gp.quicksum(x_ij[k, j, i] for j in I if j != i) + x_s[k, i]
            )

    # skills
    for k in K:
        for i in I:
            if not eligible[(k, i)]:
                m.addConstr(x_s[k, i] == 0)
                m.addConstr(x_e[k, i] == 0)
                for j in I:
                    if j != i:
                        m.addConstr(x_ij[k, i, j] == 0)
                        m.addConstr(x_ij[k, j, i] == 0)

    # capacity (sum service on starts)
    for k in K:
        m.addConstr(gp.quicksum(customers_geocoded[i].service_min * x_s[k, i] for i in I) <= techs[k].capacity_min)

    # shift bounds for first service and continuation
    shift_start = [(techs[k].shift_start - earliest).total_seconds()/60.0 for k in K]
    shift_end   = [(techs[k].shift_end   - earliest).total_seconds()/60.0 for k in K]
    for k in K:
        for i in I:
            m.addConstr(T[i] >= shift_start[k] + t_s_i[k, i] - M*(1 - x_s[k, i]))
            m.addConstr(T[i] + customers_geocoded[i].service_min <= shift_end[k] + M*(1 - x_s[k, i]))

    # sequencing + end within shift
    for k in K:
        for i in I:
            for j in I:
                if i == j: continue
                m.addConstr(T[j] >= T[i] + customers_geocoded[i].service_min + t_i_j[i, j] - M*(1 - x_ij[k, i, j]))
                m.addConstr(T[i] + customers_geocoded[i].service_min + t_i_j[i, j] <= shift_end[k] + M*(1 - x_ij[k, i, j]))

    # return to depot
    if return_to_depot:
        for k in K:
            for i in I:
                m.addConstr(T[i] + customers_geocoded[i].service_min + t_i_e[k, i] <= shift_end[k] + M*(1 - x_e[k, i]))

    # customer time windows
    for i in I:
        m.addConstr(T[i] >= a_min[i] - M*(1 - y[i]))
        m.addConstr(T[i] <= b_min[i] + M*(1 - y[i]))

    travel_cost = gp.quicksum(t_s_i[k, i] * x_s[k, i] for k in K for i in I) \
                + gp.quicksum(t_i_j[i, j] * x_ij[k, i, j] for k in K for i in I for j in I if i != j) \
                + gp.quicksum(t_i_e[k, i] * x_e[k, i] for k in K for i in I)
    skip_pen = gp.quicksum(1e5 * (1 - y[i]) for i in I)
    m.setObjective(travel_cost + skip_pen, GRB.MINIMIZE)
    m.Params.OutputFlag = 0
    m.Params.TimeLimit = 20
    m.optimize()

    status = int(m.Status)
    if status not in [GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.SUBOPTIMAL]:
        raise RuntimeError(f"Gurobi solve failed, status={status}")

    xs_val = {(k, i): 1 if x_s[k, i].X > 0.5 else 0 for k in K for i in I}
    xij_val = {(k, i, j): 1 if x_ij[k, i, j].X > 0.5 else 0 for k in K for i in I for j in I if i != j}
    y_val = {i: y[i].X for i in I}
    T_val = {i: T[i].X for i in I}

    tech_routes = {k: [] for k in K}
    for k in K:
        starts = [i for i in I if xs_val[k, i] == 1]
        if not starts: continue
        i = starts[0]
        order = 1
        while True:
            if y_val.get(i, 0) < 0.5:
                break
            c = customers_geocoded[i]
            tech_routes[k].append({
                "seq": order,
                "customer_id": c.id,
                "cust_index": i,
                "lat": c.lat, "lon": c.lon,
                "start_min": T_val[i],
                "finish_min": T_val[i] + c.service_min
            })
            nxt = None
            for j in I:
                if i != j and xij_val.get((k, i, j), 0) == 1:
                    nxt = j; break
            if nxt is None: break
            order += 1; i = nxt

    earliest_anchor = earliest
    results = []
    for k in K:
        for stop in tech_routes[k]:
            start_dt = earliest_anchor + timedelta(minutes=stop["start_min"])
            finish_dt = earliest_anchor + timedelta(minutes=stop["finish_min"])
            results.append({
                "Technician": techs[k].name,
                "Seq": stop["seq"],
                "Customer": customers_geocoded[stop["cust_index"]].name,
                "Start": start_dt.strftime("%Y-%m-%d %H:%M"),
                "Finish": finish_dt.strftime("%Y-%m-%d %H:%M"),
                "Lat": stop["lat"], "Lon": stop["lon"]
            })
            techs[k].route.append({
                "customer_id": customers_geocoded[stop["cust_index"]].id,
                "customer_name": customers_geocoded[stop["cust_index"]].name,
                "cust_index": stop["cust_index"],
                "lat": stop["lat"], "lon": stop["lon"],
                "start": start_dt, "finish": finish_dt
            })

    served_ids = {s["customer_id"] for t in techs for s in t.route}
    unserved = [c for c in customers if c.id not in served_ids]

    total_travel = float(
        sum(t_s_i[k, i] * xs_val[k, i] for k in K for i in I) +
        sum(t_i_j[i, j] * xij_val.get((k, i, j), 0) for k in K for i in I for j in I if i != j)
    )
    used_mats = (t_s_i, t_i_j, t_i_e)
    index_maps = {"cust_id_to_i": cust_id_to_i, "tech_id_to_k": tech_id_to_k}
    return techs, results, unserved, total_travel, used_mats, earliest_anchor, index_maps

# ================== Itineraries + Daily Totals ==================
def build_itineraries(techs_solved, customers, used_mats, earliest_anchor, return_to_depot):
    t_s_i, t_i_j, t_i_e = used_mats
    cust_by_id = {c.id: c for c in customers}
    cust_index = {c.id: idx for idx, c in enumerate([c for c in customers if c.lat is not None and c.lon is not None])}

    per_tech = {}
    rows_all = []
    totals = {}

    for tech_k, t in enumerate(techs_solved):
        steps = sorted(t.route, key=lambda r: r["start"])
        if not steps or t.depot_lat is None:
            per_tech[t.name] = pd.DataFrame([])
            totals[t.name] = {"total_service": 0.0, "total_travel": 0.0, "total_early_wait": 0.0,
                              "day_minutes": 0.0, "first_depart": "", "last_finish": ""}
            continue

        total_travel = 0.0
        total_service = 0.0
        total_early = 0.0

        first = steps[0]
        i_first = first["cust_index"]
        travel0 = t_s_i.get((tech_k, i_first), 0.0)
        total_travel += travel0
        depart_time = first["start"] - timedelta(minutes=travel0)

        rows = []
        last_i = i_first
        for k, stp in enumerate(steps, start=1):
            c = cust_by_id[stp["customer_id"]]
            win_start = c.window_start
            win_end   = c.window_end
            svc_min   = c.service_min
            total_service += svc_min

            if k == 1:
                tmin_prev = travel0
            else:
                tmin_prev = t_i_j.get((last_i, stp["cust_index"]), 0.0)
                total_travel += tmin_prev

            start_dt = stp["start"]
            finish_dt = stp["finish"]

            # --------- FIXED WINDOW LOGIC (arrival-based) ----------
            # Early wait only if arrival is BEFORE window start
            early_wait = 0.0
            if start_dt < win_start:
                early_wait = round((win_start - start_dt).total_seconds()/60.0, 1)

            # Late only if arrival is AFTER the window END
            late_start = 0.0
            if start_dt > win_end:
                late_start = round((start_dt - win_end).total_seconds()/60.0, 1)

            # Optional stricter rule: also mark late when FINISH exceeds window end
            late_finish = 0.0
            if finish_dt > win_end:
                late_finish = round((finish_dt - win_end).total_seconds()/60.0, 1)

            # Choose rule: (keep stricter — counts late if arrival OR finish past end)
            late_min = max(late_start, late_finish)

            on_time = (late_min == 0.0)
            # -------------------------------------------------------

            row = {
                "Technician": t.name,
                "Seq": k,
                "Customer": c.name,
                "Arrive (planned)": start_dt.strftime("%Y-%m-%d %H:%M"),
                "Finish": finish_dt.strftime("%Y-%m-%d %H:%M"),
                "Window Start": win_start.strftime("%Y-%m-%d %H:%M"),
                "Window End": win_end.strftime("%Y-%m-%d %H:%M"),
                "On time": "✅" if on_time else "❌",
                "Early wait (min)": early_wait,
                "Late (min)": late_min,
                "Service (min)": svc_min,
                "Travel from prev (min)": round(tmin_prev, 1),
            }
            rows.append(row)
            rows_all.append(row)

            last_i = stp["cust_index"]

        last_finish = steps[-1]["finish"]
        if return_to_depot:
            back_min = t_i_e.get((tech_k, steps[-1]["cust_index"]), 0.0)
            total_travel += back_min
            last_finish = last_finish + timedelta(minutes=back_min)

        day_minutes = round((last_finish - depart_time).total_seconds()/60.0, 1)

        per_tech[t.name] = pd.DataFrame(rows)
        totals[t.name] = {
            "total_service": round(total_service, 1),
            "total_travel": round(total_travel, 1),
            "total_early_wait": round(total_early, 1),
            "day_minutes": day_minutes,
            "first_depart": depart_time.strftime("%Y-%m-%d %H:%M"),
            "last_finish": last_finish.strftime("%Y-%m-%d %H:%M"),
        }

    combined = pd.DataFrame(rows_all)
    return per_tech, combined, totals

# ================== Narrative itineraries ==================
def build_narrative_itineraries(
    techs_solved, customers, used_mats, earliest_anchor, return_to_depot: bool, horizon_hours: int = 12
):
    from datetime import timedelta
    t_s_i, t_i_j, t_i_e = used_mats
    cust_list = [c for c in customers if c.lat is not None and c.lon is not None]
    cust_index = {c.id: i for i, c in enumerate(cust_list)}
    cust_by_id = {c.id: c for c in customers}
    horizon_start = earliest_anchor
    out = {}

    for k, tech in enumerate(techs_solved):
        rows = []
        step_no = 1
        if not tech.route or tech.depot_lat is None:
            rows.append({
                "Step": step_no, "Action": "Idle at depot",
                "From": f"{tech.name} depot", "To": "",
                "Depart": horizon_start.strftime("%Y-%m-%d %H:%M"),
                "Arrive": "", "Travel (min)": "", "Wait (min)": "", "Service (min)": "", "Notes": "No assigned jobs"
            })
            out[tech.name] = pd.DataFrame(rows); continue

        stops = sorted(tech.route, key=lambda r: r["start"])
        first = stops[0]; i_first = cust_index[first["customer_id"]]
        travel0_min = t_s_i.get((k, i_first), 0.0)
        depart0 = horizon_start; arrive0 = depart0 + timedelta(minutes=travel0_min)
        svc_start_planned = first["start"]
        wait0 = max(0.0, (svc_start_planned - arrive0).total_seconds()/60.0)

        rows.append({
            "Step": step_no, "Action": "Drive",
            "From": f"{tech.name} depot", "To": first["customer_name"],
            "Depart": depart0.strftime("%Y-%m-%d %H:%M"),
            "Arrive": arrive0.strftime("%Y-%m-%d %H:%M"),
            "Travel (min)": round(travel0_min, 1),
            "Wait (min)": round(wait0, 1) if wait0 > 0 else 0,
            "Service (min)": "",
            "Notes": "Start-of-day drive to first job"
        }); step_no += 1

        if wait0 > 0.0:
            rows.append({
                "Step": step_no, "Action": "Wait",
                "From": first["customer_name"], "To": "",
                "Depart": arrive0.strftime("%Y-%m-%d %H:%M"),
                "Arrive": svc_start_planned.strftime("%Y-%m-%d %H:%M"),
                "Travel (min)": 0, "Wait (min)": round(wait0, 1), "Service (min)": "",
                "Notes": "Arrived early; waiting for window"
            }); step_no += 1

        c_first = cust_by_id[first["customer_id"]]
        svc_end = first["finish"]
        rows.append({
            "Step": step_no, "Action": "Service",
            "From": first["customer_name"], "To": "",
            "Depart": svc_start_planned.strftime("%Y-%m-%d %H:%M"),
            "Arrive": svc_end.strftime("%Y-%m-%d %H:%M"),
            "Travel (min)": 0, "Wait (min)": 0, "Service (min)": c_first.service_min,
            "Notes": f"Window [{c_first.window_start:%H:%M}-{c_first.window_end:%H:%M}]"
        }); step_no += 1

        prev_idx = i_first; prev_finish = svc_end
        for s in stops[1:]:
            i_next = cust_index[s["customer_id"]]
            tmin = t_i_j.get((prev_idx, i_next), 0.0)
            depart = prev_finish; arrive = depart + timedelta(minutes=tmin)
            svc_start_planned = s["start"]
            wait = max(0.0, (svc_start_planned - arrive).total_seconds()/60.0)

            rows.append({
                "Step": step_no, "Action": "Drive",
                "From": cust_by_id[cust_list[prev_idx].id].name, "To": s["customer_name"],
                "Depart": depart.strftime("%Y-%m-%d %H:%M"),
                "Arrive": arrive.strftime("%Y-%m-%d %H:%M"),
                "Travel (min)": round(tmin, 1), "Wait (min)": round(wait, 1) if wait > 0 else 0,
                "Service (min)": "", "Notes": ""
            }); step_no += 1

            if wait > 0.0:
                rows.append({
                    "Step": step_no, "Action": "Wait",
                    "From": s["customer_name"], "To": "",
                    "Depart": arrive.strftime("%Y-%m-%d %H:%M"),
                    "Arrive": svc_start_planned.strftime("%Y-%m-%d %H:%M"),
                    "Travel (min)": 0, "Wait (min)": round(wait, 1), "Service (min)": "",
                    "Notes": "Arrived early; waiting for window"
                }); step_no += 1

            c_next = cust_by_id[s["customer_id"]]
            svc_end = s["finish"]
            rows.append({
                "Step": step_no, "Action": "Service",
                "From": s["customer_name"], "To": "",
                "Depart": svc_start_planned.strftime("%Y-%m-%d %H:%M"),
                "Arrive": svc_end.strftime("%Y-%m-%d %H:%M"),
                "Travel (min)": 0, "Wait (min)": 0, "Service (min)": c_next.service_min,
                "Notes": f"Window [{c_next.window_start:%H:%M}-{c_next.window_end:%H:%M}]"
            }); step_no += 1

            prev_idx = i_next; prev_finish = svc_end

        if return_to_depot:
            back_min = t_i_e.get((k, prev_idx), 0.0)
            depart = prev_finish; arrive = depart + timedelta(minutes=back_min)
            rows.append({
                "Step": step_no, "Action": "Drive",
                "From": c_next.name, "To": f"{tech.name} depot",
                "Depart": depart.strftime("%Y-%m-%d %H:%M"),
                "Arrive": arrive.strftime("%Y-%m-%d %H:%M"),
                "Travel (min)": round(back_min, 1), "Wait (min)": 0, "Service (min)": "",
                "Notes": "Return to depot"
            }); step_no += 1

        out[tech.name] = pd.DataFrame(rows)

    return out

# ================== Streamlit App ==================
st.set_page_config(page_title="Gurobi Tech Routing (Google Maps)", layout="wide")
st.title("Technician Routing & Scheduling — Upload/Build → Solve → Google Maps")

# Sidebar: API key + settings + debug
with st.sidebar:
    st.subheader("Google Maps")
    gmaps_api_key = st.text_input("API key", value="", type="password",
                                  help="Paste your Google Maps API key (Geocoding + Places; Directions & Distance Matrix optional).")
    # --- Secrets fallback ---
    if not gmaps_api_key:
        gmaps_api_key = st.secrets.get("GMAPS_API_KEY", "")
    st.checkbox("Relax AU-only bias for suggestions", value=False, key="relax_bias")

    st.divider()
    st.caption("🔎 Debug autocomplete")
    dbg_q = st.text_input("Test query (debug)", "")
    if st.button("Run debug"):
        if not gmaps_api_key:
            st.error("Paste your API key above or set GMAPS_API_KEY in secrets.")
        else:
            try:
                gm = gmaps_client(gmaps_api_key)
                try:
                    preds = gm.places_autocomplete(
                        input_text=dbg_q,
                        types="geocode",
                        components=_components_for_bias()
                    )
                except TypeError:
                    preds = gm.places_autocomplete(
                        input=dbg_q,
                        types="geocode",
                        components=_components_for_bias()
                    )
                st.write("Autocomplete predictions:", preds)
            except Exception as e:
                st.error(f"Autocomplete error: {e}")

if gp is None:
    st.error("Gurobi (gurobipy) not available. Install and activate your Gurobi license to use this app.")
    st.stop()

# Session storage
for k, v in {
    "techs_ui": [],
    "customers_ui": [],
    "uploaded_techs": [],
    "uploaded_customers": [],
    "geocode_report": None,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

tab_scn, tab_solve = st.tabs(["📂 Scenario (Upload & Build)", "🧮 Solve & Google Map"])

with tab_scn:
    st.subheader("Upload Excel OR build the scenario below (you can do both).")
    st.caption("Excel schema (no lat/lon required — addresses geocoded automatically):")
    st.code(
        "technicians sheet:\n"
        "  id, name, depot_address, capacity_min, shift_start, shift_end, color,\n"
        "  " + ", ".join(SKILL_OPTIONS) + "  OR a single 'skills' column [, depot_lat, depot_lon]\n\n"
        "customers sheet:\n"
        "  id, name, address, service_min, window_start, window_end, priority,\n"
        "  " + ", ".join(SKILL_OPTIONS) + "  OR a single 'required_skills' column [, lat, lon]",
        language="text",
    )

    up = st.file_uploader("Upload .xlsx", type=["xlsx", "xls"])
    if up:
        if not gmaps_api_key:
            st.error("Provide your Google Maps API key (sidebar or secrets), then re-upload.")
        else:
            try:
                techs, customers, dft_raw, dfc_raw = load_excel(up, gmaps_api_key)
                st.success(f"Loaded {len(customers)} customers and {len(techs)} technicians from Excel.")
                st.session_state.uploaded_techs = techs
                st.session_state.uploaded_customers = customers
                with st.expander("Preview (from Excel): technicians"):
                    st.dataframe(pd.DataFrame([tech_to_row_display(t) for t in techs]), use_container_width=True, hide_index=True)
                with st.expander("Preview (from Excel): customers"):
                    st.dataframe(pd.DataFrame([cust_to_row_display(c) for c in customers]), use_container_width=True, hide_index=True)
            except Exception as e:
                st.error(f"Failed to parse: {e}")

    st.markdown("---")
    st.subheader("Build / Add via UI")

    colA, colB = st.columns(2, gap="large")

    with colA:
        st.markdown("**Add Technician**")
        with st.form("form_tech", clear_on_submit=False):
            t_name = st.text_input("Name", "", key="tech_name")
            t_addr_typed, t_addr_suggested = address_input("Depot address", key="tech_addr", api_key=gmaps_api_key,
                                                           placeholder="e.g., 333 Collins St, Melbourne")
            t_cap = st.number_input("Capacity (minutes)", value=480, step=30, key="tech_cap")
            t_skills = st.multiselect("Skills", SKILL_OPTIONS, default=["gas","electric"], key="tech_skills")
            t_start = st.time_input("Shift start", value=datetime.now().replace(hour=8, minute=0, second=0, microsecond=0).time(), key="tech_s")
            t_end = st.time_input("Shift end", value=datetime.now().replace(hour=17, minute=0, second=0, microsecond=0).time(), key="tech_e")
            t_color = st.color_picker("Color", "#1f77b4", key="tech_col")

            submit_t = st.form_submit_button("Add technician")
            if submit_t and t_name.strip():
                t_addr = t_addr_suggested or t_addr_typed
                row = {
                    "id": t_name, "name": t_name, "depot_address": t_addr,
                    "capacity_min": int(t_cap),
                    "shift_start": DEFAULT_TZ_ANCHOR + timedelta(hours=t_start.hour, minutes=t_start.minute),
                    "shift_end": DEFAULT_TZ_ANCHOR + timedelta(hours=t_end.hour, minutes=t_end.minute),
                    "color": t_color,
                    "skills": ", ".join(t_skills),
                }
                for s in SKILL_OPTIONS: row[s] = (s in t_skills)
                t = Technician(row)
                if gmaps_api_key and t.depot_address:
                    coord, reason = _try_all_gmaps_methods(gmaps_api_key, t.depot_address)
                    if coord:
                        t.depot_lat, t.depot_lon = coord
                st.session_state.techs_ui.append(t)
                st.success(f"Added technician {t_name}")

        techs_all = st.session_state.uploaded_techs + st.session_state.techs_ui
        st.markdown("**Technicians in scenario**")
        if techs_all:
            st.dataframe(pd.DataFrame([tech_to_row_display(t) for t in techs_all]), use_container_width=True, hide_index=True)
        else:
            st.info("No technicians yet (upload or add via form).")

        c1, c2 = st.columns(2)
        if c1.button("Clear UI technicians"): st.session_state.techs_ui = []
        if c2.button("Clear uploaded technicians"): st.session_state.uploaded_techs = []

    with colB:
        st.markdown("**Add Customer**")
        with st.form("form_cust", clear_on_submit=False):
            c_name = st.text_input("Customer ID/Name", "", key="cust_name")
            c_addr_typed, c_addr_suggested = address_input("Address", key="cust_addr", api_key=gmaps_api_key,
                                                           placeholder="e.g., Flinders Street Station, Melbourne")
            c_service = st.number_input("Service (minutes)", value=60, step=15, key="cust_serv")
            c_win_start = st.time_input("Window start", value=datetime.now().replace(hour=9, minute=0, second=0, microsecond=0).time(), key="cust_s")
            c_win_end = st.time_input("Window end", value=datetime.now().replace(hour=15, minute=0, second=0, microsecond=0).time(), key="cust_e")
            c_skills = st.multiselect("Required skills", SKILL_OPTIONS, default=["gas"], key="cust_skills")
            c_priority = st.number_input("Priority (1..3)", value=1, min_value=1, max_value=3, key="cust_pr")

            submit_c = st.form_submit_button("Add customer")
            if submit_c and c_name.strip():
                c_addr = c_addr_suggested or c_addr_typed
                row = {
                    "id": c_name, "name": c_name, "address": c_addr,
                    "service_min": int(c_service),
                    "window_start": DEFAULT_TZ_ANCHOR + timedelta(hours=c_win_start.hour, minutes=c_win_start.minute),
                    "window_end": DEFAULT_TZ_ANCHOR + timedelta(hours=c_win_end.hour, minutes=c_win_end.minute),
                    "priority": int(c_priority),
                    "required_skills": ", ".join(c_skills),
                }
                for s in SKILL_OPTIONS: row[s] = (s in c_skills)
                c = Customer(row)
                if gmaps_api_key and c.address:
                    coord, reason = _try_all_gmaps_methods(gmaps_api_key, c.address)
                    if coord:
                        c.lat, c.lon = coord
                st.session_state.customers_ui.append(c)
                st.success(f"Added customer {c_name}")

        customers_all = st.session_state.uploaded_customers + st.session_state.customers_ui
        st.markdown("**Customers in scenario**")
        if customers_all:
            st.dataframe(pd.DataFrame([cust_to_row_display(c) for c in customers_all]), use_container_width=True, hide_index=True)
        else:
            st.info("No customers yet (upload or add via form).")

        c3, c4 = st.columns(2)
        if c3.button("Clear UI customers"): st.session_state.customers_ui = []
        if c4.button("Clear uploaded customers"): st.session_state.uploaded_customers = []

    # === Diagnostics: who is missing coordinates ===
    techs_all = st.session_state.uploaded_techs + st.session_state.techs_ui
    customers_all = st.session_state.uploaded_customers + st.session_state.customers_ui
    missing_tech = [t for t in techs_all if (t.depot_lat is None or t.depot_lon is None)]
    missing_cust = [c for c in customers_all if (c.lat is None or c.lon is None)]

    with st.expander("🔎 Rows missing coordinates"):
        if not missing_tech and not missing_cust:
            st.caption("All good — no missing lat/lon.")
        else:
            if missing_tech:
                st.write("**Technicians:**")
                st.dataframe(pd.DataFrame([{"name": t.name, "depot_address": t.depot_address} for t in missing_tech]),
                             hide_index=True, use_container_width=True)
            if missing_cust:
                st.write("**Customers:**")
                st.dataframe(pd.DataFrame([{"name": c.name, "address": c.address} for c in missing_cust]),
                             hide_index=True, use_container_width=True)

    # === Actions: geocode + cache clear ===
    st.markdown("#### Fix missing coordinates")
    col_fix1, col_fix2, col_fix3 = st.columns([2,2,2])
    with col_fix1:
        force_re = st.checkbox("Force re-geocode (bypass cache)", value=False,
                               help="(Info only) Core method already bypasses cache; keep on for retries.")
    with col_fix2:
        if st.button("Geocode missing coordinates now"):
            report = geocode_entities_inplace(
                gmaps_api_key,
                tech_lists=[st.session_state.uploaded_techs, st.session_state.techs_ui],
                cust_lists=[st.session_state.uploaded_customers, st.session_state.customers_ui],
                force=force_re
            )
            st.session_state["geocode_report"] = report
            st.success(f"Geocoded → depots: {report['techs']}, customers: {report['customers']}. Failed: {report['failed']}.")

    with col_fix3:
        if st.button("Clear geocode & suggestion caches"):
            geocode_address_gmaps.clear()
            address_suggestions_gmaps.clear()
            st.success("Cleared geocode/suggestion caches.")
            st.rerun()

    # === Show geocode results (persistent) ===
    if st.session_state.get("geocode_report"):
        rpt = st.session_state["geocode_report"]

        st.markdown("##### Geocode results (this run)")
        cL, cR = st.columns(2)
        with cL:
            st.metric("Depots updated", rpt["techs"])
            st.metric("Customers updated", rpt["customers"])
        with cR:
            st.metric("Failed lookups", rpt["failed"])

        if rpt["changes"]:
            st.write("**Updated coordinates**")
            df_ok = pd.DataFrame(rpt["changes"])
            cols = ["entity","name","address","old_lat","old_lon","new_lat","new_lon","method"]
            st.dataframe(df_ok[cols], use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Download updated coords (CSV)",
                df_ok[cols].to_csv(index=False).encode("utf-8"),
                file_name="geocode_updates.csv",
                mime="text/csv"
            )

        if rpt["failures"]:
            st.write("**Failed lookups**")
            df_fail = pd.DataFrame(rpt["failures"])
            st.dataframe(df_fail[["entity","name","address","reason"]], use_container_width=True, hide_index=True)

    st.markdown("---")
    techs_export = st.session_state.uploaded_techs + st.session_state.techs_ui
    custs_export = st.session_state.uploaded_customers + st.session_state.customers_ui
    if techs_export or custs_export:
        payload = export_scenario_to_excel(techs_export, custs_export)
        st.download_button("⬇️ Download scenario (Excel)", data=payload, file_name="scenario.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    else:
        st.caption("Add or upload data to enable scenario export.")

with tab_solve:
    st.subheader("Solve with Gurobi & View on Google Maps")
    kph = st.slider("Avg speed (km/h)", 10, 90, 40, 5)
    use_google_times = st.checkbox("Use Google road travel times (Distance Matrix)", value=False,
                                   help="Requires API key; otherwise Haversine+avg speed is used.")
    must_serve_all = st.checkbox("All jobs must be served (no skipping)", value=False)
    return_to_depot = st.checkbox("Return to depot (adds last trip to totals)", value=False)

    techs_src = st.session_state.uploaded_techs + st.session_state.techs_ui
    custs_src = st.session_state.uploaded_customers + st.session_state.customers_ui

    # Pre-solve geocode safety net
    if gmaps_api_key:
        for t in techs_src:
            if t.depot_lat is None and t.depot_address:
                coord, _ = _try_all_gmaps_methods(gmaps_api_key, t.depot_address)
                if coord: t.depot_lat, t.depot_lon = coord
        for c in custs_src:
            if c.lat is None and c.address:
                coord, _ = _try_all_gmaps_methods(gmaps_api_key, c.address)
                if coord: c.lat, c.lon = coord

    colL, colR = st.columns([1, 2], gap="large")

    with colL:
        if techs_src and custs_src:
            if st.button("Run Gurobi solver"):
                try:
                    techs_clone = []
                    palette = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2","#7f7f7f","#bcbd22","#17becf"]
                    for t in techs_src:
                        row = {"id": t.id, "name": t.name, "depot_address": t.depot_address,
                               "capacity_min": t.capacity_min, "shift_start": t.shift_start, "shift_end": t.shift_end,
                               "color": t.color_hex or palette[len(techs_clone) % len(palette)],
                               "skills": ", ".join(sorted(t.skills))}
                        for s in SKILL_OPTIONS: row[s] = (s in t.skills)
                        tc = Technician(row)
                        tc.depot_lat, tc.depot_lon = t.depot_lat, t.depot_lon
                        tc.color_hex = row["color"]
                        techs_clone.append(tc)

                    custs_clone = []
                    for c in custs_src:
                        row = {"id": c.id, "name": c.name, "address": c.address,
                               "service_min": c.service_min, "window_start": c.window_start, "window_end": c.window_end,
                               "priority": c.priority, "required_skills": ", ".join(sorted(c.required_skills))}
                        for s in SKILL_OPTIONS: row[s] = (s in c.required_skills)
                        cc = Customer(row); cc.lat, cc.lon = c.lat, c.lon
                        custs_clone.append(cc)

                    techs_solved, rows, unserved, total_travel, used_mats, earliest_anchor, index_maps = solve_with_gurobi(
                        techs_clone, custs_clone, avg_kph=kph,
                        must_serve_all=must_serve_all,
                        return_to_depot=return_to_depot,
                        gmaps_api_key=gmaps_api_key,
                        use_google_times=use_google_times
                    )
                    st.session_state.solution = (techs_solved, custs_clone, rows, unserved, total_travel,
                                                 used_mats, earliest_anchor, index_maps, return_to_depot)
                    st.success("Solve completed.")
                except Exception as e:
                    st.error(f"Solve error: {e}")
        else:
            st.info("Provide both technicians and customers (upload or add via UI in the Scenario tab).")

        if "solution" in st.session_state:
            techs_solved, custs, rows, unserved, total_travel, used_mats, earliest_anchor, index_maps, retflag = st.session_state.solution
            st.metric("Total customers", len(custs))
            st.metric("Assigned (rows)", len(rows))
            st.metric("Unserved", len(unserved))
            st.metric("Travel (minutes)", round(total_travel, 1))
            if rows:
                df_out = pd.DataFrame(rows)
                st.dataframe(df_out, use_container_width=True, hide_index=True)
                st.download_button("Download assignments (CSV)",
                                   df_out.to_csv(index=False).encode("utf-8"),
                                   file_name="assignments.csv",
                                   mime="text/csv")
            if unserved:
                st.warning("Unserved: " + ", ".join([u.name for u in unserved]))

            st.markdown("### Open routes in Google Maps")
            for t in techs_solved:
                link = google_maps_route_link(t, return_to_depot=retflag)
                if link:
                    st.markdown(f"- **{t.name}** → [Open in Google Maps]({link})")

            st.markdown("### Itineraries (step-by-step with time windows)")
            per_tech_tables, combined_itin, totals = build_itineraries(techs_solved, custs, used_mats, earliest_anchor, retflag)

            with st.expander("All technicians — combined itinerary"):
                if not combined_itin.empty:
                    def _hl(row):
                        try:
                            return ["background-color: #ffd6d6" if (row.get("Late (min)") not in ("", None) and float(row["Late (min)"]) > 0) else "" for _ in row]
                        except Exception:
                            return ["" for _ in row]
                    try:
                        st.dataframe(combined_itin.style.apply(_hl, axis=1), use_container_width=True, hide_index=True)
                    except Exception:
                        st.dataframe(combined_itin, use_container_width=True, hide_index=True)
                    st.download_button(
                        "⬇️ Download combined itinerary (CSV)",
                        combined_itin.to_csv(index=False).encode("utf-8"),
                        file_name="itinerary_all.csv",
                        mime="text/csv"
                    )
                else:
                    st.info("No assigned stops to display.")

            st.markdown("### Per-technician totals (day workload)")
            df_tot = pd.DataFrame.from_dict(totals, orient="index").reset_index(names=["Technician"])
            st.dataframe(df_tot, use_container_width=True, hide_index=True)
            st.download_button("⬇️ Download totals (CSV)",
                               df_tot.to_csv(index=False).encode("utf-8"),
                               file_name="totals_by_technician.csv",
                               mime="text/csv")

            st.markdown("### Narrative itineraries (start at depot; 12-hour horizon)")
            narratives = build_narrative_itineraries(
                techs_solved, custs, used_mats, earliest_anchor,
                return_to_depot=retflag, horizon_hours=12
            )
            for tech_name, df in narratives.items():
                with st.expander(f"Technician: {tech_name} — narrative"):
                    st.dataframe(df, use_container_width=True, hide_index=True)
                    st.download_button(
                        f"⬇️ Download {tech_name} narrative (CSV)",
                        df.to_csv(index=False).encode("utf-8"),
                        file_name=f"narrative_{tech_name}.csv",
                        mime="text/csv"
                    )

    with colR:
        st.subheader("Google Map (embedded)")
        if "solution" in st.session_state:
            techs_solved, custs, *_rest, retflag = st.session_state.solution
            render_google_map_embed(gmaps_api_key, techs_solved, return_to_depot=retflag)
        else:
            st.info("Solve first to render routes on Google Maps.")

st.caption("Time-window fix: arrival within [start, end] is on-time. 'Late' only when arrival or finish is after window end.")
