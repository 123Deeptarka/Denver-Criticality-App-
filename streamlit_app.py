"""Denver road criticality explorer (Streamlit).

For every road in the Denver network: how much total network travel time rises in the AM peak hour when that one
road is fully closed (exact static user-equilibrium re-solve per road), and where the traffic goes.

Data: data/roads.parquet and data/detours.npz (built by scripts/build_app_data.py in the hetgat-ta project).
Run:  streamlit run streamlit_app.py   (dark theme: .streamlit/config.toml)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

DATA = Path(__file__).resolve().parent / "data"
NOISE = 1000.0          # veh-min; |d_tstt| below this is within solver noise (gap 1e-4)
N_TRIPS = 384946
# colours chosen for a black background
GREY = [95, 95, 95, 150]
BLUE = [90, 160, 240, 230]
GAIN, LOSS = [240, 59, 32], [90, 170, 240]
RAMP = np.array([[254, 217, 118], [253, 141, 60], [227, 26, 28]], float)   # low -> high criticality
SEL_CORE, SEL_GLOW = [255, 255, 255, 255], [0, 229, 255, 110]               # selected road

st.set_page_config(page_title="Denver road criticality", layout="wide")


# ---------------------------------------------------------------- data
def _version(f):
    """Cache key that changes when a data file is replaced (redeploys keep the old cache otherwise)."""
    st_ = (DATA / f).stat()
    return f"{st_.st_size}-{st_.st_mtime_ns}"


@st.cache_data
def load_roads(version=None):
    r = pd.read_parquet(DATA / "roads.parquet")
    r["path"] = r.path.map(json.loads)
    r["name"] = r.name.replace("", "(unnamed)")
    r["label"] = r.name + " · " + r.fc_name.fillna("") + " · road " + r.road.astype(str)
    sol = r.status == "solved"
    r["d_vh"] = r.d_tstt / 60.0
    v = r.d_tstt.where(sol & (r.d_tstt >= NOISE))
    t = (np.log(v / NOISE) / np.log(v.max() / NOISE)).clip(0, 1)
    col = []
    for s, x in zip(r.status, t):
        if s in ("bridge", "disconnects"):
            col.append(BLUE)
        elif np.isnan(x):
            col.append(GREY)
        else:
            k = min(int(x * 2), 1); f = x * 2 - k
            col.append([*(RAMP[k] * (1 - f) + RAMP[k + 1] * f).round().astype(int).tolist(), 240])
    r["color"] = col
    r["width"] = np.where(t.notna(), 2 + 6 * t.fillna(0), np.where(r.status.isin(["bridge", "disconnects"]), 3, 1))
    r["tip"] = [_tip(row) for row in r.itertuples()]
    return r


def _tip(row):
    cut = (f"strands {row.lost_trips:,.0f} trips" + (" (study-area edge)" if row.lost_ext_share >= 0.5 else "")
           if row.lost_trips > 0 else "cuts off a part with no trips")
    s = {"solved": f"{row.d_vh:+,.0f} veh-h ({row.d_tstt_pct:+.2f}%) if closed",
         "no_flow": "no traffic in model", "bridge": cut, "disconnects": cut}.get(row.status, row.status)
    return f"<b>{row.name}</b><br/>{row.fc_name}<br/>{s}"


@st.cache_data
def load_detours(version=None):
    z = np.load(DATA / "detours.npz")
    pos = {int(c): i for i, c in enumerate(z["closure"])}
    return pos, z["indptr"], z["road"], z["delta"], z["vc"].astype(float), float(z["min_delta"])


def detour(road):
    pos, ip, rd, dl, vc, _ = load_detours(_version("detours.npz"))
    if road not in pos:
        return None
    i = pos[road]
    return pd.DataFrame({"road": rd[ip[i]:ip[i + 1]], "delta": dl[ip[i]:ip[i + 1]], "vc_after": vc[ip[i]:ip[i + 1]]})


def selected_layers(row):
    """Selected road: cyan glow + white core, plus a ring at its midpoint so even very short roads are visible."""
    p = pd.DataFrame({"road": [row.name], "path": [row.path], "tip": [row.tip]})
    mid = row.path[len(row.path) // 2]
    ring = pd.DataFrame({"road": [row.name], "pos": [mid], "tip": [row.tip]})
    return [pdk.Layer("PathLayer", p, id="sel_glow", get_path="path", get_color=SEL_GLOW, get_width=18,
                      width_units="'pixels'", cap_rounded=True),
            pdk.Layer("PathLayer", p, id="sel_core", get_path="path", get_color=SEL_CORE, get_width=5,
                      width_units="'pixels'", cap_rounded=True),
            pdk.Layer("ScatterplotLayer", ring, id="sel_ring", get_position="pos", get_radius=16,
                      radius_units="'pixels'", filled=False, stroked=True, get_line_color=SEL_GLOW[:3] + [255],
                      get_line_width=3, line_width_units="'pixels'")]


roads = load_roads(_version("roads.parquet"))
by_road = roads.set_index("road")
labels = roads.sort_values(["rank", "name"], na_position="last").label.tolist()
label_to_road = dict(zip(roads.label, roads.road))
n_solved = int((roads.status == "solved").sum())

# a click on the map (previous run) selects that road
ev = st.session_state.get("map")
if ev is not None:
    objs = (ev.get("selection") or {}).get("objects") or {}
    hit = (objs.get("roads") or objs.get("detour") or [None])[0]
    if hit is not None and hit.get("road") != st.session_state.get("_last_click"):
        st.session_state["_last_click"] = hit["road"]
        st.session_state["pick"] = by_road.loc[hit["road"], "label"]
if "pick" not in st.session_state:
    st.session_state["pick"] = labels[0]

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    pick = st.selectbox("Road (search or click the map)", labels, key="pick")
    road = label_to_road[pick]
    view = st.radio("Map", ["Criticality", "Detour"], index=1, horizontal=True)
    st.caption(f"AM peak · {N_TRIPS:,} trips · one road closed at a time")

sel = by_road.loc[road]
det = detour(road)

st.title("Denver road criticality")
col_map, col_info = st.columns([2.2, 1])

# ---------------------------------------------------------------- map
mid = sel.path[len(sel.path) // 2]
if view == "Criticality":
    layers = [pdk.Layer("PathLayer", roads[["road", "path", "color", "width", "tip"]], id="roads", get_path="path",
                        get_color="color", get_width="width", width_units="'pixels'", pickable=True,
                        auto_highlight=True, cap_rounded=True)]
    zoom = 9.4
    legend = (":orange[■] → :red[■] more critical   :gray[■] negligible   :blue[■] cuts off trips   "
              "⬜ selected")
else:
    layers = [pdk.Layer("PathLayer", roads[["road", "path", "tip"]], id="roads", get_path="path", get_color=GREY,
                        get_width=1, width_units="'pixels'", pickable=True)]
    if det is not None:
        d = det[det.road != road].merge(roads[["road", "path", "name", "fc_name"]], on="road")
        a = (d.delta.abs() / 1500).clip(0.15, 1)
        d["color"] = [[*(GAIN if x > 0 else LOSS), int(90 + 165 * f)] for x, f in zip(d.delta, a)]
        d["width"] = 1.5 + 6 * a
        d["tip"] = [f"<b>{n}</b><br/>{c}<br/>{x:+,.0f} veh/h · v/c {v:.2f}"
                    for n, c, x, v in zip(d.name, d.fc_name, d.delta, d.vc_after)]
        layers.append(pdk.Layer("PathLayer", d.sort_values("width")[["road", "path", "color", "width", "tip"]],
                                id="detour", get_path="path", get_color="color", get_width="width",
                                width_units="'pixels'", pickable=True, auto_highlight=True, cap_rounded=True))
    zoom = 10.5
    legend = ":red[■] gains traffic   :blue[■] loses traffic   ⬜ closed road"
layers += selected_layers(sel)

deck = pdk.Deck(layers=layers, initial_view_state=pdk.ViewState(latitude=mid[1], longitude=mid[0], zoom=zoom),
                map_provider="carto", map_style="dark",
                tooltip={"html": "{tip}", "style": {"fontSize": "13px", "backgroundColor": "#222", "color": "#eee"}})
with col_map:
    st.pydeck_chart(deck, on_select="rerun", selection_mode="single-object", key="map", height=650)
    st.caption(legend)

# ---------------------------------------------------------------- details
with col_info:
    st.subheader(sel["name"])
    st.caption(f"{sel.fc_name} · {sel.lanes_dir:.0f} lanes/dir · {sel.cap_vph:,.0f} veh/h · road {road}")
    if sel.status == "solved":
        st.metric("If closed", f"{sel.d_vh:+,.0f} veh-h" if abs(sel.d_vh) >= 100 else f"{sel.d_vh:+,.1f} veh-h",
                  f"{sel.d_tstt_pct:+.2f}% network travel time", delta_color="inverse")
        st.metric("Rank", f"{int(sel['rank']):,} / {n_solved:,}")
        st.metric("Traffic today", f"{sel.base_flow_2way:,.0f} veh/h", f"v/c {sel.base_vc_max:.2f}",
                  delta_color="off", delta_arrow="off")
        if abs(sel.d_tstt) < NOISE:
            st.info("Negligible (within solver noise)")
        elif sel.d_tstt < 0:
            st.info("Slight decrease, likely noise")
        if det is not None and len(det):
            mx = det.loc[det.road != road, "vc_after"].max()
            if mx > 1.5:
                st.warning(f"Detours reach v/c {mx:.1f}: treat as upper bound")
    elif sel.status == "no_flow":
        st.info("No traffic in the model: score 0"
                + (f" (CDOT AADT {sel.aadt:,.0f})" if sel.aadt > 0 else ""))
    elif sel.status in ("bridge", "disconnects"):
        if sel.lost_trips > 0:
            st.metric("If closed", f"{sel.lost_trips:,.0f} trips stranded")
            st.metric("Traffic today", f"{sel.base_flow_2way:,.0f} veh/h", f"v/c {sel.base_vc_max:.2f}",
                      delta_color="off", delta_arrow="off")
            st.error(f"Strands {sel.lost_trips:,.0f} trips: no other route in the model, so no travel-time score")
            if sel.lost_ext_share >= 0.5:
                st.info("Study-area edge: these trips enter or leave the region on this road. "
                        "Real detours run outside the modelled area.")
            else:
                st.info("Only access in the model; local streets (not modelled) may offer a detour.")
        else:
            st.info("Cuts off a part of the network with no trips: score 0")

# ---------------------------------------------------------------- tables
tab1, tab2, tab3 = st.tabs(["Detours", "Ranking", "About"])
with tab1:
    if det is None or not len(det):
        st.caption("No re-routing for this road.")
    else:
        t = det[det.road != road].merge(roads[["road", "name", "fc_name", "base_flow_2way"]], on="road")
        t = t.assign(after=t.base_flow_2way + t.delta).sort_values("delta", key=np.abs, ascending=False)
        st.caption(f"{(t.delta > 0).sum():,} roads gain, {(t.delta < 0).sum():,} lose "
                   f"(≥ {load_detours(_version("detours.npz"))[5]:.0f} veh/h)")
        show = t.head(30).rename(columns={"name": "Road", "fc_name": "Class", "base_flow_2way": "Before",
                                          "after": "After", "delta": "Change", "vc_after": "v/c after"})
        st.dataframe(show[["Road", "Class", "Before", "After", "Change", "v/c after"]], hide_index=True,
                     width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.0f") for c in ["Before", "After", "Change"]}
                     | {"v/c after": st.column_config.NumberColumn(format="%.2f")})

with tab2:
    classes = sorted(roads.fc_name.dropna().unique())
    c1, c2 = st.columns([3, 1])
    pick_cls = c1.multiselect("Classes", classes, default=classes)
    n = c2.number_input("Top", 10, n_solved, 50, step=10)
    rk = roads[(roads.status == "solved") & roads.fc_name.isin(pick_cls)].sort_values("d_tstt", ascending=False)
    out = rk[["rank", "name", "fc_name", "base_flow_2way", "d_vh", "d_tstt_pct", "road"]].rename(
        columns={"rank": "Rank", "name": "Road", "fc_name": "Class", "base_flow_2way": "Traffic (veh/h)",
                 "d_vh": "If closed (veh-h)", "d_tstt_pct": "%", "road": "Road id"})
    st.dataframe(out.head(int(n)), hide_index=True, width="stretch",
                 column_config={"Traffic (veh/h)": st.column_config.NumberColumn(format="%.0f"),
                                "If closed (veh-h)": st.column_config.NumberColumn(format="%.0f"),
                                "%": st.column_config.NumberColumn(format="%.2f")})
    st.download_button("Download CSV", out.to_csv(index=False).encode(), "denver_criticality.csv", "text/csv")

with tab3:
    st.markdown("""
- **Score:** change in total network travel time when the road (both directions) is closed and traffic re-routes.
- **Scope:** AM peak hour, fixed demand, one closure at a time.
- **Noise:** changes under ~17 veh-h are negligible.
- **No score:** 117 roads are the only route in the model for trips entering or leaving the region at the study-area edge; the app shows the trips stranded instead.
- **Upper bounds:** when detours go far over capacity, or near the study-area edge, scores are overstated; the ranking is more reliable.
""")
