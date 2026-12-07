# Denver road criticality app

Interactive map of how much total network travel time (AM peak hour) rises when one Denver road is fully closed,
and where the traffic re-routes. Pick a road from the list or click it on the map.

**Live app:** https://denver-road-criticality.streamlit.app

Results come from an exact static user-equilibrium re-solve for every road (6,235 closures, Frank-Wolfe, relative
gap 1e-4) on the Denver metro network: 4,563 nodes, 7,760 roads, 778 census-tract zones + 89 external stations,
384,946 AM-peak trips (LODES 2022 gravity demand calibrated to CDOT counts).

Built by Deeptarka Roy (AiRIS Lab, Colorado State University).

## Run locally

Needs Python 3.10 or newer.

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Opens at http://localhost:8501.

## Files

| File | What it is |
|---|---|
| `streamlit_app.py` | The app |
| `data/roads.parquet` | One row per road: attributes, score (`d_tstt`, veh-min), rank, status, trips stranded (`lost_trips`, `lost_ext_share`), map geometry (WGS84) |
| `data/detours.npz` | Per closure: roads whose two-way flow changes by at least 25 veh/h |
| `.streamlit/config.toml` | Dark theme |
| `requirements.txt` | Python packages |
| `Dockerfile` | Container for Docker hosts (port 8501) |
| `tests/test_app.py` | Smoke tests: `pip install pytest` then `pytest tests` |
| `scripts/build_app_data.py` | Reference only: how `data/` was built inside the research project |

## How roads are scored

Each road is closed in both directions, all trips are re-assigned, and the score is the increase in total
network travel time (veh-min in the peak hour). Roads are ranked by that increase.

| Status | Roads | Meaning |
|---|---|---|
| solved | 6,232 | Scored and ranked |
| no_flow | 1,411 | No traffic in the model, score 0 |
| bridge | 114 | Closing it cuts the network in two; the app shows the trips stranded instead of a score |
| disconnects | 3 | Closing it strands trips (one-way streets); trips stranded shown instead |

All 116 bridge / disconnect roads that strand trips are the only route in the model for trips entering or leaving
the region at the study-area edge (external stations). Real detours run outside the modelled area, so these are
boundary effects rather than proof the road is irreplaceable.

## Limits

- One full closure at a time, AM peak hour, fixed demand.
- Changes under about 1,000 veh-min (17 veh-h) are within solver noise.
- Scores are overstated when detours go far over capacity or near the study-area edge. The ranking is more
  reliable than the absolute numbers.
- Demand is synthetic (no DRCOG trip tables), so treat results as a research prototype.
