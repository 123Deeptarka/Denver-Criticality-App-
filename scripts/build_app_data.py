# Reference copy: runs inside the hetgat-ta research project (needs its network and closure results),
# not in this repo. Its outputs are the two files in data/.
"""Build the small data files the criticality app (app/criticality_app.py) reads.

Inputs:  data/denver/network.gpkg (layer links), data/denver/nri/nri_all.csv, flows_all.npz, base.npz
Outputs (app/data/):
  roads.parquet   one row per road: attributes, criticality, WGS84 path (JSON string, simplified 5 m); for roads that
                  cut the network (bridge / disconnects): lost_trips = OD trips left with no route when closed, and
                  lost_ext_share = share of those trips that start or end at an external station (boundary effect)
  detours.npz     CSR table per solved closure: roads whose two-way flow changes by >= MIN_DELTA veh/h
                  (indptr, road, delta [veh/h, two-way], vc [busier direction after closure]); closures = road ids
Usage: py scripts/build_app_data.py
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
NRI = ROOT / "data/denver/nri"
OUT = ROOT / "app/data"
MIN_DELTA = 25.0      # veh/h two-way; smaller changes are not shown on the detour map


def stranded(net, keep, n_internal):
    """(trips with no remaining route, share of them with an external-station end); zones are not pass-through."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import breadth_first_order
    nz, nn, init, term = net.n_zones, net.n_nodes, net.init, net.term
    m = keep & (init >= nz)
    M = csr_matrix((np.ones(m.sum()), (init[m], term[m])), shape=(nn, nn))
    lost = ext = 0.0
    for o in range(nz):
        dem = net.od[o]
        if dem.sum() <= 0:
            continue
        reach = np.zeros(nn, bool)
        for h in term[keep & (init == o)]:
            reach[breadth_first_order(M, h, directed=True, return_predecessors=False)] = True
        miss = (dem > 0) & ~reach[:nz]; miss[o] = False
        lost += float(dem[miss].sum())
        ext += float(dem[miss].sum()) if o >= n_internal else float(dem[miss & (np.arange(nz) >= n_internal)].sum())
    return lost, (ext / lost if lost > 0 else np.nan)


def main():
    g = gpd.read_file(ROOT / "data/denver/network.gpkg", layer="links").sort_values("link_id").reset_index(drop=True)
    assert (g.link_id.values == np.arange(len(g))).all()
    n_road_links = len(g)
    road_of = g.link_id.values // 2
    n_roads = road_of.max() + 1
    cap = g.cap_vph.values.astype(float)

    base = np.load(NRI / "base.npz")["flow"]
    n_conn = len(base) - n_road_links
    xb = base[n_conn:]

    # --- roads table with geometry
    d = pd.read_csv(NRI / "nri_all.csv")
    geo = g[g.link_id % 2 == 0][["link_id", "geometry"]].copy()
    geo["road"] = geo.link_id // 2
    geo = geo.set_geometry(geo.geometry.simplify(5)).to_crs(4326)
    geo["path"] = [json.dumps([[round(x, 5), round(y, 5)] for x, y in ls.coords]) for ls in geo.geometry]
    r = d.merge(geo[["road", "path"]], on="road", how="left", validate="one_to_one")
    assert r.path.notna().all()
    r["min_per_veh"] = np.where(r.base_flow_2way > 1, r.d_tstt / r.base_flow_2way.clip(lower=1), np.nan)
    r["name"] = r["name"].fillna("").astype(str).str.strip()
    # trips stranded by roads that cut the network (no UE score for these)
    from hetgat_ta.generate import net_dir
    from hetgat_ta.io_tntp import load
    net = load(net_dir("Denver"))
    n_internal = int((pd.read_csv(ROOT / "data/denver/zones.csv").kind != "external").sum())
    r["lost_ext_share"] = np.nan
    for i in np.flatnonzero(r.status.isin(["bridge", "disconnects"]).values):
        rd = int(r.road.iat[i])
        keep_l = np.ones(net.n_links, bool); keep_l[[n_conn + 2 * rd, n_conn + 2 * rd + 1]] = False
        r.loc[r.index[i], ["lost_trips", "lost_ext_share"]] = stranded(net, keep_l, n_internal)
    keep = ["road", "name", "fc_name", "lanes_dir", "cap_vph", "length_m", "aadt", "status", "base_flow_2way",
            "base_vc_max", "d_tstt", "d_tstt_pct", "rank", "min_per_veh", "lost_trips", "lost_ext_share", "path"]
    OUT.mkdir(parents=True, exist_ok=True)
    r[keep].to_parquet(OUT / "roads.parquet", index=False)

    # --- detours: per solved closure, two-way change per road above MIN_DELTA
    z = np.load(NRI / "flows_all.npz")
    roads_c, F = z["road"], z["flow"]
    solved = set(d.loc[d.status == "solved", "road"])
    base2 = np.bincount(road_of, weights=xb, minlength=n_roads)
    closures, indptr, idx, dl, vcs = [], [0], [], [], []
    for i, rd in enumerate(roads_c):
        if rd not in solved:
            continue
        x = F[i, n_conn:].astype(float)
        dd = np.bincount(road_of, weights=x, minlength=n_roads) - base2
        vc = np.maximum((x / cap)[0::2], (x / cap)[1::2])
        sel = np.flatnonzero(np.abs(dd) >= MIN_DELTA)
        closures.append(rd); idx.append(sel); dl.append(dd[sel]); vcs.append(vc[sel]); indptr.append(indptr[-1] + len(sel))
    np.savez_compressed(OUT / "detours.npz", closure=np.array(closures, np.int32), indptr=np.array(indptr, np.int64),
                        road=np.concatenate(idx).astype(np.int32), delta=np.concatenate(dl).astype(np.float32),
                        vc=np.concatenate(vcs).astype(np.float16), min_delta=MIN_DELTA)
    n = np.diff(indptr)
    print(f"{len(r)} roads; {len(closures)} closures; affected roads per closure median {np.median(n):.0f}, max {n.max()}")
    for f in OUT.iterdir():
        print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
