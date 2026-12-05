#!/usr/bin/env python3
# Catalogue Sway : extrait d'OpenStreetMap tout ce dont les filtres ont besoin (sauf les rues, lues sur la carte),
# rangé en petits fichiers par carré de 0,05° (~5 km), publiés sur GitHub Pages.
# Usage :  build_catalogue.py <pays> <catalogue.osm.pbf> <lignes.osm.pbf> <contour.poly> <dossier_sortie>
#          build_catalogue.py --manifest <dossier_sortie>
import sys, os, json, math, re, time, gzip
import osmium
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
N = 600                              # trame des arbres : 600 x 600 pixels par carré (~9 m x 6,5 m)
N2 = 300                             # trame verdure et eau : 300 x 300 (~18 m x 13 m), largement assez fin

CELL = 0.05
SCALE = 100000                       # positions en 1/100 000 de degré (~1 m) depuis le coin du carré
DIETS = ["halal", "vegetarian", "vegan", "gluten_free", "kosher"]
MODE = {"subway": "metro", "monorail": "metro", "tram": "tram", "train": "train", "light_rail": "train", "bus": "bus", "trolleybus": "bus"}
FOOD_A = re.compile(r"^(restaurant|cafe|fast_food|ice_cream)$"); FOOD_S = re.compile(r"^(bakery|pastry|confectionery)$")
CULT_T = re.compile(r"^(museum|gallery|attraction|artwork|viewpoint)$"); CULT_A = re.compile(r"^(theatre|arts_centre|library|place_of_worship|fountain|public_bookcase)$")
GREEN = lambda t: t.get("leisure") in ("park", "garden", "nature_reserve") or t.get("landuse") in ("forest", "recreation_ground", "cemetery", "village_green") or t.get("natural") in ("wood", "scrub")
WATER = lambda t: t.get("waterway") in ("river", "canal", "stream", "riverbank") or t.get("natural") in ("water", "coastline", "beach")

def cell_of(la, lo): return "%d_%d" % (math.floor(la / CELL), math.floor(lo / CELL))
def origin(key): i, j = map(int, key.split("_")); return i * CELL, j * CELL
def dist(a, b): return math.hypot((a[0] - b[0]) * 110540, (a[1] - b[1]) * 111320 * math.cos(a[0] * .01745))

# même règle que l'appli (poiOf)
def poi_of(t):
    a = t.get("amenity"); n = t.get("name")
    if a == "toilets": return {"c": "wc", "k": "toilets", "n": n or "Toilettes publiques"}
    if a == "drinking_water" or (a == "fountain" and t.get("drinking_water") == "yes"): return {"c": "water", "k": "drinking_water", "n": n or "Point d’eau potable"}
    if not n: return None
    if FOOD_A.match(a or "") or FOOD_S.match(t.get("shop") or ""):
        return {"c": "food", "k": a or t.get("shop"), "n": n, "cu": t.get("cuisine", ""), "d": ",".join(x for x in DIETS if t.get("diet:" + x) in ("yes", "only", "limited"))}
    if t.get("leisure") in ("park", "garden"): return {"c": "read", "k": t["leisure"], "n": n}
    if a == "public_bookcase": return {"c": "read", "k": a, "n": n}
    if (t.get("tourism") and CULT_T.match(t["tourism"])) or t.get("historic") or (a and CULT_A.match(a)):
        return {"c": "cult", "k": t.get("tourism") or a or ("h:" + t["historic"]), "n": n}
    return None

def is_stop(t): return t.get("highway") == "bus_stop" or "public_transport" in t or t.get("railway") in ("station", "halt", "tram_stop")
def stop_modes(t):
    md = set()
    if t.get("railway") == "tram_stop" or t.get("tram") == "yes": md.add("tram")
    if t.get("station") == "subway" or t.get("subway") == "yes": md.add("metro")
    if (t.get("railway") in ("station", "halt") and t.get("station") != "subway" and not t.get("subway")) or t.get("train") == "yes" or t.get("station") == "train" or t.get("light_rail") == "yes": md.add("train")
    if t.get("highway") == "bus_stop" or t.get("bus") == "yes" or t.get("trolleybus") == "yes": md.add("bus")
    return md

def simplify(pts, tol):
    # Douglas-Peucker (pts : [(la,lo)], tol en mètres)
    if len(pts) < 3: return pts
    if pts[0] == pts[-1] and len(pts) > 3:  # anneau fermé : on le coupe en deux au point le plus éloigné du départ
        m = max(range(len(pts)), key=lambda i: dist(pts[0], pts[i]))
        return simplify(pts[:m + 1], tol)[:-1] + simplify(pts[m:], tol)
    keep = [False] * len(pts); keep[0] = keep[-1] = True; st = [(0, len(pts) - 1)]
    while st:
        a, b = st.pop(); A, B = pts[a], pts[b]; bi, bd = -1, tol
        kx = math.cos(A[0] * .01745); dx, dy = (B[1] - A[1]) * kx * 111320, (B[0] - A[0]) * 110540; L = math.hypot(dx, dy) or 1
        for i in range(a + 1, b):
            px, py = (pts[i][1] - A[1]) * kx * 111320, (pts[i][0] - A[0]) * 110540
            d = abs(px * dy - py * dx) / L
            if d > bd: bi, bd = i, d
        if bi >= 0: keep[bi] = True; st += [(a, bi), (bi, b)]
    return [p for p, k in zip(pts, keep) if k]

from array import array
class Out:
    def __init__(s): s.cells = {}; s.geoms = []   # géométries (verdure, eau) partagées entre les carrés qu'elles touchent
    def c(s, key):
        if key not in s.cells: s.cells[key] = {"pois": {}, "stops": {}, "trees": array("i"), "green": [], "water": []}
        return s.cells[key]
    def tree(s, la, lo):
        k = cell_of(la, lo); o = origin(k); s.c(k)["trees"].extend((int((la - o[0]) / CELL * N), int((lo - o[1]) / CELL * N)))
    def geom(s, kind, pts):
        if len(pts) < 2: return
        gi = len(s.geoms); s.geoms.append(array("d", [v for p in pts for v in p]))
        la0, la1 = min(p[0] for p in pts), max(p[0] for p in pts); lo0, lo1 = min(p[1] for p in pts), max(p[1] for p in pts)
        m = 70 / 110540 if kind == "water" else 0
        for i in range(math.floor((la0 - m) / CELL), math.floor((la1 + m) / CELL) + 1):
            for j in range(math.floor((lo0 - m * 1.5) / CELL), math.floor((lo1 + m * 1.5) / CELL) + 1):
                s.c("%d_%d" % (i, j))[kind].append(gi)
    def raster(s, key):
        c = s.cells[key]; o = origin(key); px = lambda la, lo: ((lo - o[1]) / CELL * N2, (la - o[0]) / CELL * N2)
        out = {}
        if c["trees"] or c["green"]:
            T = Image.new("1", (N, N), 0); d = ImageDraw.Draw(T); tr = c["trees"]
            for x in range(0, len(tr), 2): r, cc = tr[x], tr[x + 1]; d.ellipse([cc - 2, r - 1, cc + 2, r + 1], fill=1)  # ~13 m autour d'un arbre
            out["rt"] = T
            G = Image.new("1", (N2, N2), 0); d = ImageDraw.Draw(G)
            for gi in c["green"]:
                g = s.geoms[gi]; d.polygon([px(g[x], g[x + 1]) for x in range(0, len(g), 2)], fill=1)
            out["rg"] = G
        if c["water"]:
            W = Image.new("L", (N2, N2), 0); d = ImageDraw.Draw(W)
            for gi in c["water"]:
                g = s.geoms[gi]; d.line([px(g[x], g[x + 1]) for x in range(0, len(g), 2)], fill=255, width=1)
            out["rw"] = W.filter(ImageFilter.MaxFilter(9)).point(lambda v: 255 if v else 0).convert("1")  # ~60 m autour de l'eau
        # trames non vides seulement (images noir et blanc : quelques centaines d'octets en PNG)
        return {k: im for k, im in out.items() if np.array(im, dtype=np.uint8).any()}

def build(country, cat_pbf, rt_pbf, poly, outdir):
    t0 = time.time(); O = Out()
    # 1) lignes de transport : nom, numéro, couleur, réseau, et leurs arrêts
    stop_lines = {}; stop_md = {}
    class R(osmium.SimpleHandler):
        def relation(self, r):
            t = r.tags; m = MODE.get(t.get("route"))
            if t.get("type") != "route" or not m: return
            lab = "|".join([m, (t.get("ref") or t.get("name") or "")[:40], t.get("colour", ""), t.get("network", ""), (t.get("name") or "")[:90]])
            for mb in r.members:
                if mb.type == "n": stop_lines.setdefault(mb.ref, set()).add(lab); stop_md.setdefault(mb.ref, set()).add(m)
    R().apply_file(rt_pbf)
    # 2) lieux, arrêts, arbres, verdure, eau
    def add_poi(kind, oid, la, lo, q):
        cell = O.c(cell_of(la, lo)); cell["pois"]["%s%d" % (kind, oid)] = [q["c"], q["k"], q["n"], round(la, 6), round(lo, 6), q.get("cu", ""), q.get("d", "")]
    class H(osmium.SimpleHandler):
        def node(self, n):
            t = dict(n.tags)
            if not n.location.valid(): return
            la, lo = n.location.lat, n.location.lon
            if not t: return
            if t.get("natural") == "tree": O.tree(la, lo); return
            q = poi_of(t)
            if q: add_poi("n", n.id, la, lo, q)
            if is_stop(t):
                md = stop_modes(t) | stop_md.get(n.id, set())
                if md: O.c(cell_of(la, lo))["stops"][n.id] = [t.get("name", ""), round(la, 6), round(lo, 6), sorted(md), sorted(stop_lines.get(n.id, ()))]
        def way(self, w):
            t = dict(w.tags)
            try: pts = [(nd.location.lat, nd.location.lon) for nd in w.nodes if nd.location.valid()]
            except osmium.InvalidLocationError: return
            if not pts: return
            q = poi_of(t)
            if q: add_poi("w", w.id, sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts), q)
            closed = len(pts) > 3 and pts[0] == pts[-1]
            if t.get("natural") == "tree_row":
                prev = None
                for p in pts:
                    if prev:
                        n_ = max(1, math.ceil(dist(prev, p) / 8))
                        for i in range(1, n_ + 1): O.tree(prev[0] + (p[0] - prev[0]) * i / n_, prev[1] + (p[1] - prev[1]) * i / n_)
                    else: O.tree(*p)
                    prev = p
                return
            if WATER(t) and not closed: O.geom("water", pts); return
        def area(self, a):
            t = dict(a.tags); g, wt = GREEN(t), WATER(t)
            if not g and not wt and not (not a.from_way() and poi_of(t)): return
            rings = []
            try:
                for outer in a.outer_rings(): rings.append([(nd.lat, nd.lon) for nd in outer])
            except Exception: return
            if not rings: return
            if not a.from_way():  # lieu dessiné comme multipolygone (grand musée, parc…)
                q = poi_of(t); allp = [p for r in rings for p in r]
                if q: add_poi("r", a.orig_id(), sum(p[0] for p in allp) / len(allp), sum(p[1] for p in allp) / len(allp), q)
            for r in rings:
                r2 = simplify(r, 3)
                if len(r2) < 4: continue
                if wt: O.geom("water", r2)
                elif g: O.geom("green", r2)
    H().apply_file(cat_pbf, locations=True, idx="flex_mem")
    # 3) écriture, fusion avec un pays voisin déjà écrit (zones frontalières)
    cdir = os.path.join(outdir, "cells"); os.makedirs(cdir, exist_ok=True); n = 0
    # format compact : lieux en .json.gz (positions en 1/100 000 de degré depuis le coin du carré), ombre et eau en PNG noir et blanc
    for k, c in O.cells.items():
        f = os.path.join(cdir, k + ".json.gz"); o = origin(k)
        old = json.load(gzip.open(f, "rt", encoding="utf-8")) if os.path.exists(f) else None
        lines = []; li = {}
        def L(lab):
            if lab not in li: li[lab] = len(lines); lines.append(lab.split("|"))
            return li[lab]
        pois = dict(c["pois"]); stops = {str(i): s for i, s in c["stops"].items()}
        rast = O.raster(k)
        if old:
            for p in old["p"]: pois.setdefault(p[0], [p[1], p[2], p[3], o[0] + p[4] / SCALE, o[1] + p[5] / SCALE, p[6], p[7]])
            for s in old["s"]: stops.setdefault(s[0], [s[1], o[0] + s[2] / SCALE, o[1] + s[3] / SCALE, s[4], ["|".join(old["l"][x]) for x in s[5]]])
        for key, im in list(rast.items()):   # carré frontalier vu par deux pays : on superpose les deux trames
            pf = os.path.join(cdir, "%s-%s.png" % (k, key[1]))
            if os.path.exists(pf): rast[key] = Image.fromarray(np.array(Image.open(pf).convert("1")) | np.array(im)).convert("1")
        for key in ("rt", "rg", "rw"):
            pf = os.path.join(cdir, "%s-%s.png" % (k, key[1]))
            if key not in rast and os.path.exists(pf): rast[key] = Image.open(pf).convert("1")
        rel = lambda la, lo: [round((la - o[0]) * SCALE), round((lo - o[1]) * SCALE)]
        out = {"v": 3, "n": N, "n2": N2, "r": "".join(x[1] for x in ("rt", "rg", "rw") if x in rast),
               "p": [[i, v[0], v[1], v[2]] + rel(v[3], v[4]) + [v[5], v[6]] for i, v in pois.items()],
               "s": [[i, s_[0]] + rel(s_[1], s_[2]) + [s_[3], [L(x) for x in s_[4]]] for i, s_ in stops.items()], "l": lines}
        with gzip.open(f, "wt", encoding="utf-8", compresslevel=9) as fh: json.dump(out, fh, separators=(",", ":"), ensure_ascii=False)
        for key, im in rast.items(): im.save(os.path.join(cdir, "%s-%s.png" % (k, key[1])), optimize=True)
        n += 1
    # 4) carrés couverts par ce pays (d'après son contour officiel Geofabrik)
    polys = []; cur = None; sect = False; lines_ = [l.strip() for l in open(poly) if l.strip()]
    for s_ in lines_[1:]:
        if s_ == "END":
            if sect and cur is not None: polys.append(cur)
            sect = False; cur = None; continue
        if not sect:  # en-tête d'une section : « 1 » = contour, « !2 » = trou (ignoré)
            sect = True; cur = None if s_.startswith("!") else []; continue
        if cur is not None:
            p = s_.split()
            if len(p) == 2: cur.append((float(p[1]), float(p[0])))
    def inside(la, lo):
        r = False
        for P in polys:
            c = False
            for i in range(len(P)):
                a, b = P[i], P[i - 1]
                if (a[0] > la) != (b[0] > la) and lo < (b[1] - a[1]) * (la - a[0]) / (b[0] - a[0]) + a[1]: c = not c
            r = r or c
        return r
    allp = [p for P in polys for p in P]
    la0, la1 = min(p[0] for p in allp), max(p[0] for p in allp); lo0, lo1 = min(p[1] for p in allp), max(p[1] for p in allp)
    cov = []
    for i in range(math.floor(la0 / CELL), math.floor(la1 / CELL) + 1):
        for j in range(math.floor(lo0 / CELL), math.floor(lo1 / CELL) + 1):
            # carré couvert si son centre et ses quatre coins sont dans le pays (les bords restent sur les serveurs, plus sûrs)
            pts = [((i + .5) * CELL, (j + .5) * CELL), (i * CELL, j * CELL), ((i + 1) * CELL, j * CELL), (i * CELL, (j + 1) * CELL), ((i + 1) * CELL, (j + 1) * CELL)]
            if all(inside(*p) for p in pts): cov.append("%d_%d" % (i, j))
    json.dump({"country": country, "cells": cov}, open(os.path.join(outdir, "cov-%s.json" % country), "w"))
    print("%s : %d carrés écrits, %d carrés couverts, %.0f s" % (country, n, len(cov), time.time() - t0))

def manifest(outdir):
    cov = []; countries = []
    for f in sorted(os.listdir(outdir)):
        if f.startswith("cov-"):
            d = json.load(open(os.path.join(outdir, f))); cov += d["cells"]; countries.append(d["country"]); os.remove(os.path.join(outdir, f))
    # lignes compactes : pour chaque rangée de latitude, des intervalles de longitude
    rows = {}
    for k in sorted(set(cov), key=lambda k: tuple(map(int, k.split("_")))):
        i, j = map(int, k.split("_")); r = rows.setdefault(str(i), [])
        if r and r[-1][1] == j - 1: r[-1][1] = j
        else: r.append([j, j])
    size = sum(os.path.getsize(os.path.join(outdir, "cells", f)) for f in os.listdir(os.path.join(outdir, "cells")))
    json.dump({"v": 3, "date": time.strftime("%Y-%m-%d"), "cell": CELL, "scale": SCALE, "countries": countries, "rows": rows, "bytes": size},
              open(os.path.join(outdir, "manifest.json"), "w"), separators=(",", ":"))
    print("manifeste : pays %s, %d carrés couverts, %.1f Mo de données" % (countries, len(set(cov)), size / 1e6))

if __name__ == "__main__":
    if sys.argv[1] == "--manifest": manifest(sys.argv[2])
    else: build(*sys.argv[1:6])
