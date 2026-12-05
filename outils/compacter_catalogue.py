#!/usr/bin/env python3
# Convertit le catalogue déjà construit (format texte, v2) au format compact (v3 : .json.gz + images PNG),
# sans retélécharger les données OpenStreetMap. Quelques minutes au lieu de deux heures.
# Usage : compacter_catalogue.py <dossier_du_catalogue>
import sys, os, json, gzip
import numpy as np
from PIL import Image

d = sys.argv[1]; cdir = os.path.join(d, "cells")
man = json.load(open(os.path.join(d, "manifest.json")))
C = man.get("cell", .05); S = man.get("scale", 100000)
def img(R, N):
    a = np.zeros((N, N), dtype=np.uint8)
    for r, L in R.items():
        for x in range(0, len(L), 2): a[int(r), L[x]:L[x] + L[x + 1]] = 255
    return Image.fromarray(a).convert("1")
n = 0
for f in sorted(os.listdir(cdir)):
    if not f.endswith(".json"): continue
    k = f[:-5]; i, j = map(int, k.split("_")); o = (i * C, j * C)
    src = os.path.join(cdir, f); c = json.load(open(src, encoding="utf-8"))
    rel = lambda la, lo: [round((la - o[0]) * S), round((lo - o[1]) * S)]
    N, N2 = c.get("n", 600), c.get("n2", c.get("n", 600)); r = ""
    for key, size in (("rt", N), ("rg", N2), ("rw", N2)):
        if c.get(key): img(c[key], size).save(os.path.join(cdir, "%s-%s.png" % (k, key[1])), optimize=True); r += key[1]
    out = {"v": 3, "n": N, "n2": N2, "r": r,
           "p": [[p[0], p[1], p[2], p[3]] + rel(p[4], p[5]) + [p[6], p[7]] for p in c["p"]],
           "s": [[s[0], s[1]] + rel(s[2], s[3]) + [s[4], s[5]] for s in c["s"]], "l": c["l"]}
    with gzip.open(os.path.join(cdir, k + ".json.gz"), "wt", encoding="utf-8", compresslevel=9) as fh:
        json.dump(out, fh, separators=(",", ":"), ensure_ascii=False)
    os.remove(src); n += 1
    if n % 2000 == 0: print(n, "carrés convertis", flush=True)
size = sum(os.path.getsize(os.path.join(cdir, f)) for f in os.listdir(cdir))
man.update({"v": 3, "bytes": size}); json.dump(man, open(os.path.join(d, "manifest.json"), "w"), separators=(",", ":"))
print("%d carrés convertis, %.1f Mo au total" % (n, size / 1e6))
