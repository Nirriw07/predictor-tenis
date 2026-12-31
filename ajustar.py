"""Elige los parametros del Elo usando solo 2021-2023. No toca los partidos de prueba (2024+)."""
import itertools

from predictor import PRUEBA_DESDE, ajustar, cargar, metricas, probs, recorrer

d = cargar()
d = d[d["anio"] < PRUEBA_DESDE].reset_index(drop=True)
a, s = d["anio"].values, d["best_of"].values
tr, va = (a >= 2005) & (a < 2021), (a >= 2021) & (d["tourney_level"] != "D").values
res = []
for (k, e), (ks, es) in itertools.product([(130, .3), (170, .3), (250, .4), (180, .4), (350, .5)], repeat=2):
    _, X, _ = recorrer(d, {"k": k, "exp": e, "k_sup": ks, "exp_sup": es})
    r = metricas(probs(ajustar(X[tr], s[tr]), X[va], s[va]))
    res.append((r["logloss"], r["acierto"], k, e, ks, es))
for r in sorted(res)[:6] + sorted(res)[-1:]:
    print("logloss=%.4f acierto=%.4f k=%s exp=%s k_sup=%s exp_sup=%s" % r)
