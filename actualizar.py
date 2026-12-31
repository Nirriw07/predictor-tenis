"""Tarea diaria: baja resultados, puntua los pronosticos nuevos y regenera docs/index.html y README.md.

historial.csv solo crece: cada partido se pronostica con lo que se sabia antes de jugarse y con los
coeficientes fijos de modelo.json. Una fila ya escrita no se vuelve a tocar.
"""
import csv
import json
import re
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np

from predictor import (ENTRENA_DESDE, ajustar, aplicar_rankings, cargar, descargar, descargar_ranking,
                       probs, recorrer)

AQUI = Path(__file__).resolve().parent
HIST, MODELO = AQUI / "historial.csv", AQUI / "modelo.json"
INICIO = 20270101
SUP = ["Hard", "Clay", "Grass"]
CAMPOS = ["id", "fecha", "torneo", "superficie", "favorito", "rival", "prob_favorito", "gano_favorito"]


def fecha(n):
    return datetime.strptime(str(int(n)), "%Y%m%d").date()


def coeficientes(d, X):
    if not MODELO.exists() or "--recalibrar" in sys.argv:
        f = d["anio"].values >= ENTRENA_DESDE
        m = ajustar(X[f], d["best_of"].values[f])
        MODELO.write_text(json.dumps({str(k): [round(float(v), 4) for v in c] for k, c in m.items()}, indent=1))
    return {int(k): np.array(v) for k, v in json.loads(MODELO.read_text()).items()}


def historial(d, X, m):
    filas = list(csv.DictReader(HIST.open(encoding="utf-8"))) if HIST.exists() else []
    vistos = {f["id"] for f in filas}
    p = probs(m, X, d["best_of"].values)
    for i in np.flatnonzero((d["tourney_date"] >= INICIO) & (d["tourney_level"] != "D")):
        f = d.iloc[i]
        ident = f"{f.tourney_id}|{f['round']}|{'-'.join(sorted([f.g, f.p]))}"
        if ident in vistos:
            continue
        ok = bool(p[i] >= .5)
        g, q = f.winner_name, f.loser_name
        filas.append(dict(zip(CAMPOS, [ident, f.tourney_date, f.tourney_name, f.surface, g if ok else q,
                                       q if ok else g, round(float(max(p[i], 1 - p[i])), 4), int(ok)])))
    with HIST.open("w", newline="", encoding="utf-8") as s:
        w = csv.DictWriter(s, CAMPOS)
        w.writeheader()
        w.writerows(filas)
    return filas


def resumen(filas):
    if not filas:
        return "Aún no hay partidos de 2027 en la fuente. Aquí aparecerá el acierto real, partido a partido."
    ok = np.array([int(f["gano_favorito"]) for f in filas])
    pf = np.array([float(f["prob_favorito"]) for f in filas])
    n = lambda v: f"{v:.1%}".replace(".", ",")
    return (f"El favorito del modelo ganó {ok.sum()} de {len(ok)} partidos ({n(ok.mean())}). "
            f"En promedio, el modelo esperaba acertar el {n(pf.mean())}.")


def pagina(d, st, m, vivo, hasta):
    corte = d.tourney_date.max() - 10000
    js = sorted((j for j in st.nombre if st.ultimo[j] >= corte and st.n[j] >= 20), key=lambda j: st.nombre[j])
    if st.rank_f:
        nuevo = max(st.rank_f.values())
        viejos = [st.nombre[j] for j in js if st.rank_f.get(j, 0) < nuevo]
        print(f"Ranking al {nuevo}: {len(js) - len(viejos)} de {len(js)} jugadores. Sin dato nuevo:", ", ".join(viejos))
    J = [[st.nombre[j], round(st.elo[j]), *[round(st.sup[j, s]) for s in SUP], round(st.jue[j]),
          int(st.rank.get(j, 0)), st.n[j], *[st.n_sup[j, s] for s in SUP], int(st.ultimo[j]), int(st.rank_f.get(j, 0))] for j in js]
    seguro = lambda o: json.dumps(o, ensure_ascii=False).replace("<", "\\u003c")
    h = (AQUI / "plantilla.html").read_text(encoding="utf-8")
    for a, b in {"__J__": seguro(J).replace("], [", "],\n["), "__HASTA__": hasta, "__VIVO__": vivo,
                 "__M__": seguro({str(k): v.tolist() for k, v in m.items()})}.items():
        h = h.replace(a, b)
    (AQUI / "docs").mkdir(exist_ok=True)
    (AQUI / "docs/index.html").write_text(h, encoding="utf-8")


def main():
    if "--sin-descarga" not in sys.argv:
        descargar()
        descargar_ranking()
    d = cargar()
    st, X, _ = recorrer(d)
    aplicar_rankings(st)
    m = coeficientes(d, X)
    vivo = resumen(historial(d, X, m))
    ultimo = fecha(d.tourney_date.max())
    hasta = ultimo.strftime("%d/%m/%Y")
    pagina(d, st, m, vivo, hasta)
    r = AQUI / "README.md"
    r.write_text(re.sub(r"(<!--panel-->).*?(<!--/panel-->)",
                        lambda x: f"{x[1]}\n**Datos hasta el {hasta}.** {vivo}\n{x[2]}",
                        r.read_text(encoding="utf-8"), flags=re.S), encoding="utf-8")
    print(hasta, "|", vivo)
    if (date.today() - ultimo).days > 21 and 1 < date.today().month < 12:
        sys.exit("La fuente lleva mas de 21 dias sin partidos nuevos: revisala.")


if __name__ == "__main__":
    main()
