"""Predictor de partidos de tenis ATP (Elo general + Elo por superficie + ranking).

Uso:
  python predictor.py descargar
  python predictor.py evaluar
  python predictor.py predecir "Jugador A" "Jugador B" --superficie Hard --sets 3

Superficies: Hard (dura), Clay (arcilla), Grass (cesped).
Datos: TennisMyLife (TML-Database) y Jeff Sackmann (CC BY-NC-SA 4.0). Uso no comercial.
"""
import argparse
import json
import math
import os
import re
import sys
import unicodedata
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

DATOS = Path(__file__).resolve().parent / "datos"
TML = "https://raw.githubusercontent.com/Tennismylife/TML-Database/master/{}.csv"
WEB = os.environ.get("TML_WEB", "https://stats.tennismylife.org/data")
WIKI = os.environ.get("WIKI_RANKING", "https://en.wikipedia.org/w/index.php"
                      "?title=Module:ATP_rankings/data/singles.json&action=raw")
PRIMER_ANIO = 2000
ENTRENA_DESDE = 2005   # antes de esto el Elo todavia se esta calentando
PRUEBA_DESDE = 2024    # partidos reservados: nunca se usan para ajustar

RONDAS = {"RR": 0, "R128": 1, "R64": 2, "R32": 3, "R16": 4, "QF": 5, "SF": 6,
          "BR": 7, "3rd/4th": 7, "F": 8}
# Parametros elegidos solo con partidos de 2021-2023 (ver ajustar.py)
PARAMS = {"k": 170.0, "exp": 0.3, "k_sup": 130.0, "exp_sup": 0.3}
VARIABLES = ["elo", "elo_sup", "elo_juegos", "ranking"]
ALIAS = {"aleksandr shevchenko": "alexander shevchenko", "soon woo kwon": "soonwoo kwon", "murkel alejandro dellien velasco": "murkel dellien",
         "joao lucas reis da silva": "joao reis da silva"}


def clave(nombre):
    """Misma clave para 'Alex de Minaur' / 'Alex De Minaur', 'Bu Yunchaokete' / 'Yunchaokete Bu'."""
    t = unicodedata.normalize("NFKD", str(nombre)).encode("ascii", "ignore").decode().lower()
    t = re.sub(r"['.`]", "", t)
    t = " ".join(re.sub(r"[^a-z]+", " ", t).split())
    return " ".join(sorted(ALIAS.get(t, t).split()))


def bajar(url, destino):
    """Devuelve True si bajo un CSV valido; False si el archivo aun no existe (404)."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "predictor-tenis"}),
                                    timeout=60) as r:
            b = r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise
    if not b.lstrip(b"\xef\xbb\xbf").startswith(b"tourney_id"):
        sys.exit(f"{url} no devolvio un CSV de partidos (cambio el formato o bloquean la descarga).")
    destino.write_bytes(b)
    return True


def descargar():
    """Historial fijo (2000-2025) una sola vez; temporadas desde 2026 y torneos en curso, siempre."""
    DATOS.mkdir(exist_ok=True)
    for a in range(PRIMER_ANIO, 2026):
        if not (DATOS / f"{a}.csv").exists() and not bajar(TML.format(a), DATOS / f"{a}.csv"):
            sys.exit(f"Falta el historial de {a}")
    actual = date.today().year
    for a in range(2026, actual + 1):
        if not bajar(f"{WEB}/{a}.csv", DATOS / f"{a}.csv"):
            if a < actual or date.today().month > 1:
                sys.exit(f"No existe {a}.csv en la fuente.")
            print(f"Aviso: {a}.csv aun no esta publicado; sigo con lo anterior.")
    if not bajar(f"{WEB}/ongoing_tourneys.csv", DATOS / "en_curso.csv"):
        (DATOS / "en_curso.csv").unlink(missing_ok=True)
        print("Aviso: no hay archivo de torneos en curso.")


def importar(archivo):
    """Guarda en datos/ una temporada de TennisMyLife (.csv o .xlsx) despues de revisarla."""
    d = pd.read_excel(archivo) if str(archivo).endswith("xlsx") else pd.read_csv(archivo, low_memory=False)
    faltan = {"tourney_date", "surface", "winner_name", "loser_name", "score", "best_of", "round"} - set(d.columns)
    if faltan:
        sys.exit(f"Al archivo le faltan columnas: {sorted(faltan)}")
    malos = ~d["score"].astype(str).str.match(r"^(\d+-\d+(?!-)|W/O|DEF|RET|\[)")
    if malos.any():
        print(f"Aviso: {malos.sum()} marcadores raros:", d.loc[malos, "score"].astype(str).unique()[:8])
    anio = int(d["tourney_date"].mode()[0]) // 10000
    DATOS.mkdir(exist_ok=True)
    d.to_csv(DATOS / f"{anio}.csv", index=False)
    print(f"{len(d)} partidos de {anio}, hasta {d['tourney_date'].max()}")


def cuota_juegos(marcador):
    """Proporcion de juegos ganados por el ganador del partido (sin contar super tie-breaks)."""
    pares = re.findall(r"(?<![\[\d])(\d+)-(\d+)", str(marcador))
    g = sum(int(a) for a, _ in pares)
    p = sum(int(b) for _, b in pares)
    return g / (g + p) if g + p >= 6 else None


def cargar():
    marcos = [pd.read_csv(f, low_memory=False) for f in sorted(DATOS.glob("[12]*.csv"))]
    if (DATOS / "en_curso.csv").exists():
        marcos.append(pd.read_csv(DATOS / "en_curso.csv", low_memory=False))
    if not marcos:
        sys.exit("No hay datos. Ejecuta primero: python predictor.py descargar")
    d = pd.concat(marcos, ignore_index=True)
    marcadas = d["winner_name"].notna() & d["loser_name"].notna() & d["score"].notna()
    d = d[marcadas]
    d = d[~d["score"].astype(str).str.contains("W/O|DEF|nan", case=False)]
    d = d[d["surface"].notna()].copy()
    d["surface"] = d["surface"].replace({"Carpet": "Hard"})
    d["tourney_level"] = d["tourney_level"].astype(str)
    d.loc[d["tourney_name"].astype(str).str.contains("next ?gen", case=False), "best_of"] = 3  # sets cortos
    d["orden"] = d["round"].map(RONDAS).fillna(0)
    d["anio"] = d["tourney_date"] // 10000
    d["g"] = d["winner_name"].map(clave)
    d["p"] = d["loser_name"].map(clave)
    d = d.drop_duplicates(["tourney_id", "g", "p", "round"])  # un torneo puede venir en dos archivos
    return d.sort_values(["tourney_date", "tourney_id", "orden", "match_num"],
                         kind="stable").reset_index(drop=True)


class Estado:
    """Puntuaciones de todos los jugadores hasta un momento dado."""

    def __init__(self, params=None):
        self.p = {**PARAMS, **(params or {})}
        self.elo = defaultdict(lambda: 1500.0)
        self.sup = defaultdict(lambda: 1500.0)
        self.jue = defaultdict(lambda: 1500.0)
        self.n = defaultdict(int)
        self.n_sup = defaultdict(int)
        self.rank, self.nombre, self.ultimo, self.rank_f = {}, {}, {}, {}

    def x(self, a, b, s, ra=None, rb=None):
        lr = lambda r: math.log(min(r, 1500)) if r and r == r else math.log(500)
        return [(self.elo[a] - self.elo[b]) / 400, (self.sup[a, s] - self.sup[b, s]) / 400,
                (self.jue[a] - self.jue[b]) / 400, lr(rb) - lr(ra)]

    def actualizar(self, g, p, s, marcador):
        k = lambda n, base, e: base / (n + 5) ** e
        esp = lambda d: 1 / (1 + 10 ** (-d / 400))
        P = self.p
        e = 1 - esp(self.elo[g] - self.elo[p])
        kg, kp = k(self.n[g], P["k"], P["exp"]), k(self.n[p], P["k"], P["exp"])
        self.elo[g] += kg * e
        self.elo[p] -= kp * e
        es = 1 - esp(self.sup[g, s] - self.sup[p, s])
        self.sup[g, s] += k(self.n_sup[g, s], P["k_sup"], P["exp_sup"]) * es
        self.sup[p, s] -= k(self.n_sup[p, s], P["k_sup"], P["exp_sup"]) * es
        q = cuota_juegos(marcador)
        if q is not None:  # dominio en el marcador, no solo quien gano
            r = 1 / (1 + math.exp(-10 * (q - 0.5)))
            ej = r - esp(self.jue[g] - self.jue[p])
            self.jue[g] += 1.5 * kg * ej
            self.jue[p] -= 1.5 * kp * ej
        for j in (g, p):
            self.n[j] += 1
            self.n_sup[j, s] += 1


def recorrer(d, params=None):
    """Pasa por los partidos en orden; cada fila usa solo informacion anterior al partido."""
    st, X, ex = Estado(params), [], []
    for f in d.itertuples(index=False):
        X.append(st.x(f.g, f.p, f.surface, f.winner_rank, f.loser_rank))
        ex.append(min(st.n[f.g], st.n[f.p]))
        st.actualizar(f.g, f.p, f.surface, f.score)
        for j, nom, r in ((f.g, f.winner_name, f.winner_rank), (f.p, f.loser_name, f.loser_rank)):
            st.nombre[j], st.ultimo[j] = " ".join(nom.split()), f.tourney_date
            if r == r:
                st.rank[j], st.rank_f[j] = r, f.tourney_date
    return st, np.array(X), np.array(ex)


def ajustar(X, sets):
    """Regresion logistica simetrica (sin intercepto), una para 3 sets y otra para 5."""
    modelos = {}
    for n in (3, 5):
        Z = X[sets == n]
        modelos[n] = LogisticRegression(C=10, fit_intercept=False, max_iter=500).fit(
            np.vstack([Z, -Z]), np.r_[np.ones(len(Z)), np.zeros(len(Z))]).coef_[0]
    return modelos


def probs(modelos, X, sets):
    z = np.where(sets == 5, X @ modelos[5], X @ modelos[3])
    return 1 / (1 + np.exp(-z))


def metricas(p):
    """p = probabilidad que el modelo daba al que termino ganando."""
    return {"n": len(p), "acierto": ((p > .5) + .5 * (p == .5)).mean(),
            "logloss": -np.log(p).mean(), "brier": ((1 - p) ** 2).mean()}


def evaluar():
    d = cargar()
    _, X, _ = recorrer(d)
    a, s = d["anio"].values, d["best_of"].values
    m = ajustar(X[(a >= ENTRENA_DESDE) & (a < PRUEBA_DESDE)], s[(a >= ENTRENA_DESDE) & (a < PRUEBA_DESDE)])
    t = (a >= PRUEBA_DESDE) & (d["tourney_level"] != "D").values
    p, dt, Xt = probs(m, X[t], s[t]), d[t], X[t]
    ver = lambda n, q: print(f"{n:26s} n={q['n']:5d} acierto={q['acierto']:.1%} "
                             f"logloss={q['logloss']:.4f} brier={q['brier']:.4f}")
    print(f"Prueba: {dt.tourney_date.min()} a {dt.tourney_date.max()} (sin Copa Davis)")
    ver("MODELO", metricas(p))
    ver("Solo Elo", metricas(1 / (1 + 10 ** -Xt[:, 0])))
    r = Xt[:, 3]
    print(f"{'Solo mejor ranking':26s} acierto={((r > 0) + .5 * (r == 0)).mean():.1%}")
    for n, f in {"Grand Slam": dt.tourney_level == "G", "Masters 1000": dt.tourney_level == "M",
                 "ATP 500": dt.tourney_level == "500", "ATP 250": dt.tourney_level == "250",
                 "Dura": dt.surface == "Hard", "Arcilla": dt.surface == "Clay", "Cesped": dt.surface == "Grass",
                 "2024": dt.anio == 2024, "2025": dt.anio == 2025, "2026": dt.anio == 2026,
                 "Desde junio 2026": dt.tourney_date >= 20260608}.items():
        if f.sum():
            ver("  " + n, metricas(p[f.values]))
    print("Calibracion (favorito del modelo):")
    fav, gano = np.maximum(p, 1 - p), p > .5
    for lo in np.arange(.5, 1, .1):
        c = (fav >= lo) & (fav < lo + .1)
        print(f"  dice {lo:.0%}-{lo + .1:.0%}: media {fav[c].mean():.1%}, gano {gano[c].mean():.1%} (n={c.sum()})")
    return m


def descargar_ranking():
    """Ranking ATP semanal desde Wikipedia (hasta 15 jugadores por pais) a ranking_semanal.csv.

    Si falla, se conserva la copia anterior: el ranking solo ajusta el pronostico.
    """
    try:
        pedido = urllib.request.Request(WIKI, headers={
            "User-Agent": "predictor-tenis/1.0 (https://github.com/Nirriw07/predictor-tenis)"})
        with urllib.request.urlopen(pedido, timeout=60) as r:
            actual = json.load(r)["current"]
        fecha = datetime.strptime(actual["as-of"], "%b %d, %Y").strftime("%Y%m%d")
        filas = sorted((int(j["rank"]), " ".join(reversed(j["name"].split(", ", 1))))
                       for pais in actual["per-country"].values() for j in pais)
        if len(filas) < 300 or filas[0][0] != 1:
            raise ValueError(f"tabla incompleta ({len(filas)} jugadores)")
        pd.DataFrame([(fecha, n, p) for p, n in filas], columns=["fecha", "jugador", "puesto"]).to_csv(
            Path(__file__).resolve().parent / "ranking_semanal.csv", index=False)
        print(f"Ranking ATP del {fecha}: {len(filas)} jugadores")
    except Exception as e:
        print(f"::warning::No se pudo actualizar el ranking semanal; sigo con el anterior ({e})")


def aplicar_rankings(st):
    """Para cada jugador gana el puesto mas reciente: ultimo partido, ranking semanal o ranking.csv (a mano)."""
    for nombre in ("ranking_semanal.csv", "ranking.csv"):
        f = Path(__file__).resolve().parent / nombre
        if not f.exists():
            continue
        for r in pd.read_csv(f).itertuples(index=False):
            j = clave(r.jugador)
            if j not in st.nombre:
                if nombre == "ranking.csv":
                    print(f"Aviso: ranking.csv tiene un jugador desconocido: {r.jugador}")
            elif r.fecha >= st.rank_f.get(j, 0):
                st.rank[j], st.rank_f[j] = int(r.puesto), int(r.fecha)


def buscar(st, texto):
    k = clave(texto)
    if k in st.nombre:
        return k
    palabras = set(k.split())
    c = [j for j in st.nombre if palabras <= set(j.split())]
    if not c:
        sys.exit(f"No encuentro a '{texto}'.")
    recientes = [j for j in c if st.ultimo[j] >= max(st.ultimo.values()) - 10000]
    if len(recientes or c) > 1:
        sys.exit(f"'{texto}' es ambiguo: " + ", ".join(st.nombre[j] for j in (recientes or c)[:10]))
    return (recientes or c)[0]


def entrenar_todo():
    d = cargar()
    st, X, _ = recorrer(d)
    aplicar_rankings(st)
    f = d["anio"].values >= ENTRENA_DESDE
    return d, st, ajustar(X[f], d["best_of"].values[f])


def predecir(a, b, superficie, sets):
    d, st, m = entrenar_todo()
    a, b = buscar(st, a), buscar(st, b)
    if a == b:
        sys.exit("Son el mismo jugador.")
    x = np.array([st.x(a, b, superficie, st.rank.get(a), st.rank.get(b))])
    p = probs(m, x, np.array([sets]))[0]
    print(f"{st.nombre[a]} {p:.1%}  |  {st.nombre[b]} {1 - p:.1%}   ({superficie}, a {sets} sets)")
    print(f"Datos hasta torneos iniciados el {d.tourney_date.max()}")
    for j in (a, b):
        if st.n_sup[j, superficie] < 20:
            print(f"Aviso: {st.nombre[j]} tiene solo {st.n_sup[j, superficie]} partidos en esta superficie.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Predictor de tenis ATP")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("descargar")
    sub.add_parser("importar").add_argument("archivo")
    sub.add_parser("evaluar")
    q = sub.add_parser("predecir")
    q.add_argument("a")
    q.add_argument("b")
    q.add_argument("--superficie", choices=["Hard", "Clay", "Grass"], default="Hard")
    q.add_argument("--sets", type=int, choices=[3, 5], default=3)
    o = ap.parse_args()
    if o.cmd == "predecir":
        predecir(o.a, o.b, o.superficie, o.sets)
    elif o.cmd == "importar":
        importar(o.archivo)
    else:
        {"descargar": descargar, "evaluar": evaluar}[o.cmd]()
