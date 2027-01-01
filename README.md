# Predictor de tenis ATP

<!--panel-->
**Datos hasta el 01/01/2027.** El favorito del modelo ganó 1 de 2 partidos (50,0%). En promedio, el modelo esperaba acertar el 63,1%.
<!--/panel-->

Cada mañana (5:17 a. m. en Lima) baja los resultados, recalcula las puntuaciones y actualiza
`docs/index.html` e `historial.csv`. Si algo falla, la ejecución queda en rojo en la pestaña Actions.

    pip install -r requirements.txt
    python actualizar.py
    python actualizar.py --recalibrar     # vuelve a ajustar los coeficientes con todos los datos
    python predictor.py evaluar
    python predictor.py predecir "Sinner" "Alcaraz" --superficie Clay --sets 5

El ranking semanal sale de [Wikipedia](https://en.wikipedia.org/wiki/Module:ATP_rankings/data/singles.json)
(CC BY-SA 4.0; hasta 15 jugadores por país) y se guarda en `ranking_semanal.csv`.
`ranking.csv` permite corregir a mano el puesto de un jugador; vale hasta su siguiente partido.

Prueba con 8094 partidos de 2024 a 2026 no usados para ajustar: acierto 65,2 %; Grand Slam 72,2 %;
elegir siempre el mejor ranking, 64,0 %. No conoce lesiones ni noticias y no se comparó con cuotas.

Datos: [TennisMyLife](https://stats.tennismylife.org/tennis-match-database), uso personal, educativo y
no comercial. Los CSV originales no se guardan en este repositorio.
