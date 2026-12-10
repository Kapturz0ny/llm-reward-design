# Pilotaż LunarLander-v3 z wiatrem

Pierwszy etap [planu eksperymentów](dokumentacja_wstepna.pdf) sprawdza, czy agent uczony na eksperckiej nagrodzie Gymnasium ląduje na platformie częściej niż agent losowy. Porównujemy dwie wartości `wind_power` przy tej samej turbulencji (`turbulence_power = 1.5`).

## Wyniki

Przy dłuższym treningu i sile wiatru 15 PPO bezpiecznie wylądował na platformie w **10 z 20 epizodów**. Przy wietrze 5 udało się to w **5 z 20**. Agent losowy rozbił się lub wyleciał poza ekran we wszystkich 20 epizodach dla każdej siły wiatru.

| Siła wiatru | Polityka | Kroki treningu | Sukcesy / 20 | Zwrot ekspercki (średnia ± SD) | Lądowania poza platformą | Rozbicia lub wyloty | Limity czasu | Śr. odległość końcowa |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 5 | Losowa | 0 | 0 | −287,3 ± 146,1 | 0 | 20 | 0 | 0,66 |
| 5 | PPO | 262 144 | 2 | 24,8 ± 96,0 | 2 | 4 | 12 | 0,17 |
| 5 | PPO | 602 112 | 5 | 98,5 ± 114,8 | 7 | 6 | 2 | 0,43 |
| 15 | Losowa | 0 | 0 | −313,9 ± 126,6 | 0 | 20 | 0 | 0,71 |
| 15 | PPO | 262 144 | 3 | 88,9 ± 140,1 | 1 | 11 | 2 | 0,30 |
| 15 | PPO | 602 112 | 10 | 114,4 ± 117,1 | 3 | 6 | 1 | 0,22 |

Przy wietrze 15 i krótszym treningu pozostałe trzy epizody zakończyły się zatrzymaniem między flagami bez jednoczesnego kontaktu obu nóg. Odległość mierzymy od środka platformy we współrzędnych obserwacji. SD opisuje rozrzut zwrotu między 20 epizodami jednej polityki.

Do porównania wariantów nagrody w LunarLanderze przyjmujemy roboczo wiatr 15, turbulencję 1,5 i budżet 600 000 żądanych kroków przy czterech środowiskach. Przy tych ustawieniach ekspert osiąga cel, a połowa epizodów nadal kończy się niepowodzeniem. Porównanie różnych nagród wymaga ponownego treningu na wspólnych ziarnach. Ten pilotaż obejmuje jedno ziarno treningowe.

Krótsze treningi trwały odpowiednio 57 i 53 s, a dłuższe 134 i 120 s dla siły wiatru 5 i 15. Czas obejmuje okresowe oceny podczas uczenia i zapis modelu. Pełne wyniki z podziałem na ziarna są dostępne dla [262 144 kroków](pilot_lunar_lander/262144.json) i [602 112 kroków](pilot_lunar_lander/602112.json).

## Protokół

Dla każdej siły wiatru PPO zaczyna trening od zera z ziarnem 42. Pierwszy budżet wynosi 262 144 kroki. Przy 2 i 3 udanych lądowaniach w 20 próbach powtórzyliśmy oba treningi z budżetem 600 000 kroków przyjętym w głównej konfiguracji projektu. PPO zbiera po 4096 kroków z czterech równoległych środowisk, po czym wykonuje cztery epoki optymalizacji. W dłuższym treningu daje to 602 112 faktycznych kroków. Agent ma dyskretne akcje i dostaje znormalizowane obserwacje. Podczas oceny używamy końcowej polityki deterministycznej i zamrożonych statystyk normalizacji.

Obie polityki mają te same 20 ziaren pilotażowych (30000–30019) w każdym wariancie wiatru. Ziarno epizodu ustala teren, stan początkowy i fazę wiatru, a u agenta losowego również ciąg akcji. Sukces wymaga bezpiecznego zatrzymania ze środkiem kadłuba między flagami i obiema nogami na podłożu. Zwrot jest sumą oryginalnych nagród Gymnasium za epizod.

Treningi wykonaliśmy na CPU AMD Ryzen 7 260. Użyliśmy Pythona 3.11.14, Gymnasium 1.4.0, Box2D 2.3.10, Stable-Baselines3 2.9.2 i PyTorch 2.15.0. Limit wątków OpenMP i MKL wynosił 1.

## Odtworzenie

Parametry krótszego treningu zawiera [konfiguracja pilotażu](../configs/lunar_pilot.yaml), a polecenie uruchomienia znajduje się w [README](../README.md#lunarlander-wind-pilot). Aby odtworzyć dłuższy trening, w kopii konfiguracji ustaw `total_timesteps: 600000` i `experiment_name: lunar_wind_pilot_600k_v1`, a jej ścieżkę podaj jako `--config`. Każdy przebieg tworzy `results/<experiment_name>/pilot.json` z wersjami bibliotek, pulami ziaren, ścieżkami do modeli i wynikami poszczególnych epizodów.
