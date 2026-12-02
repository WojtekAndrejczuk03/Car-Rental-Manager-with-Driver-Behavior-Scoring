# Car Rental Manager with Driver Behavior Scoring

System dla wypożyczalni samochodów, który na podstawie danych z wynajmów przewiduje
ryzyko uszkodzenia auta, ocenia styl jazdy kierowcy w skali 0–100 (spokojny, normalny,
agresywny) i proponuje cenę kolejnego wynajmu. Ocena i cena zależą tylko od tego,
**jak** kierowca jeździ, a nie od tego, **gdzie i czym**.

Zarządca korzysta z panelu w przeglądarce: podsumowanie floty, porównanie modelu
z metodą bazową, lista kierowców z profilem i wyceną, flota aut oraz import nowych
wynajmów z pliku CSV.

- 📄 **Dokumentacja (PL):** [docs/dokumentacja.md](docs/dokumentacja.md)
- 🇬🇧 **Summary (EN):** [docs/summary_en.md](docs/summary_en.md)
- 🗂 **Dane:** [data/README.md](data/README.md) · **Karta tematu:** [karta-tematu-Z5.md](karta-tematu-Z5.md)

## Wyniki w skrócie

Regresja logistyczna, walidacja krzyżowa GroupKFold po kierowcy (5 foldów),
dane syntetyczne: 3000 wynajmów, 598 kierowców.

| Kryterium z karty tematu | Próg | Wynik |
|---|---|---|
| ROC AUC przewidywania szkody | ≥ 0,70 | **0,731** |
| Przewaga nad metodą bazową (przyspieszenia na 100 km, AUC 0,587) | ≥ 0,08 | **+0,144** |
| Spearman: ocena kierowcy a jego prawdziwa, ukryta agresywność | ≥ 0,70 | **0,895** |

Szczegóły, analizy i ograniczenia opisuje [dokumentacja](docs/dokumentacja.md#5-wyniki).

## Uruchomienie

### Wymagania

- Python 3.9 lub nowszy (`python --version`, na macOS zwykle `python3 --version`)
- Przeglądarka z dostępem do internetu (panel ładuje Vue z CDN)
- Ok. 400 MB miejsca na środowisko z bibliotekami

### Szybki start: jedna komenda

Skrypt tworzy środowisko `.venv`, instaluje biblioteki, importuje dane do bazy,
uczy model i uruchamia serwer z panelem.

| System | Polecenie (w katalogu repozytorium) |
|---|---|
| Windows | dwuklik na `run.bat` albo w PowerShellu `.\run.bat` |
| macOS / Linux | `./run.sh` |

Pierwsze uruchomienie trwa 1–2 minuty, kolejne kilka sekund. Gdy w terminalu pojawi
się `Uvicorn running on http://127.0.0.1:8000`, otwórz:

- panel zarządcy: <http://127.0.0.1:8000/>
- interaktywną dokumentację API: <http://127.0.0.1:8000/docs>

Serwer zatrzymasz klawiszami **Ctrl+C**. Inny port: `$env:PORT=8080; .\run.bat`
(PowerShell) albo `PORT=8080 ./run.sh`.

### Krok po kroku

Te same kroki można wykonać ręcznie, np. żeby zobaczyć wynik każdego z nich.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/import_csv.py        # 1. dane z CSV do bazy SQLite
python -m src.model.train           # 2. trening, walidacja, metryki
uvicorn src.api:app --reload        # 3. API i panel
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/import_csv.py        # 1. dane z CSV do bazy SQLite
python -m src.model.train           # 2. trening, walidacja, metryki
uvicorn src.api:app --reload        # 3. API i panel
```

Kolejność ma znaczenie, bo serwer potrzebuje bazy i wytrenowanego modelu:

| Krok | Tworzy |
|---|---|
| import | `data/wynajmy.sqlite3` |
| trening | `models/model.joblib`, `models/metryki.json` (wypisuje też wyniki i kryteria z karty) |

Baza i plik modelu nie są w repozytorium. Każdy tworzy je lokalnie w tych krokach.

### Testy

```bash
python -m pytest
```

36 testów sprawdza skalę oceny, progi stylu, wycenę, endpointy API, import CSV oraz
to, że obszar jazdy, przebieg i auto nie zmieniają oceny kierowcy. Testy API działają
na tymczasowej kopii bazy, więc nie zmieniają danych w `data/`.

### Import nowych wynajmów

- **W panelu:** zakładka „Import CSV”, wybierz plik, kliknij „Importuj”.
- **Z terminala:** `python scripts/import_csv.py --csv sciezka/do/pliku.csv`

Plik musi mieć te same kolumny co `data/wynajmy.csv` (UTF-8, przecinki). Jeśli
którykolwiek wiersz jest błędny, nic nie zostaje zapisane. Nowe wynajmy od razu
zmieniają oceny kierowców. Żeby model się na nich douczył, uruchom ponownie trening.

### Odtworzenie danych od zera

```bash
python scripts/generate_dataset.py --wynajmy 3000 --seed 42 --out data/wynajmy.csv
```

### Gdy coś nie działa

| Objaw | Rozwiązanie |
|---|---|
| `RuntimeError: Brak bazy …` przy starcie serwera | uruchom najpierw `python scripts/import_csv.py` |
| `FileNotFoundError: Brak modelu …` | uruchom najpierw `python -m src.model.train` |
| `AttributeError` związany z modelem po `git pull` | `models/model.joblib` pochodzi ze starszej wersji kodu, uruchom ponownie trening (`run.sh` / `run.bat` robią to zawsze) |
| `No module named pytest` / `httpx` po `git pull` | istniejące `.venv` nie ma nowych bibliotek: `python -m pip install -r requirements.txt` (Windows bez aktywacji: `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`) |
| PowerShell blokuje `Activate.ps1` | nie aktywuj środowiska, wywołuj `.\.venv\Scripts\python.exe` i `.\.venv\Scripts\uvicorn.exe` bezpośrednio |
| `address already in use` / port 8000 zajęty | inny port: `PORT=8080 ./run.sh` albo `$env:PORT=8080; .\run.bat` |
| panel pokazuje „Nie można połączyć się z API” | serwer nie działa albo plik otwarto z dysku. Uruchom serwer i wejdź na <http://127.0.0.1:8000/>, nie otwieraj `frontend/index.html` bezpośrednio |
| pusta strona panelu | brak internetu (Vue z CDN) albo stara wersja w cache: odśwież stronę (Ctrl+F5 / Cmd+Shift+R) |
| `python: command not found` na macOS | użyj `python3` |

## API w skrócie

| Endpoint | Opis |
|---|---|
| `GET /api/podsumowanie` | dane do kafelków panelu |
| `GET /api/metryki` | wyniki modelu, metody bazowej i analiz |
| `GET /api/kierowcy` | oceny, style jazdy i mnożniki ceny kierowców |
| `GET /api/kierowcy/{id}` | profil kierowcy z historią wynajmów |
| `POST /api/wycena` | cena dla kierowcy i stawki bazowej, z uzasadnieniem |
| `GET /api/samochody` | flota: dane aut, wynajmy, szkody, średnia ocena kierowców |
| `POST /api/import` | import wynajmów z pliku CSV |
| `GET /api/mnozniki` | mnożniki ceny dla stylów jazdy |

Pełny, interaktywny opis: `/docs` po uruchomieniu serwera.

## Technologie

Python · pandas · scikit-learn · FastAPI · SQLite · Vue 3 · pytest

## Zespół

Zespół Z5 (Drużyna R), grupa L2 · Sztuczna inteligencja — laboratorium · Collegium Da Vinci · 2026/2027

- **Wojciech Andrejczuk:** model ML, API, koordynacja
- **Błażej Kłoda:** baza danych, panel zarządcy

Dane w projekcie są syntetyczne (opis: [data/README.md](data/README.md)).
