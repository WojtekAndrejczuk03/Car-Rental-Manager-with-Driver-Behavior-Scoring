# Dokumentacja: Menedżer wypożyczalni samochodów z oceną stylu jazdy

**Zespół Z5, grupa L2** · Sztuczna inteligencja — laboratorium · Collegium Da Vinci · 2026/2027
Wojciech Andrejczuk (model ML, API) · Błażej Kłoda (baza danych, panel)

Streszczenie po angielsku: [summary_en.md](summary_en.md) · Uruchomienie: [README](../README.md#uruchomienie)

## 1. Problem

Wypożyczalnie pobierają od wszystkich tę samą stawkę, choć agresywni kierowcy częściej
uszkadzają auta. System uczy się z historii wynajmów, które wzorce jazdy prowadzą do
szkody, ocenia kierowcę w skali 0–100, przypisuje styl jazdy i proponuje cenę kolejnego
wynajmu.

**Dlaczego SI.** Styl jazdy widać w wielu sygnałach naraz, a ich znaczenie zależy od
kontekstu: 130 km/h na autostradzie to spokojna jazda, w mieście agresywna. Nie umiemy
zapisać tej zależności ręcznie, więc model uczy się jej z wynajmów, o których wiadomo,
czy auto wróciło uszkodzone.

## 2. Architektura

```mermaid
flowchart LR
    CSV[data/wynajmy.csv] --> I[import_csv.py] --> DB[(SQLite)]
    CSV --> T[train.py] --> M[model + metryki]
    DB --> API[FastAPI] --> P[panel Vue 3]
    M --> API
```

Python, pandas, scikit-learn, FastAPI, SQLite, Vue 3, pytest.

## 3. Dane

Prawdziwych danych łączących telemetrię ze szkodami nie udało się pozyskać, więc
korzystamy z **danych syntetycznych** z własnego generatora: 3000 wynajmów, 598
kierowców, 26 aut, szkoda w 7,9% wynajmów (opis kolumn: [data/README.md](../data/README.md)).

Każdy kierowca ma ukrytą agresywność. Wynikają z niej spalanie, przyspieszenia
i prędkości, zaszumione obszarem jazdy, mocą auta, ruchem i nawykami kierowcy. Szkoda
zależy od agresywności, przebiegu, typu auta i jazdy po mieście. Prawdziwa agresywność
jest w osobnym pliku i służy **tylko do walidacji**, nigdy do uczenia.

## 4. Model

**Cechy stylu jazdy:** przyspieszenia na 100 km, spalanie względem katalogowego,
prędkość średnia i najwyższa. Każdą porównujemy z typowym kierowcą w tym samym obszarze
(liczba odchyleń standardowych od średniej obszaru). Bez tego surowe prędkości mówią
więcej o obszarze niż o kierowcy.

**Cechy kontekstu:** przebieg, obszar jazdy, typ i moc auta.

**Algorytm:** regresja logistyczna. Wystarcza przy 3000 wynajmów, a jej wagi da się
wytłumaczyć klientowi, co jest ważne, bo ocena wpływa na cenę.

**Ocena zależy tylko od stylu.** Model zwraca dwa wyniki:
- **ryzyko wynajmu**: prawdopodobieństwo szkody (styl i kontekst),
- **ryzyko stylu**: ryzyko tego kierowcy w jednakowym kontekście dla wszystkich
  (ten sam przebieg, obszar i auto).

Ocena i cena wynikają wyłącznie z ryzyka stylu, więc klient z miasta nie płaci więcej
za samą jazdę po mieście.

**Walidacja:** GroupKFold po kierowcy (5 foldów), więc model jest zawsze oceniany na
kierowcach, których nie widział. Metoda bazowa z karty: ryzyko = przyspieszenia na 100 km.

## 5. Wyniki

| Kryterium z karty | Próg | Wynik |
|---|---|---|
| ROC AUC przewidywania szkody | ≥ 0,70 | **0,731** |
| Przewaga nad metodą bazową (AUC 0,587) | ≥ 0,08 | **+0,144** |
| Spearman: ocena a prawdziwa agresywność | ≥ 0,70 | **0,895** |

Kierowcy ocenieni jako spokojni (235) mają średnią prawdziwą agresywność 0,27,
normalni (264) 0,55, a agresywni (99) 0,79.

### Odpowiedzi na uwagi prowadzącego

**Czy obszar jazdy wpływa na cenę?** W pierwszej wersji tak: przy tej samej prawdziwej
agresywności kierowca jeżdżący tylko po mieście dostawał +13 pkt (mały przebieg),
a jeżdżący autostradą −6 pkt. Po porównaniu cech z obszarem i liczeniu oceny z ryzyka
stylu wpływ obszaru wynosi ok. **0 pkt**, a zgodność z agresywnością wzrosła z 0,80 do 0,89.

**Czego model nauczył się ponad regułę z generatora?** Cechy jazdy nie występują we
wzorze na szkodę. Model musiał sam nauczyć się odczytywać z nich ukrytą agresywność.

| Model | ROC AUC |
|---|---|
| tylko kontekst z generatora (przebieg, obszar, auto) | 0,643 |
| **nasz model** | **0,731** |
| „sufit”: model znający prawdziwą agresywność | 0,759 |

Model odzyskuje ok. 3/4 różnicy między samym kontekstem a sufitem. Na danych
syntetycznych nie odkryje niczego, czego nie wpisaliśmy do generatora. Sprawdzamy więc,
czy metoda odtwarza znaną strukturę z zaszumionych danych.

## 6. Ocena i wycena

```
ocena = 50 − 25 · log2(ryzyko_stylu / średnie ryzyko stylu we flocie),  obcięta do 0–100
```

Ryzyko równe średniej daje 50 pkt, 2× mniejsze 75 pkt, 2× większe 25 pkt. Skala
liniowa się nie nadaje, bo przy rzadkich szkodach (8%) prawie każdy dostawałby 85–97 pkt.

| Ocena | Styl | Cena |
|---|---|---|
| 65–100 | spokojny | −10% |
| 35–64 | normalny | stawka bazowa |
| 0–34 | agresywny | +25% |
| brak historii | normalny | stawka bazowa |

Wycena to jawna formuła (stawka bazowa × mnożnik) z jednozdaniowym uzasadnieniem.

## 7. Aplikacja

- **API (FastAPI):** kierowcy, profil z historią, wycena, flota, metryki, import CSV.
  Lista endpointów: [README](../README.md#api-w-skrócie), opis interaktywny pod `/docs`.
- **Panel (Vue 3):** zakładki „Przegląd” (podsumowanie, model a metoda bazowa,
  kierowcy z profilem i wyceną), „Flota” i „Import CSV”. Zakładki „Kierowcy”,
  „Wynajmy” i „Raporty” w menu to zaślepki.
- **Import CSV** jest atomowy: jeśli którykolwiek wiersz jest błędny, nic nie zostaje zapisane.
- **Testy:** 36 testów pytest. Sprawdzają skalę oceny, progi stylu, wycenę, API, import
  oraz to, że obszar, przebieg i auto nie zmieniają oceny.

## 8. Ograniczenia i dalsze kroki

- Dane są syntetyczne. Przed wdrożeniem potrzebne są prawdziwe dane i zgoda klientów (RODO).
- Wobec mocniejszej metody bazowej (przyspieszenia porównane z obszarem, AUC 0,657)
  przewaga modelu wynosi 0,074.
- Kierowcy z jednym wynajmem mogą dostać skrajną ocenę. Pomogłaby minimalna liczba
  wynajmów, zanim ocena zacznie zmieniać cenę.
- Po imporcie model nie douczy się sam, trzeba ponownie uruchomić trening.
- Dalej: wyjaśnienie ceny cechami jazdy, porównanie z lasem losowym i gradient
  boostingiem, dane na żywo z telefonu kierowcy.
