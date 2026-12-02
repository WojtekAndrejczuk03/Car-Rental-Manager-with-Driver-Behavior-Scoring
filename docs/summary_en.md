# Car Rental Manager with Driver Behavior Scoring: summary

**Team Z5, group L2** · Artificial Intelligence lab · Collegium Da Vinci · 2026/2027
Wojciech Andrejczuk (ML model, API) · Błażej Kłoda (database, manager dashboard)

Full documentation (in Polish): [dokumentacja.md](dokumentacja.md). How to run: [README](../README.md#uruchomienie).

## Problem

Small car rental companies charge every customer the same rate, although some drive
far more aggressively than others and cause more damage. Careful drivers end up paying
for aggressive ones. Our system learns from past rentals which driving patterns lead to
damage, scores each driver from 0 to 100, assigns a driving style (calm, normal,
aggressive) and proposes the price of the next rental.

## How it works

1. **Data.** Each rental records fuel consumption, harsh accelerations, average and top
   speed, driving area (city, rural road, motorway, mixed), mileage, the car and whether
   it came back damaged. We could not obtain real rental data combining telematics with
   damage, so we use a **synthetic dataset** from our own generator: 3,000 rentals, 598
   drivers, 26 car models, 7.9% damaged. Each driver has a hidden "true aggressiveness"
   that drives their telemetry. It is stored in a separate file and used **only for
   validation**, never for training.
2. **Model.** Logistic regression (scikit-learn) predicts the probability of damage.
   Driving measures are compared with a typical driver in the **same area**, because
   130 km/h is calm on a motorway but very aggressive in a city. The model also uses
   context features (mileage, area, car type and power) to predict damage accurately.
3. **Fair score.** The driver's score uses **only their driving style**: we compute the
   risk the driver would have in the same reference context for everyone (same mileage,
   area and car). City drivers are not penalised for driving in a city, and the car
   type is priced through the base rate rather than the driver's score.
4. **Pricing.** The score maps to a style and a price multiplier: calm (score ≥ 65)
   gets 10% off, normal pays the base rate, aggressive (score < 35) pays 25% more.
   New drivers without history pay the base rate. Pricing is a transparent formula,
   not part of the model.
5. **Application.** SQLite database, FastAPI backend and a Vue 3 dashboard for the
   rental manager. The dashboard shows an overview, model vs. baseline, a driver list
   with profiles and price quotes, the fleet, and CSV import of new rentals.

## Results

Cross-validation with GroupKFold by driver (5 folds), so the model is always tested on
drivers it has not seen:

| Success criterion (from our project proposal) | Target | Result |
|---|---|---|
| ROC AUC of damage prediction | ≥ 0.70 | **0.731** |
| Improvement over baseline (harsh accelerations per 100 km, AUC 0.587) | ≥ 0.08 | **+0.144** |
| Spearman correlation of driver score with true aggressiveness | ≥ 0.70 | **0.895** |

All three criteria are met. Score-based styles match the hidden truth well: drivers
rated calm have a mean true aggressiveness of 0.27, normal 0.55 and aggressive 0.79.

**What the model learned.** A model that knows only the context we wrote into the
generator (mileage, area, car) reaches AUC 0.643. A "ceiling" model that knows the true
aggressiveness reaches 0.759. Our model reaches 0.731, so it recovers about three
quarters of that gap by inferring driving style from noisy telemetry. This mapping
appears nowhere in the generator's damage formula. After the fix described above, the
driving area changes a driver's score by about 0 points at equal true aggressiveness.
Before the fix, a city-only driver gained about 13 points.

## Limitations and next steps

- Results come from synthetic data with a known structure. They show that the method
  works, not how real drivers behave. Real rental data would be needed before
  deployment, together with customer consent under GDPR.
- A stronger baseline (accelerations compared within each area) reaches AUC 0.657,
  so the model's lead over it is 0.074.
- Drivers with a single rental can get extreme scores. A minimum number of rentals
  before the score affects the price would fix this.
- Next steps: per-feature explanation of the price, comparison with random forest and
  gradient boosting, and live data collection from the driver's phone.

## Running it

```bash
./run.sh          # macOS / Linux
.\run.bat         # Windows
```

Then open <http://127.0.0.1:8000/>. Tests: `python -m pytest` (36 tests).
