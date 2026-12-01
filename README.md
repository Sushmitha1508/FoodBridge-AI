# FoodBridge AI

AI-powered surplus-food prediction and NGO matching for **UN SDG 2 - Zero Hunger**
(Lenovo / Bharat Care AI Capstone Project).

## Problem

Canteens, restaurants, hotels and event halls often cook more than needed and throw the rest away,
while nearby shelters and community kitchens struggle to feed people.

## Solution

1. **Forecast** the day's demand with a Gradient Boosting model (weekday, holiday, event, rain, venue type, footfall).
2. **Estimate surplus** = meals prepared - predicted demand, and recommend a smarter cooking quantity.
3. **Match** the safe-to-donate surplus (90% of the estimate) to nearby NGOs using a greedy optimiser that weighs need level, distance and capacity, with a ~1 hour delivery limit.
4. **Chat with FoodBot**: a conversational assistant that understands typos, extracts details from your message, runs what-if scenarios through the ML model, remembers the last scenario for follow-ups, and can act in the app (fill the form, confirm a donation).
5. **Track impact**: meals redirected, food saved (kg) and approximate CO2e avoided.

## Tech stack

Python, Flask, scikit-learn (Gradient Boosting, TF-IDF chatbot), pandas, NumPy, joblib, HTML/CSS/JavaScript (SVG charts and map).

## FoodBot (chatbot)

Works fully offline using TF-IDF (word + character n-grams) intent matching, rule-based entity extraction
(weekday, meals, footfall, venue, area, holiday/rain/event), live calls to the forecasting model and NGO matcher,
and a small memory so follow-ups like "and on Sunday?" work.

Try: `how much surplus today?`, `what if I cook 300 meals on Saturday?`, `and on sunday?`,
`restaurant in whitefield on friday with 200 people cooking 250 meals`, `set meals prepared to 400`,
`which ngo gets the food?`, `donate now`, `is it safe to donate cooked food?`

Optional: set `ANTHROPIC_API_KEY` (and optionally `ANTHROPIC_MODEL`) to let FoodBot answer open-ended
questions with an LLM. Without a key it uses the offline answers. The LLM path is optional and was not
tested live during development.

## Run locally

```bash
pip install -r requirements.txt
python model/train_model.py
python app.py            # open http://127.0.0.1:5000
python run_tests.py
```

## Data & limitations

Training data is **synthetic** (8,000 daily records generated from assumed demand patterns with 8% noise).
NGOs listed are **fictional sample data**. Real deployment needs real sales/attendance history,
verified NGO partners and compliance with food-safety rules (e.g. FSSAI guidelines).

## Future scope

Mobile app for donors and NGO volunteers, live NGO availability, route optimisation for pickup vehicles,
real sales-data integration, food-safety/expiry checks, multi-language support.

## License

MIT
