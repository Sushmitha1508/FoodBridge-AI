"""Shared constants for FoodBridge AI."""
VENUES = ["canteen", "restaurant", "hotel_buffet", "event_hall"]
FEATURES = ["venue", "dow", "holiday", "event", "rain", "footfall"]   # dow: 0=Mon..6=Sun

# relative demand by weekday for each venue type (used only to generate training data)
DOW = {
    "canteen":      [1.0, 1.0, 1.0, 1.0, 0.95, 0.55, 0.15],
    "restaurant":   [0.8, 0.85, 0.9, 0.95, 1.15, 1.3, 1.25],
    "hotel_buffet": [0.8, 0.8, 0.85, 0.9, 1.05, 1.25, 1.15],
    "event_hall":   [0.3, 0.3, 0.4, 0.5, 0.9, 1.5, 1.3],
}
VENUE_LABEL = {"canteen": "College / office canteen", "restaurant": "Restaurant",
               "hotel_buffet": "Hotel buffet", "event_hall": "Event / wedding hall"}
LOCATIONS = {   # donor areas in Bengaluru (lat, lon)
    "Koramangala": (12.9352, 77.6245), "Indiranagar": (12.9784, 77.6408),
    "Jayanagar": (12.9250, 77.5938), "HSR Layout": (12.9116, 77.6474),
    "Whitefield": (12.9698, 77.7500),
}
# SAMPLE NGOs (fictional names, for demonstration only)
NGOS = [
    {"name": "Asha Shelter (sample)", "lat": 12.9300, "lon": 77.6150, "capacity": 120, "need": 3},
    {"name": "Annapurna Community Kitchen (sample)", "lat": 12.9700, "lon": 77.6300, "capacity": 200, "need": 2},
    {"name": "Seva Children's Home (sample)", "lat": 12.9180, "lon": 77.6010, "capacity": 80, "need": 3},
    {"name": "Hope Old-Age Care (sample)", "lat": 12.9500, "lon": 77.6550, "capacity": 60, "need": 2},
    {"name": "Roshni Night Shelter (sample)", "lat": 12.9800, "lon": 77.7300, "capacity": 150, "need": 3},
    {"name": "Disha Learning Centre (sample)", "lat": 12.9050, "lon": 77.6350, "capacity": 100, "need": 1},
    {"name": "Karuna Hospital Trust (sample)", "lat": 12.9650, "lon": 77.5800, "capacity": 90, "need": 2},
]
MEAL_KG = 0.4          # kg of food per meal (approx.)
CO2E_PER_KG = 2.5      # kg CO2e avoided per kg food diverted from landfill (approx.)
