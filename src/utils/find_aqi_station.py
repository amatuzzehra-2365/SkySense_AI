import os

import requests
from dotenv import load_dotenv

load_dotenv()
TOKEN = os.getenv("AQICN_API_KEY")

for keyword in ["islamabad", "rawalpindi", "pakistan"]:
    r = requests.get(
        "https://api.waqi.info/search/",
        params={"token": TOKEN, "keyword": keyword},
        timeout=15,
    ).json()
    print(f"\n--- {keyword} ---")
    for s in r.get("data", []):
        print(s["uid"], "|", s["station"]["name"], "|", s["aqi"], "|", s["time"]["stime"])