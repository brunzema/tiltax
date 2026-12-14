"""Downloads a weekly light curve from the Fermi-LAT Light Curve Repository (public NASA data).

    python -m benchmarks.applications.fetch_fermi "4FGL J0948.9+0022"

Kocevski et al. (2023), The Fermi-LAT Light Curve Repository, ApJS 265, 31;
https://fermi.gsfc.nasa.gov/ssc/data/access/lat/LightCurveRepository/
"""

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

URL = ("https://fermi.gsfc.nasa.gov/ssc/data/access/lat/LightCurveRepository/queryDB.php?"
       "typeOfRequest=lightCurveData&source_name={}&cadence=weekly&flux_type=photon&index_type=fixed&ts_min=4")


def fetch(source):
    with urllib.request.urlopen(URL.format(urllib.parse.quote_plus(source)), timeout=120) as response:
        data = json.loads(response.read())
    path = Path(__file__).resolve().parents[1] / "data" / f"fermi_lcr_{source.replace(' ', '_')}_weekly.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(dict(source=source, cadence="weekly", ts_min=4, url=URL.format(source), **data)))
    print(f"wrote {path}: {len(data['flux'])} detections, {len(data['flux_upper_limits'])} upper limits")


if __name__ == "__main__":
    fetch(sys.argv[1] if len(sys.argv) > 1 else "4FGL J0948.9+0022")
