import datetime
from skyfield.api import load, wgs84

def get_subpoints(utc_datetime):
    """
    Calculates the subsolar and sublunar points (latitude/longitude) 
    for a specific UTC datetime.
    
    Args:
        utc_datetime (datetime.datetime): A timezone-aware UTC datetime object.
        
    Returns:
        dict: A dictionary containing latitude and longitude for Sun and Moon.
    """
    
    # 1. Load the JPL ephemeris DE421 (covers 1900-2050).
    # This will download the file 'de421.bsp' (approx 16MB) to the local 
    # folder on the first run, and use the cached version afterwards.
    ts = load.timescale()
    planets = load('de421.bsp')
    
    earth = planets['earth']
    sun = planets['sun']
    moon = planets['moon']

    # 2. Convert python datetime to Skyfield Time object
    t = ts.from_datetime(utc_datetime)

    # 3. Calculate the Sun's position
    # We use .apparent() to account for light-time delay and aberration,
    # ensuring high precision as seen from the center of the Earth.
    sun_pos = earth.at(t).observe(sun).apparent()
    
    # Calculate the subsolar point on the WGS84 ellipsoid
    sun_subpoint = wgs84.subpoint(sun_pos)
    
    # 4. Calculate the Moon's position
    moon_pos = earth.at(t).observe(moon).apparent()
    
    # Calculate the sublunar point
    moon_subpoint = wgs84.subpoint(moon_pos)

    return {
        "timestamp": utc_datetime.isoformat(),
        "sun": {
            "latitude": sun_subpoint.latitude.degrees,
            "longitude": sun_subpoint.longitude.degrees,
            "formatted": f"{sun_subpoint.latitude.degrees:.4f}, {sun_subpoint.longitude.degrees:.4f}"
        },
        "moon": {
            "latitude": moon_subpoint.latitude.degrees,
            "longitude": moon_subpoint.longitude.degrees,
            "formatted": f"{moon_subpoint.latitude.degrees:.4f}, {moon_subpoint.longitude.degrees:.4f}"
        }
    }

if __name__ == "__main__":
    # Example 1: Current UTC time
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    
    print(f"--- Calculation for Current Time ({now_utc}) ---")
    results = get_subpoints(now_utc)
    
    print(f"Subsolar Point (Sun): {results['sun']['formatted']}")
    print(f"Sublunar Point (Moon): {results['moon']['formatted']}")
    print("-" * 30)

    # Example 2: Specific historic date (e.g., Total Solar Eclipse 2024)
    # April 8, 2024, around 18:17 UTC (approximate peak)
    specific_time = datetime.datetime(2024, 4, 8, 18, 17, 0, tzinfo=datetime.timezone.utc)
    specific_time = datetime.datetime(2030, 12, 5, 17, 25, 0, tzinfo=datetime.timezone.utc)
    
    print(f"--- Calculation for Specific Time ({specific_time}) ---")
    historic_results = get_subpoints(specific_time)
    
    print(f"Subsolar Point (Sun): {historic_results['sun']['formatted']}")
    print(f"Sublunar Point (Moon): {historic_results['moon']['formatted']}")
    
    # Note: During a solar eclipse, the sublunar and subsolar points 
    # are very close in Longitude/Latitude (though slightly different 
    # due to parallax and the moon's shadow projection).