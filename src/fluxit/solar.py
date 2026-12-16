"""Solar position calculations (NOAA solar equations).

Pure-Python implementation of solar elevation angle from latitude, longitude,
and UTC datetime.  Used by both the processing engine and the desktop UI for
day/night classification.

Reference
---------
NOAA Solar Calculator spreadsheet (https://gml.noaa.gov/grad/solcalc/)
Based on Jean Meeus, *Astronomical Algorithms*, 2nd ed.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone


def solar_elevation(
    dt: datetime,
    latitude: float,
    longitude: float,
) -> float:
    """Return solar elevation angle in degrees for the given time and place.

    Parameters
    ----------
    dt : datetime
        UTC datetime (naive datetimes are assumed UTC).
    latitude : float
        Latitude in decimal degrees (positive north).
    longitude : float
        Longitude in decimal degrees (positive east).

    Returns
    -------
    float
        Solar elevation angle in degrees.  Positive = above horizon.
    """
    # Ensure UTC
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)

    # Julian day number
    jd = _julian_day(dt)
    jc = (jd - 2451545.0) / 36525.0  # Julian century

    # Sun's geometric mean longitude (deg)
    L0 = (280.46646 + jc * (36000.76983 + 0.0003032 * jc)) % 360

    # Sun's mean anomaly (deg)
    M = (357.52911 + jc * (35999.05029 - 0.0001537 * jc)) % 360
    M_rad = math.radians(M)

    # Eccentricity of Earth's orbit
    e = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)

    # Sun's equation of center (deg)
    C = (
        math.sin(M_rad) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
        + math.sin(2 * M_rad) * (0.019993 - 0.000101 * jc)
        + math.sin(3 * M_rad) * 0.000289
    )

    # Sun's true longitude and apparent longitude (deg)
    sun_true_lon = L0 + C
    omega = 125.04 - 1934.136 * jc
    sun_app_lon = sun_true_lon - 0.00569 - 0.00478 * math.sin(math.radians(omega))

    # Mean obliquity of the ecliptic (deg)
    obliq_mean = (
        23.0 + (26.0 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60) / 60
    )
    obliq_corr = obliq_mean + 0.00256 * math.cos(math.radians(omega))
    obliq_rad = math.radians(obliq_corr)

    # Solar declination (rad)
    sin_decl = math.sin(obliq_rad) * math.sin(math.radians(sun_app_lon))
    decl = math.asin(sin_decl)

    # Equation of time (minutes)
    y = math.tan(obliq_rad / 2) ** 2
    L0_rad = math.radians(L0)
    eq_time = 4 * math.degrees(
        y * math.sin(2 * L0_rad)
        - 2 * e * math.sin(M_rad)
        + 4 * e * y * math.sin(M_rad) * math.cos(2 * L0_rad)
        - 0.5 * y * y * math.sin(4 * L0_rad)
        - 1.25 * e * e * math.sin(2 * M_rad)
    )

    # True solar time (minutes from midnight)
    time_frac = dt.hour / 24 + dt.minute / 1440 + dt.second / 86400
    true_solar_time = (time_frac * 1440 + eq_time + 4 * longitude) % 1440

    # Hour angle (deg)
    if true_solar_time < 0:
        ha = true_solar_time / 4 + 180
    else:
        ha = true_solar_time / 4 - 180

    ha_rad = math.radians(ha)
    lat_rad = math.radians(latitude)

    # Solar elevation
    sin_elev = (
        math.sin(lat_rad) * math.sin(decl)
        + math.cos(lat_rad) * math.cos(decl) * math.cos(ha_rad)
    )
    elevation = math.degrees(math.asin(max(-1.0, min(1.0, sin_elev))))
    return elevation


def is_daytime(
    dt: datetime,
    latitude: float,
    longitude: float,
    threshold: float = 0.0,
) -> bool:
    """Return True if the sun is above the horizon.

    Parameters
    ----------
    dt : datetime
        UTC datetime.
    latitude, longitude : float
        Site coordinates in decimal degrees.
    threshold : float
        Elevation threshold in degrees (default 0 = geometric horizon).
    """
    return solar_elevation(dt, latitude, longitude) > threshold


def _julian_day(dt: datetime) -> float:
    """Compute Julian Day Number from a UTC datetime."""
    y = dt.year
    m = dt.month
    if m <= 2:
        y -= 1
        m += 12
    A = y // 100
    B = 2 - A + A // 4
    day_frac = dt.hour / 24 + dt.minute / 1440 + dt.second / 86400
    return (
        math.floor(365.25 * (y + 4716))
        + math.floor(30.6001 * (m + 1))
        + dt.day
        + day_frac
        + B
        - 1524.5
    )
