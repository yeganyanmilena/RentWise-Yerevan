"""Small geodesy toolkit (haversine + BallTree nearest-neighbour search)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import BallTree

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. Works on scalars or numpy arrays."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


@dataclass
class PointSet:
    """A named set of coordinates with fast nearest / radius queries."""

    names: list[str]
    lats: np.ndarray
    lons: np.ndarray

    def __post_init__(self):
        self.lats = np.asarray(self.lats, dtype=float)
        self.lons = np.asarray(self.lons, dtype=float)
        self._tree = BallTree(np.radians(np.c_[self.lats, self.lons]), metric="haversine")

    def __len__(self):
        return len(self.names)

    def nearest(self, lat, lon):
        """Return (index array, distance-km array) of the nearest member."""
        pts = np.radians(np.c_[np.atleast_1d(lat), np.atleast_1d(lon)].astype(float))
        dist, idx = self._tree.query(pts, k=1)
        return idx[:, 0], dist[:, 0] * EARTH_RADIUS_KM

    def count_within(self, lat, lon, radius_km: float):
        pts = np.radians(np.c_[np.atleast_1d(lat), np.atleast_1d(lon)].astype(float))
        return self._tree.query_radius(pts, r=radius_km / EARTH_RADIUS_KM, count_only=True)

    def within(self, lat, lon, radius_km: float):
        """Names + distances of members inside the radius for ONE point."""
        d = haversine_km(lat, lon, self.lats, self.lons)
        order = np.argsort(d)
        return [(self.names[i], float(d[i])) for i in order if d[i] <= radius_km]
