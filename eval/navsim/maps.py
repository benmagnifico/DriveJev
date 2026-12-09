"""Read-only access to the nuPlan vector maps through nuplan-devkit.

Set NUPLAN_MAPS_ROOT to the nuPlan maps folder (the one holding nuplan-maps-v1.0.json) and optionally
NUPLAN_MAP_VERSION (default nuplan-maps-v1.0). nuplan-devkit's GPKGMapsDB creates a lock folder inside the map
root; here the lock folder lives in NUPLAN_LOCK_DIR (default: a folder in the system temp directory) so the map
folder can stay read-only.
"""
from __future__ import annotations

import json
import os
import tempfile
from functools import lru_cache

os.environ.setdefault("NUPLAN_DATA_STORE", "local")

from nuplan.database.common.blob_store.creator import BlobStoreCreator  # noqa: E402
from nuplan.database.maps_db.gpkg_mapsdb import GPKGMapsDB, MAP_DIMENSIONS, MAX_ATTEMPTS, SECONDS_BETWEEN_ATTEMPTS  # noqa: E402

CITIES = ["us-nv-las-vegas-strip", "us-pa-pittsburgh-hazelwood", "us-ma-boston", "sg-one-north"]


class ReadOnlyLockGPKGMapsDB(GPKGMapsDB):
    """GPKGMapsDB whose lock folder is outside the map root (otherwise the same __init__)."""

    def __init__(self, map_version, map_root, lock_dir):
        self._map_version = map_version
        self._map_root = map_root
        self._blob_store = BlobStoreCreator.create_mapsdb(map_root=self._map_root)
        self._metadata = json.load(self._blob_store.get(f"{self._map_version}.json"))
        self._map_dimensions = MAP_DIMENSIONS
        self._max_attempts = MAX_ATTEMPTS
        self._seconds_between_attempts = SECONDS_BETWEEN_ATTEMPTS
        self._map_lock_dir = lock_dir
        os.makedirs(self._map_lock_dir, exist_ok=True)
        self._load_map_data()

    def __reduce__(self):
        return self.__class__, (self._map_version, self._map_root, self._map_lock_dir)


@lru_cache(maxsize=1)
def maps_db():
    if os.environ["NUPLAN_DATA_STORE"] != "local":
        raise SystemExit("NUPLAN_DATA_STORE must be local")
    root = os.environ.get("NUPLAN_MAPS_ROOT")
    if not root:
        raise SystemExit("set NUPLAN_MAPS_ROOT to the nuPlan maps folder")
    lock = os.environ.get("NUPLAN_LOCK_DIR") or os.path.join(tempfile.gettempdir(), "nuplan_map_locks")
    return ReadOnlyLockGPKGMapsDB(os.environ.get("NUPLAN_MAP_VERSION", "nuplan-maps-v1.0"), root, lock)


def vector_layer(city, layer):
    """GeoDataFrame of one map layer in the city's UTM frame (the frame of NAVSIM ego2global)."""
    return maps_db().load_vector_layer(city, layer)
