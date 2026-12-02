"""SUMO backend with queries cached only within an unchanged physical frame.

The fast profile uses libsumo; baseline uses TraCI. DUALSYS_SUMO_BACKEND can
override either choice; DUALSYS_OPTIMIZE=0 disables query/distance/I/O caches.
Every step, reload and vehicle mutation invalidates all cached values. Exceptions
are never cached. Station, cognition and memory state are never cached here.
"""

import functools
import importlib
import os
from collections import Counter
from runtime_support import runtime_preset


BACKEND = os.environ.get("DUALSYS_SUMO_BACKEND", runtime_preset()['backend'])
if BACKEND not in ("traci", "libsumo"):
    raise ValueError("DUALSYS_SUMO_BACKEND must be traci or libsumo")
traci = importlib.import_module(BACKEND)


class FrameQueryCache:
    def __init__(self, api):
        self.api = api
        self.values = {}
        self.memberships = {}
        self.stats = Counter()
        self.patches = []

    def invalidate(self):
        self.values.clear()
        self.memberships.clear()
        self.stats["invalidations"] += 1

    def query(self, owner, attribute, label):
        original = getattr(owner, attribute)

        @functools.wraps(original)
        def cached(*args, **kwargs):
            key = (label, args, tuple(sorted(kwargs.items())))
            if key in self.values:
                self.stats[f"hit.{label}"] += 1
                return self.values[key]
            result = original(*args, **kwargs)
            self.stats[f"miss.{label}"] += 1
            self.values[key] = result
            return result

        self.patches.append((owner, attribute, original))
        setattr(owner, attribute, cached)

    def mutation(self, owner, attribute):
        original = getattr(owner, attribute)

        @functools.wraps(original)
        def invalidating(*args, **kwargs):
            self.invalidate()
            try:
                return original(*args, **kwargs)
            finally:
                self.invalidate()

        self.patches.append((owner, attribute, original))
        setattr(owner, attribute, invalidating)

    def ids(self, kind):
        if kind not in self.memberships:
            query = self.api.vehicle.getIDList if kind == "active" else self.api.simulation.getPendingVehicles
            self.memberships[kind] = frozenset(query())
            self.stats[f"membership_build.{kind}"] += 1
        else:
            self.stats[f"membership_hit.{kind}"] += 1
        return self.memberships[kind]

    def install(self):
        for owner, prefix, attributes in [
            (self.api.vehicle, "vehicle", ("getIDList", "getSpeed", "getRoadID", "getPosition")),
            (self.api.simulation, "simulation", ("getPendingVehicles", "getLoadedIDList")),
        ]:
            for attribute in attributes:
                self.query(owner, attribute, f"{prefix}.{attribute}")
        for attribute in ("start", "load", "close", "simulationStep"):
            self.mutation(self.api, attribute)
        for attribute in ("add", "addFull", "remove", "setRoute", "setRouteID", "changeTarget", "moveTo", "moveToXY", "setSpeed", "slowDown"):
            if hasattr(self.api.vehicle, attribute):
                self.mutation(self.api.vehicle, attribute)
        if hasattr(self.api.simulation, "clearPending"):
            self.mutation(self.api.simulation, "clearPending")
        return self

    def uninstall(self):
        for owner, attribute, original in reversed(self.patches):
            setattr(owner, attribute, original)
        self.patches.clear()
        self.invalidate()


CACHE = FrameQueryCache(traci).install() if os.environ.get("DUALSYS_OPTIMIZE", "1") != "0" else None


def active_vehicle_ids():
    return CACHE.ids("active") if CACHE else frozenset(traci.vehicle.getIDList())


def pending_vehicle_ids():
    return CACHE.ids("pending") if CACHE else frozenset(traci.simulation.getPendingVehicles())
