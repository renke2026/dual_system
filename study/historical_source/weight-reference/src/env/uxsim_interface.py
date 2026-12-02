"""UXsim traffic adapter for the project's existing EV and grid controller."""

from bisect import bisect_right
from collections import Counter, deque
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate
import math
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from uxsim import World

from config import CONFIG


class _DiscardEntryLog:
    def __setitem__(self, _time, _vehicle):
        pass


class _ControllerWorld(World):
    def finalize_scenario(self, tmax=None):
        # Keep native UXsim stepping and capacities. The controller provides
        # routes and logs outcomes, so dense OD arrays and link histories are
        # unnecessary (and would grow with the full city's size and horizon).
        if self.TMAX is None:
            self.TMAX = tmax
        self.T = 0
        self.TIME = 0
        self.TSIZE = round(self.TMAX / self.DELTAT)
        self.analyzer = SimpleNamespace(average_speed=0.0, average_speed_count=0)
        for node in self.NODES:
            node.signal_log = deque(maxlen=1)
        no_entry_log = _DiscardEntryLog()
        no_time_history = np.empty(0)
        for link in self.LINKS:
            link.vehicles_enter_log = no_entry_log
            link.traveltime_actual = no_time_history
            link.traveltime_instant = deque((link.length / link.u,), maxlen=1)
            link.cum_arrival = deque(maxlen=2)
            link.cum_departure = deque(maxlen=2)
            link.last_controller_tick = -1
        self.finalized = 1

    def _refresh_link(self, link):
        idle_ticks = self.T - link.last_controller_tick - 1
        if idle_ticks and link.capacity_in is not None:
            # Accumulate the same unused capacity credits as the native
            # per-tick Link.update calls on an empty, unused link.
            minimum = self.DELTAN * link.number_of_lanes
            for side in ("in", "out"):
                name = f"capacity_{side}_remain"
                remaining = getattr(link, name)
                credit = getattr(link, f"capacity_{side}") * self.DELTAT
                if credit > 0 and remaining < minimum:
                    refills = min(idle_ticks, math.ceil((minimum - remaining) / credit))
                    setattr(link, name, remaining + refills * credit)
        link.update()
        link.last_controller_tick = self.T

    def advance(self):
        if self.T >= self.TSIZE:
            raise RuntimeError("UXsim reached the configured traffic horizon")
        links, nodes = set(), set()
        for vehicle in self.VEHICLES_LIVING.values():
            if vehicle.state == "wait":
                nodes.add(vehicle.orig)
                links.add(vehicle.specified_route[0])
            elif vehicle.state == "run":
                link = vehicle.link
                links.add(link)
                node = link.end_node
                if node.incoming_vehicles:
                    nodes.add(node)
        for node in nodes:
            links.update(vehicle.route_next_link for vehicle in node.incoming_vehicles
                         if vehicle.route_next_link is not None)
        for link in links:
            self._refresh_link(link)
        # Match the upstream ordering of generation, transfers and movement.
        # Empty junctions have no capacity or signal state to advance here.
        junctions = sorted(nodes, key=lambda node: node.id)
        for node in junctions:
            node.generate()
            node.update()
        for node in junctions:
            node.transfer()
        for vehicle in self.VEHICLES_RUNNING.values():
            vehicle.carfollow()
        for vehicle in tuple(self.VEHICLES_LIVING.values()):
            vehicle.update()
        self.T += 1
        self.TIME = self.T * self.DELTAT


@dataclass(frozen=True)
class RoadRoute:
    edges: tuple
    length: float
    travelTime: float


@dataclass(frozen=True)
class _SignalMovement:
    phase_ends: tuple
    offset: float
    green_phases: frozenset

    def permits(self, seconds):
        phase = bisect_right(self.phase_ends, (seconds - self.offset) % self.phase_ends[-1])
        return phase in self.green_phases


@dataclass
class _Trip:
    vehicle: object
    admitted_at: float | None = None
    checkpoint_m: float = 0.0


class UXsimManager:
    def __init__(self, network, *, track_distance: bool = True):
        self.network = network
        self.track_distance = track_distance
        self._edges = {
            edge.getID(): edge for edge in network.getEdges()
            if edge.allows("passenger") and edge.getLength() > 0 and edge.getSpeed() > 0
        }
        if not self._edges:
            raise ValueError("UXsim requires a network with passenger-vehicle roads")
        self._signals = self._signal_movements()
        self._edge_ids = tuple(self._edges)
        self._edge_index = {name: i for i, name in enumerate(self._edge_ids)}
        self._reverse_turns = self._build_turn_graph()
        self._next_edge = lru_cache(maxsize=512)(self._find_routes_to)
        self._path = lru_cache(maxsize=65536)(self._find_path)
        self._route_cost = lru_cache(maxsize=262144)(self._static_route_cost)
        self.world = None

    def _signal_movements(self):
        movements = {}
        for signal in self.network.getTrafficLights():
            programs = signal.getPrograms()
            if not programs:
                continue
            program = programs.get("0") or next(iter(programs.values()))
            phases = program.getPhases()
            if not phases or any(phase.duration <= 0 for phase in phases):
                continue
            ends = tuple(accumulate(phase.duration for phase in phases))
            indices = {}
            for from_lane, to_lane, index in signal.getConnections():
                if from_lane.allows("passenger") and to_lane.allows("passenger") and index >= 0:
                    key = (from_lane.getEdge().getID(), to_lane.getEdge().getID())
                    indices.setdefault(key, set()).add(index)
            for movement, lane_indices in indices.items():
                green = frozenset(
                    i for i, phase in enumerate(phases)
                    if any(j < len(phase.state) and phase.state[j] in "GgsOo" for j in lane_indices)
                )
                movements[movement] = _SignalMovement(ends, program.getOffset(), green)
        return movements

    def _admit_green_movements(self, node):
        if not node.incoming_vehicles:
            return
        now = self.world.T * self.world.DELTAT
        for vehicle in tuple(node.incoming_vehicles):
            if vehicle.route_next_link is not None:
                key = (vehicle.link.attribute, vehicle.route_next_link.attribute)
                signal = self._signals.get(key)
                if signal is not None and not signal.permits(now):
                    node.incoming_vehicles.remove(vehicle)

    def _build_turn_graph(self):
        # Route between directed roads, so a shared junction does not make
        # prohibited turns or travel against traffic possible.
        rows, columns, seconds = [], [], []
        for origin, edge in self._edges.items():
            for neighbor in edge.getAllowedOutgoing("passenger"):
                destination = neighbor.getID()
                signal = self._signals.get((origin, destination))
                if destination not in self._edge_index or (signal is not None and not signal.green_phases):
                    continue
                rows.append(self._edge_index[destination])
                columns.append(self._edge_index[origin])
                seconds.append(neighbor.getLength() / neighbor.getSpeed())
        size = len(self._edge_ids)
        return csr_matrix((seconds, (rows, columns)), shape=(size, size))

    def _find_routes_to(self, destination):
        _, next_edge = dijkstra(self._reverse_turns, indices=destination, return_predecessors=True)
        return next_edge

    def start(self):
        sim = CONFIG.simulation
        self.world = _ControllerWorld(
            deltan=1, reaction_time=sim.traffic_step_seconds, route_choice_principle="assigned",
            random_seed=CONFIG.generation.agents_seed, print_mode=0, save_mode=0, show_mode=0,
            show_progress=0, vehicle_logging_timestep_interval=-1, tmax=sim.sumo_max_end_time,
        )
        world = self.world
        junctions = {}
        signal_nodes = {self._edges[edge].getToNode().getID() for edge, _ in self._signals if edge in self._edges}
        for node in self.network.getNodes():
            node_id = node.getID()
            junctions[node_id] = world.addNode(
                f"junction:{node_id}", *node.getCoord(),
                user_function=self._admit_green_movements if node_id in signal_nodes else None,
            )
        self._parts = {}
        for edge_id, edge in self._edges.items():
            origin, destination = edge.getFromNode(), edge.getToNode()
            # Match the existing activity anchor near the entrance of each
            # directed edge. Split very short edges at their midpoint.
            length = edge.getLength()
            anchor_m = min(CONFIG.vehicle.length_m, length / 2)
            ratio = anchor_m / length
            x0, y0 = origin.getCoord()
            x1, y1 = destination.getCoord()
            anchor = world.addNode(f"access:{edge_id}", x0 + (x1 - x0) * ratio, y0 + (y1 - y0) * ratio)
            lanes = sum(lane.allows("passenger") for lane in edge.getLanes())
            settings = dict(free_flow_speed=edge.getSpeed(), number_of_lanes=lanes, attribute=edge_id)
            first = world.addLink(f"entry:{edge_id}", junctions[origin.getID()], anchor, anchor_m, **settings)
            later = world.addLink(f"road:{edge_id}", anchor, junctions[destination.getID()], length - anchor_m, **settings)
            self._parts[edge_id] = (first, later)
        self._route_preferences = dict.fromkeys((link.id for link in world.LINKS), 0)
        world.finalize_scenario()
        self._trips = {}
        self._arrivals = {}
        self._counters = Counter()
        self.scheduled_legs = 0

    def reload(self):
        self.start()

    def close(self):
        self._trips.clear()
        self._arrivals.clear()
        self._parts.clear()
        self.world = None

    def has_location(self, edge_id):
        return edge_id in self._edges

    def _find_path(self, origin, destination):
        start = self._edge_index.get(origin)
        end = self._edge_index.get(destination)
        if start is None or end is None:
            return ()
        path = [origin]
        if start != end:
            next_edge = self._next_edge(end)
            while start != end:
                start = next_edge[start]
                if start < 0:
                    return ()
                path.append(self._edge_ids[start])
        return tuple(path)

    def _route(self, origin, destination, vehicle=None):
        path = self._path(origin, destination)
        if not path:
            return None
        head, tail = self._parts[origin]
        if origin == destination:
            if vehicle is None:
                return RoadRoute((), 0.0, 0.0)
            if vehicle.link is not head:
                return None
            links = [head]
        else:
            links = [tail]
            for edge in path[1:-1]:
                links.extend(self._parts[edge])
            links.append(self._parts[destination][0])
            if vehicle is not None and vehicle.link is head:
                links.insert(0, head)
        progress = vehicle.x if vehicle is not None else 0.0
        travel_time = math.fsum(link.length / link.u for link in links) - progress / links[0].u
        return RoadRoute(tuple(links), math.fsum(link.length for link in links) - progress, travel_time)

    def route_length_km(self, origin, destination):
        return self._route_cost(origin, destination)[0]

    def route_time_seconds(self, origin, destination):
        return self._route_cost(origin, destination)[1]

    def _static_route_cost(self, origin, destination):
        route = self._route(origin, destination)
        return (route.length / 1000, route.travelTime) if route is not None else (math.inf, math.inf)

    def route_from_vehicle(self, vehicle_id, destination):
        trip = self._trips.get(vehicle_id)
        if trip is None or trip.vehicle.link is None:
            return None
        return self._route(trip.vehicle.link.attribute, destination, trip.vehicle)

    def remaining_distance_km(self, vehicle_id, destination, *, at_edge_end=False):
        route = self.route_from_vehicle(vehicle_id, destination)
        if route is None:
            return math.inf
        extra_m = self._parts[destination][1].length if at_edge_end else 0.0
        return (route.length + extra_m) / 1000

    def add_vehicle_to_sumo(self, vehicle_id, origin, destination):
        """Submit a leg using the controller's existing road-manager interface."""
        if not origin or not destination or origin == destination:
            return False
        if vehicle_id in self._trips:
            return self.change_target(vehicle_id, destination)
        route = self._route(origin, destination)
        if route is None:
            return False
        vehicle = self.world.addVehicle(
            route.edges[0].start_node, route.edges[-1].end_node, self.world.T,
            name=vehicle_id, departure_time_is_time_step=1, route_pref={}, direct_call=False,
        )
        vehicle.route_pref = self._route_preferences
        vehicle.enforce_route(route.edges)
        self._trips[vehicle_id] = _Trip(vehicle)
        self.scheduled_legs += 1
        return True

    @staticmethod
    def _entered_links(vehicle):
        return [link for _, link in vehicle.log_t_link if not isinstance(link, str)]

    def change_target(self, vehicle_id, destination, *, route=None):
        trip = self._trips.get(vehicle_id)
        if trip is None or trip.vehicle.link is None or destination not in self._parts:
            return False
        vehicle = trip.vehicle
        route = self.route_from_vehicle(vehicle_id, destination) if route is None else route
        if (route is None or not route.edges or route.edges[0] is not vehicle.link
                or route.edges[-1] is not self._parts[destination][0]):
            return False

        # UXsim indexes an enforced route by the distance through its link
        # history. Keep the driven prefix and replace the remaining suffix.
        vehicle.enforce_route([*self._entered_links(vehicle)[:-1], *route.edges])
        vehicle.dest = route.edges[-1].end_node
        vehicle.flag_waiting_for_trip_end = 0
        node = vehicle.link.end_node
        if vehicle in node.incoming_vehicles:
            node.incoming_vehicles.remove(vehicle)
        if vehicle.x >= vehicle.link.length and node is not vehicle.dest:
            vehicle.route_next_link_choice()
            node.incoming_vehicles.append(vehicle)
        return True

    def remove_vehicle_from_sumo(self, vehicle_id, *, stranded=False):
        trip = self._trips.pop(vehicle_id, None)
        if trip is None:
            return
        vehicle = trip.vehicle
        link = vehicle.link
        if link is not None:
            if vehicle in link.end_node.incoming_vehicles:
                link.end_node.incoming_vehicles.remove(vehicle)
            link.vehicles.remove(vehicle)
            # UXsim assigns virtual lanes in insertion order. Reconnect the
            # followers after removing a vehicle from the middle of the link.
            queue = list(link.vehicles)
            lanes = link.number_of_lanes
            for i, follower in enumerate(queue):
                follower.lane = i % lanes
                follower.leader = queue[i - lanes] if i >= lanes else None
                follower.follower = queue[i + lanes] if i + lanes < len(queue) else None
        elif vehicle.state == "wait":
            vehicle.orig.generation_queue.remove(vehicle)
        self.world.VEHICLES_RUNNING.pop(vehicle.name, None)
        self.world.VEHICLES_LIVING.pop(vehicle.name, None)
        self.world.VEHICLES.pop(vehicle.name)
        self._counters["aborted_legs"] += 1

    def step(self):
        self._arrivals.clear()
        self.world.advance()
        for vehicle_id, trip in tuple(self._trips.items()):
            vehicle = trip.vehicle
            if vehicle.state in ("run", "end") and trip.admitted_at is None:
                trip.admitted_at = vehicle.link_arrival_time
                self._counters["inserted_legs"] += 1
                self._counters["insertion_delay_s"] += trip.admitted_at - vehicle.departure_time * self.world.DELTAT
            if vehicle.state == "end":
                self._arrivals[vehicle_id] = trip
                self._counters["arrived_legs"] += 1
                self.world.VEHICLES.pop(vehicle.name)
                del self._trips[vehicle_id]
            elif vehicle.state == "abort":
                raise RuntimeError(f"UXsim aborted the assigned route for {vehicle_id}")
        return self.get_arrived_vehicles()

    def get_arrived_vehicles(self):
        return tuple(self._arrivals)

    def active_ids(self):
        return self.world.VEHICLES_RUNNING.keys()

    def get_active_vehicles(self):
        return self.active_ids()

    def pending_trip_ids(self):
        return self._trips.keys() - self.active_ids()

    def _measured_progress(self, vehicle):
        links = self._entered_links(vehicle)
        current = vehicle.link
        completed = links[:-1] if current is not None else links
        distance = math.fsum(link.length for link in completed)
        free_flow = math.fsum(link.length / link.u for link in completed)
        if current is not None:
            distance += vehicle.x
            free_flow += vehicle.x / current.u
        return distance, free_flow

    def distance_since_checkpoint(self, vehicle_id, *, arrived=False):
        trip = (self._arrivals if arrived else self._trips)[vehicle_id]
        distance, _ = self._measured_progress(trip.vehicle)
        delta = distance - trip.checkpoint_m
        trip.checkpoint_m = distance
        return max(0.0, delta)

    def vehicle_edge(self, vehicle_id):
        return self._trips[vehicle_id].vehicle.link.attribute

    def edge_progress_m(self, vehicle_id):
        vehicle = self._trips[vehicle_id].vehicle
        head, tail = self._parts[vehicle.link.attribute]
        return vehicle.x + (head.length if vehicle.link is tail else 0)

    def vehicle_position(self, vehicle_id):
        vehicle = self._trips[vehicle_id].vehicle
        link = vehicle.link
        share = vehicle.x / link.length
        return (link.start_node.x + (link.end_node.x - link.start_node.x) * share,
                link.start_node.y + (link.end_node.y - link.start_node.y) * share)

    def vehicle_speed(self, vehicle_id):
        return self._trips[vehicle_id].vehicle.v

    def edge_mean_speed(self, edge_id):
        head, tail = self._parts[edge_id]
        count = len(head.vehicles) + len(tail.vehicles)
        return (head.speed * len(head.vehicles) + tail.speed * len(tail.vehicles)) / count if count else head.u

    def vehicle_delay_seconds(self, vehicle_id):
        trip = self._trips[vehicle_id]
        _, free_flow = self._measured_progress(trip.vehicle)
        return max(0.0, self.world.TIME - trip.admitted_at - free_flow)

    def traffic_counters(self):
        return self._counters | Counter(loaded_legs=self.scheduled_legs)
