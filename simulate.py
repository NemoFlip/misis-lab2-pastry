import argparse
import bisect
import csv
import heapq
import json
import random
from collections import defaultdict, deque
from pathlib import Path


SIZE = 1 << 32
BITS = 32
SCENARIOS = ("stable", "churn", "mass")


def ring_distance(left, right):
    diff = abs(left - right)
    return min(diff, SIZE - diff)


def prefix(left, right):
    return (BITS - (left ^ right).bit_length()) // 4


def network(n, shortcuts, rng):
    edges = [set() for _ in range(n)]

    def connect(left, right):
        if left != right:
            edges[left].add(right)
            edges[right].add(left)

    for node in range(n):
        connect(node, (node + 1) % n)
        for _ in range(shortcuts):
            connect(node, rng.randrange(n))
    return [tuple(sorted(neighbors)) for neighbors in edges]


def route_costs(graph):
    result = []
    for source in range(len(graph)):
        distances = bytearray([255]) * len(graph)
        distances[source] = 0
        queue = deque([source])
        while queue:
            node = queue.popleft()
            next_distance = distances[node] + 1
            for peer in graph[node]:
                if distances[peer] == 255:
                    distances[peer] = next_distance
                    queue.append(peer)
        result.append(distances)
    return result


class RoutingView:
    def __init__(self, ids, active, costs, leaf_side):
        self.ids = ids
        self.costs = costs
        self.leaf_side = leaf_side
        self.nodes = [node for node, up in enumerate(active) if up]
        self.buckets = defaultdict(list)
        for node in self.nodes:
            for level in range(1, 9):
                self.buckets[level, ids[node] >> (BITS - 4 * level)].append(node)
        self.tables = {}

    def table(self, node):
        if node in self.tables:
            return self.tables[node]
        sides = self.leaf_side
        index = bisect.bisect_left(self.nodes, node)
        lo = [(index - j) % len(self.nodes) for j in range(1, sides + 1)]
        after = index + (index < len(self.nodes) and self.nodes[index] == node)
        hi = [(after + j) % len(self.nodes) for j in range(sides)]
        left = [self.nodes[i] for i in lo]
        right = [self.nodes[i] for i in hi]
        rows = {}
        self_id = self.ids[node]
        for level in range(8):
            upper = self_id >> (BITS - 4 * level)
            own_digit = (self_id >> (BITS - 4 * (level + 1))) & 15
            for digit in range(16):
                if digit == own_digit:
                    continue
                targets = self.buckets.get((level + 1, (upper << 4) + digit))
                if not targets:
                    continue
                offset = (self_id + 7 * digit + level) % len(targets)
                sample = (targets[(offset + j) % len(targets)] for j in range(min(4, len(targets))))
                rows[level, digit] = min(sample, key=lambda peer: (self.costs[node][peer], peer))
        value = (left, right, rows)
        self.tables[node] = value
        return value

    def entries(self, node):
        left, right, rows = self.table(node)
        return left + right + list(rows.values())

    def candidates(self, node, key):
        ids = self.ids
        here = ids[node]
        left, right, rows = self.table(node)
        leaf_start, leaf_end = ids[left[-1]], ids[right[-1]]
        if (key - leaf_start) % SIZE <= (leaf_end - leaf_start) % SIZE:
            leaves = sorted(left + right + [node], key=lambda peer: (ring_distance(ids[peer], key), peer))
            return [peer for peer in leaves[:leaves.index(node)]]
        common = prefix(here, key)
        if common == 8:
            return []
        digit = (key >> (BITS - (common + 1) * 4)) & 15
        preferred = rows.get((common, digit))
        delta = ring_distance(here, key)
        all_known = set(left + right + list(rows.values()))
        viable = [peer for peer in all_known
                  if prefix(ids[peer], key) >= common and ring_distance(ids[peer], key) < delta]
        viable.sort(key=lambda peer: (-prefix(ids[peer], key), ring_distance(ids[peer], key), peer))
        return ([preferred] if preferred is not None else []) + [peer for peer in viable if peer != preferred]


def pastry(source, key, owner, active, view, cfg):
    path = [source]
    visited = {source}
    elapsed, messages = 0, 0
    while elapsed <= cfg["timeout_ms"]:
        here = path[-1]
        if here == owner:
            latency = elapsed + cfg["link_ms"] * view.costs[here][source]
            return (len(path) - 1, latency, messages + int(here != source)) if latency <= cfg["timeout_ms"] else None
        for peer in view.candidates(here, key):
            if peer in visited:
                continue
            messages += 1
            visited.add(peer)
            if not active[peer]:
                elapsed += cfg["dead_endpoint_timeout_ms"]
                if elapsed > cfg["timeout_ms"]:
                    return None
                continue
            elapsed += cfg["link_ms"] * view.costs[here][peer]
            path.append(peer)
            break
        else:
            return None
    return None


def ping_pong(source, owner, active, graph, cfg):
    if source == owner:
        return 0, 0, 0
    frontier = [(source, -1)]
    seen = bytearray(len(active))
    seen[source] = 1
    messages = 0
    for hop in range(1, cfg["ping_ttl"] + 1):
        next_frontier = []
        found = False
        for node, parent in frontier:
            peers = graph[node]
            messages += len(peers) - (parent >= 0)
            for peer in peers:
                if active[peer] and not seen[peer]:
                    seen[peer] = 1
                    next_frontier.append((peer, node))
                    found |= peer == owner
        if found:
            latency = 2 * hop * cfg["link_ms"]
            return (hop, latency, messages + hop) if latency <= cfg["timeout_ms"] else None
        if not next_frontier:
            break
        frontier = next_frontier
    return None


def outages(cfg, scenario, rng):
    if scenario == "stable":
        return []
    n = cfg["nodes"]
    count = round(n * cfg["offline_fraction"])
    pulse = cfg["pulse_s"]
    gradual = cfg["gradual_start_s"]
    selected = set(rng.sample(range(n), count))
    down, events = {}, []
    if scenario == "mass":
        return sorted((time, node, up) for node in selected
                      for time, up in [(pulse, False), (pulse + rng.uniform(
                          cfg["mass_min_downtime_s"], cfg["mass_max_downtime_s"]), True)])
    additions = [(gradual + (pulse - gradual) * j / max(count - 1, 1), node)
                 for j, node in enumerate(sorted(selected))]
    queue = [(time, 1, node) for time, node in additions]
    heapq.heapify(queue)
    rate = n / cfg["churn_mean_online_s"]
    heapq.heappush(queue, (rng.expovariate(rate), 2, -1))
    while queue:
        time, kind, node = heapq.heappop(queue)
        if time > cfg["duration_s"]:
            break
        if kind == 0:
            if down.get(node) == time:
                del down[node]
                events.append((time, node, True))
            continue
        if kind == 2:
            heapq.heappush(queue, (time + rng.expovariate(rate), 2, -1))
            node = rng.randrange(n)
            remaining = (sum(planned > time for planned, _ in additions)
                         if gradual - 4 * cfg["churn_mean_offline_s"] <= time <= pulse else 0)
            if node in selected or len(down) >= max(0, count - remaining):
                continue
        if node in down:
            continue
        if kind == 1:
            if len(down) == count:
                released = min((peer for peer in down if peer not in selected), key=down.__getitem__)
                del down[released]
                events.append((time, released, True))
            recovery = pulse + rng.uniform(cfg["mass_min_downtime_s"], cfg["mass_max_downtime_s"])
        else:
            recovery = time + rng.expovariate(1 / cfg["churn_mean_offline_s"])
        down[node] = recovery
        events.append((time, node, False))
        heapq.heappush(queue, (recovery, 0, node))
    return events


def owner_for(ids, key):
    right = bisect.bisect_left(ids, key) % len(ids)
    return min(((right - 1) % len(ids), right), key=lambda node: (ring_distance(ids[node], key), node))


def maintenance(old_view, active, graph):
    pastry_messages, base_messages = 0, 0
    for node, up in enumerate(active):
        if not up:
            continue
        entries = set(old_view.entries(node))
        pastry_messages += sum(1 + active[peer] + 2 * (not active[peer]) for peer in entries)
        base_messages += sum(1 + active[peer] for peer in graph[node])
    return pastry_messages, base_messages


def run(cfg, seed, scenario, writer, windows):
    n = cfg["nodes"]
    rng = random.Random(seed)
    ids = sorted(rng.sample(range(SIZE), n))
    graph = network(n, cfg["shortcut_attempts_per_node"], rng)
    costs = route_costs(graph)
    requests = sorted((rng.uniform(0, cfg["duration_s"]), rng.randrange(SIZE), rng.randrange(n))
                      for _ in range(cfg["lookups"]))
    events = deque(outages(cfg, scenario, random.Random(seed + 50000)))
    active = bytearray([1]) * n
    leaf_side = cfg["leaf_each_side"]
    view = RoutingView(ids, active, costs, leaf_side)
    refresh = cfg["maintenance_s"]
    window_s = cfg["window_s"]

    def apply_events(time):
        while events and events[0][0] <= time:
            _, node, up = events.popleft()
            active[node] = up

    for time, key, source in requests:
        while refresh <= time:
            apply_events(refresh)
            load = maintenance(view, active, graph)
            slot = int(refresh // window_s)
            for name, count in zip(("Pastry", "ping-pong"), load):
                windows[seed, scenario, name, slot][0] += count
            view = RoutingView(ids, active, costs, leaf_side)
            refresh += cfg["maintenance_s"]
        apply_events(time)
        while not active[source]:
            source = (source + 1) % n
        owner = owner_for(ids, key)
        slot = int(time // window_s)
        alive = sum(active)
        for name, result in (("Pastry", pastry(source, key, owner, active, view, cfg)),
                             ("ping-pong", ping_pong(source, owner, active, graph, cfg))):
            hops, latency, messages = result if result is not None else ("", "", "")
            writer.writerow((seed, scenario, name, round(time, 4), slot, alive,
                             int(result is not None), hops, latency, messages))
    if scenario == "stable":
        return (sum(len(view.entries(node)) for node in range(n)) / n,
                sum(len(peers) for peers in graph) / n)
    return None


def main():
    parser = argparse.ArgumentParser(description="Paired simulation of Pastry and unstructured ping-pong")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("result"))
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.quick:
        cfg.update(nodes=150, lookups=240, seeds=[83])
    args.out.mkdir(parents=True, exist_ok=True)
    states, windows = {}, defaultdict(lambda: [0])
    with (args.out / "lookups.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow("seed scenario algorithm time_s window active success hops latency_ms messages".split())
        for seed in cfg["seeds"]:
            for scenario in SCENARIOS:
                state = run(cfg, seed, scenario, writer, windows)
                if state:
                    states[str(seed)] = dict(zip(("Pastry", "ping-pong"), state))
                print(f"{seed} {scenario} complete", flush=True)
    with (args.out / "maintenance.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("seed", "scenario", "algorithm", "window", "messages"))
        for (seed, scenario, name, slot), values in sorted(windows.items()):
            writer.writerow((seed, scenario, name, slot, values[0]))
    (args.out / "states.json").write_text(json.dumps(states, indent=2) + "\n")


if __name__ == "__main__":
    main()
