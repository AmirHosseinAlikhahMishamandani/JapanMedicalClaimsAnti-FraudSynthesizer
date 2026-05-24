"""Prior-only provider-patient graph features.

The feature engine keeps a temporal bipartite graph of patient-provider claim
relationships. Features for claims on date ``t`` are computed from edges with
``claim_date < t`` and the graph is updated only after all same-day claims have
been scored.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from math import log1p

import numpy as np
import pandas as pd


GRAPH_FEATURE_COLUMNS = [
    "provider_degree_prior",
    "patient_degree_prior",
    "weighted_provider_degree_prior",
    "provider_pagerank_prior",
    "provider_betweenness_prior",
    "provider_clustering_projected_prior",
    "shared_patient_count_with_peer_providers_prior",
    "provider_community_id_prior",
    "community_density_prior",
    "suspicious_bridge_score_prior",
    "patient_provider_edge_age_days",
    "patient_provider_repeat_count_prior",
    "patient_provider_visit_count_prior",
    "patient_provider_continuity_score",
    "provider_patient_degree",
    "patient_provider_distance_proxy",
    "shared_patient_cluster_score",
    "provider_graph_degree",
    "provider_graph_betweenness",
    "provider_graph_clustering_coefficient",
    "provider_collusion_score",
    "provider_community_id",
]


@dataclass
class _GraphState:
    pair_counts: dict[tuple[str, str], int] = field(default_factory=dict)
    pair_points: dict[tuple[str, str], float] = field(default_factory=dict)
    pair_first_seen: dict[tuple[str, str], pd.Timestamp] = field(default_factory=dict)
    pair_last_seen: dict[tuple[str, str], pd.Timestamp] = field(default_factory=dict)
    patient_claim_counts: dict[str, int] = field(default_factory=dict)
    patient_providers: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    provider_patients: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    provider_claim_counts: dict[str, int] = field(default_factory=dict)
    projected_adjacency: dict[str, dict[str, int]] = field(default_factory=lambda: defaultdict(dict))

    def update_claim(self, patient_id: str, provider_id: str, claim_date: pd.Timestamp, points: float) -> None:
        pair = (patient_id, provider_id)
        if provider_id not in self.patient_providers[patient_id]:
            for peer in self.patient_providers[patient_id]:
                if peer == provider_id:
                    continue
                self.projected_adjacency[provider_id][peer] = self.projected_adjacency[provider_id].get(peer, 0) + 1
                self.projected_adjacency[peer][provider_id] = self.projected_adjacency[peer].get(provider_id, 0) + 1
        if pair not in self.pair_first_seen:
            self.pair_first_seen[pair] = claim_date
        self.pair_last_seen[pair] = claim_date
        self.pair_counts[pair] = self.pair_counts.get(pair, 0) + 1
        self.pair_points[pair] = self.pair_points.get(pair, 0.0) + float(points)
        self.patient_claim_counts[patient_id] = self.patient_claim_counts.get(patient_id, 0) + 1
        self.provider_claim_counts[provider_id] = self.provider_claim_counts.get(provider_id, 0) + 1
        self.patient_providers[patient_id].add(provider_id)
        self.provider_patients[provider_id].add(patient_id)
        self.projected_adjacency.setdefault(provider_id, {})


def add_prior_graph_features(df: pd.DataFrame, edges: pd.DataFrame | None = None) -> pd.DataFrame:
    out = df.copy()
    if out.empty:
        for column in GRAPH_FEATURE_COLUMNS:
            out[column] = 0.0
        return out

    feature_values = {column: np.zeros(len(out), dtype=float) for column in GRAPH_FEATURE_COLUMNS}
    row_position = pd.Series(np.arange(len(out)), index=out.index)
    distance_by_pair = _distance_by_pair(edges)
    work = out.copy()
    work["_claim_date_ts"] = pd.to_datetime(work["claim_date"], errors="coerce")
    work = work.sort_values(["_claim_date_ts", "claim_id"]).copy()

    state = _GraphState()
    prior_claim_count = 0
    for _, same_day in work.groupby(work["_claim_date_ts"].dt.date, sort=True, dropna=False):
        updates: list[tuple[str, str, pd.Timestamp, float]] = []
        for idx, row in same_day.iterrows():
            pos = int(row_position.loc[idx])
            claim_date = pd.Timestamp(row["_claim_date_ts"])
            patient_id = str(row["patient_id"])
            provider_id = str(row["provider_id"])
            pair = (patient_id, provider_id)
            repeat_count = int(state.pair_counts.get(pair, 0))
            patient_degree = int(len(state.patient_providers.get(patient_id, set())))
            provider_degree = int(len(state.provider_patients.get(provider_id, set())))
            weighted_degree = int(state.provider_claim_counts.get(provider_id, 0))
            patient_prior_claims = int(state.patient_claim_counts.get(patient_id, 0))
            first_seen = state.pair_first_seen.get(pair)
            edge_age = 0 if first_seen is None or pd.isna(claim_date) else max(int((claim_date - first_seen).days), 0)
            provider_neighbors = state.projected_adjacency.get(provider_id, {})
            shared_max = max(provider_neighbors.values(), default=0)
            projected_degree = len(provider_neighbors)
            pagerank = float((weighted_degree + provider_degree) / max(prior_claim_count + 1, 1))
            betweenness = float(log1p(shared_max) * log1p(projected_degree))
            clustering = float(min(shared_max / max(weighted_degree, 1), 1.0)) if weighted_degree else 0.0
            community = float(projected_degree) if provider_degree else -1.0
            density = float(projected_degree / max(projected_degree + provider_degree, 1))
            bridge = float(betweenness * (1.0 - clustering) * log1p(shared_max + provider_degree))
            distance = float(distance_by_pair.get(f"{patient_id}|{provider_id}", 0.0))

            values = {
                "provider_degree_prior": provider_degree,
                "patient_degree_prior": patient_degree,
                "weighted_provider_degree_prior": weighted_degree,
                "provider_pagerank_prior": pagerank,
                "provider_betweenness_prior": betweenness,
                "provider_clustering_projected_prior": clustering,
                "shared_patient_count_with_peer_providers_prior": int(shared_max),
                "provider_community_id_prior": community,
                "community_density_prior": density,
                "suspicious_bridge_score_prior": bridge,
                "patient_provider_edge_age_days": edge_age,
                "patient_provider_repeat_count_prior": repeat_count,
                "patient_provider_visit_count_prior": repeat_count,
                "patient_provider_continuity_score": repeat_count / patient_prior_claims if patient_prior_claims else 0.0,
                "provider_patient_degree": provider_degree,
                "patient_provider_distance_proxy": distance,
                "shared_patient_cluster_score": shared_max / max(provider_degree, 1),
                "provider_graph_degree": provider_degree,
                "provider_graph_betweenness": betweenness,
                "provider_graph_clustering_coefficient": clustering,
                "provider_collusion_score": bridge,
                "provider_community_id": community,
            }
            for column, value in values.items():
                feature_values[column][pos] = value
            updates.append((patient_id, provider_id, claim_date, float(row.get("claim_total_points", 0.0) or 0.0)))

        for patient_id, provider_id, claim_date, points in updates:
            state.update_claim(patient_id, provider_id, claim_date, points)
        prior_claim_count += len(updates)

    for column, values in feature_values.items():
        out[column] = values
    return out


def _distance_by_pair(edges: pd.DataFrame | None) -> dict[str, float]:
    if edges is None or edges.empty or not {"patient_id", "provider_id"}.issubset(edges.columns):
        return {}
    edge = edges.copy()
    edge["key"] = edge["patient_id"].astype(str) + "|" + edge["provider_id"].astype(str)
    if "distance_proxy" not in edge.columns:
        edge["distance_proxy"] = 0.0
    return pd.to_numeric(edge.set_index("key")["distance_proxy"], errors="coerce").fillna(0.0).to_dict()


def _provider_projection_metrics(adjacency: dict[str, dict[str, int]]) -> dict[str, dict[str, float]]:
    nodes = sorted(adjacency)
    if not nodes:
        return {}
    components = _connected_components(adjacency, nodes)
    component_by_node = {node: idx for idx, component in enumerate(components) for node in component}
    density_by_component = {
        idx: _component_density(adjacency, component)
        for idx, component in enumerate(components)
    }
    pagerank = _pagerank(adjacency, nodes)
    betweenness = _betweenness(adjacency, nodes)
    clustering = {node: _clustering(adjacency, node) for node in nodes}
    return {
        node: {
            "pagerank": pagerank.get(node, 0.0),
            "betweenness": betweenness.get(node, 0.0),
            "clustering": clustering.get(node, 0.0),
            "community": component_by_node.get(node, -1),
            "community_density": density_by_component.get(component_by_node.get(node, -1), 0.0),
        }
        for node in nodes
    }


def _connected_components(adjacency: dict[str, dict[str, int]], nodes: list[str]) -> list[list[str]]:
    seen: set[str] = set()
    components: list[list[str]] = []
    for node in nodes:
        if node in seen:
            continue
        queue = deque([node])
        seen.add(node)
        component: list[str] = []
        while queue:
            current = queue.popleft()
            component.append(current)
            for neighbor in adjacency.get(current, {}):
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        components.append(sorted(component))
    return sorted(components, key=lambda c: (c[0], len(c)))


def _component_density(adjacency: dict[str, dict[str, int]], component: list[str]) -> float:
    n = len(component)
    if n <= 1:
        return 0.0
    component_set = set(component)
    edge_count = sum(1 for node in component for neighbor in adjacency.get(node, {}) if neighbor in component_set) / 2
    return float(edge_count / (n * (n - 1) / 2))


def _pagerank(adjacency: dict[str, dict[str, int]], nodes: list[str], damping: float = 0.85, iterations: int = 30) -> dict[str, float]:
    n = len(nodes)
    if n == 0:
        return {}
    rank = {node: 1.0 / n for node in nodes}
    node_set = set(nodes)
    for _ in range(iterations):
        new_rank = {node: (1.0 - damping) / n for node in nodes}
        dangling = sum(rank[node] for node in nodes if not adjacency.get(node))
        for node in nodes:
            new_rank[node] += damping * dangling / n
            neighbors = {neighbor: weight for neighbor, weight in adjacency.get(node, {}).items() if neighbor in node_set}
            total_weight = float(sum(neighbors.values()))
            if total_weight <= 0:
                continue
            contribution = damping * rank[node]
            for neighbor, weight in neighbors.items():
                new_rank[neighbor] += contribution * float(weight) / total_weight
        rank = new_rank
    return rank


def _betweenness(adjacency: dict[str, dict[str, int]], nodes: list[str]) -> dict[str, float]:
    if len(nodes) <= 2:
        return {node: 0.0 for node in nodes}
    pivots = nodes if len(nodes) <= 120 else nodes[:: max(1, len(nodes) // 120)]
    bet = {node: 0.0 for node in nodes}
    for source in pivots:
        stack: list[str] = []
        predecessors = {node: [] for node in nodes}
        sigma = dict.fromkeys(nodes, 0.0)
        sigma[source] = 1.0
        distance = dict.fromkeys(nodes, -1)
        distance[source] = 0
        queue = deque([source])
        while queue:
            vertex = queue.popleft()
            stack.append(vertex)
            for neighbor in adjacency.get(vertex, {}):
                if neighbor not in distance:
                    continue
                if distance[neighbor] < 0:
                    queue.append(neighbor)
                    distance[neighbor] = distance[vertex] + 1
                if distance[neighbor] == distance[vertex] + 1:
                    sigma[neighbor] += sigma[vertex]
                    predecessors[neighbor].append(vertex)
        delta = dict.fromkeys(nodes, 0.0)
        while stack:
            vertex = stack.pop()
            for pred in predecessors[vertex]:
                if sigma[vertex]:
                    delta[pred] += (sigma[pred] / sigma[vertex]) * (1.0 + delta[vertex])
            if vertex != source:
                bet[vertex] += delta[vertex]
    scale = 1.0 / max((len(nodes) - 1) * (len(nodes) - 2), 1)
    if len(pivots) < len(nodes):
        scale *= len(nodes) / max(len(pivots), 1)
    return {node: float(value * scale) for node, value in bet.items()}


def _clustering(adjacency: dict[str, dict[str, int]], node: str) -> float:
    neighbors = set(adjacency.get(node, {}))
    degree = len(neighbors)
    if degree < 2:
        return 0.0
    links = 0
    for neighbor in neighbors:
        links += len(neighbors.intersection(adjacency.get(neighbor, {})))
    return float((links / 2) / (degree * (degree - 1) / 2))


__all__ = ["GRAPH_FEATURE_COLUMNS", "add_prior_graph_features"]
