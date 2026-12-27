"""In-process API & recommendation monitoring with real vs. simulated separation."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Any

import numpy as np

from src.session import normalize_traffic_source


@dataclass
class _TrafficBucket:
    request_count: int = 0
    error_count: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    endpoint_counts: dict[str, int] = field(default_factory=dict)
    rec_impressions: int = 0
    rec_clicks: int = 0
    recommended_movies: set[int] = field(default_factory=set)
    cache_hits: int = 0
    cache_misses: int = 0

    def snapshot(self, catalog_size: int) -> dict[str, Any]:
        if self.latencies_ms:
            arr = np.asarray(self.latencies_ms, dtype=float)
            avg_lat = float(np.mean(arr))
            p50_lat = float(np.percentile(arr, 50))
            p95_lat = float(np.percentile(arr, 95))
        else:
            avg_lat = p50_lat = p95_lat = 0.0

        coverage = (
            len(self.recommended_movies) / catalog_size if catalog_size > 0 else 0.0
        )
        ctr = (
            self.rec_clicks / self.rec_impressions
            if self.rec_impressions > 0
            else 0.0
        )
        total_cache = self.cache_hits + self.cache_misses
        cache_hit_rate = self.cache_hits / total_cache if total_cache > 0 else 0.0

        return {
            "request_count": self.request_count,
            "error_count": self.error_count,
            "avg_latency_ms": round(avg_lat, 3),
            "p50_latency_ms": round(p50_lat, 3),
            "p95_latency_ms": round(p95_lat, 3),
            "endpoint_counts": dict(self.endpoint_counts),
            "recommendation_impressions": self.rec_impressions,
            "recommendation_clicks": self.rec_clicks,
            "ctr": round(ctr, 4),
            "unique_recommended_movies": len(self.recommended_movies),
            "catalog_size": catalog_size,
            "coverage": round(coverage, 4),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_hit_rate": round(cache_hit_rate, 4),
        }


class MonitoringTracker:
    """Thread-safe tracker distinguishing ``real`` vs ``simulated`` traffic."""

    def __init__(self, catalog_size: int = 0) -> None:
        self.catalog_size = int(catalog_size)
        self._lock = threading.Lock()
        self._buckets: dict[str, _TrafficBucket] = {
            "real": _TrafficBucket(),
            "simulated": _TrafficBucket(),
        }

    def record_request(
        self,
        path: str,
        status_code: int,
        latency_ms: float,
        traffic_source: str = "real",
    ) -> None:
        source = normalize_traffic_source(traffic_source)
        with self._lock:
            b = self._buckets[source]
            b.request_count += 1
            if status_code >= 400:
                b.error_count += 1
            b.latencies_ms.append(float(latency_ms))
            # Keep bounded memory for long-running servers
            if len(b.latencies_ms) > 5000:
                b.latencies_ms = b.latencies_ms[-5000:]
            b.endpoint_counts[path] = b.endpoint_counts.get(path, 0) + 1

    def record_recommendation(
        self,
        movie_ids: list[int],
        cache_hit: bool = False,
        traffic_source: str = "real",
    ) -> None:
        source = normalize_traffic_source(traffic_source)
        with self._lock:
            b = self._buckets[source]
            b.rec_impressions += 1
            b.recommended_movies.update(int(mid) for mid in movie_ids)
            if cache_hit:
                b.cache_hits += 1
            else:
                b.cache_misses += 1

    def record_click(self, traffic_source: str = "real") -> None:
        source = normalize_traffic_source(traffic_source)
        with self._lock:
            self._buckets[source].rec_clicks += 1

    def summary(self) -> dict[str, Any]:
        with self._lock:
            real_snap = self._buckets["real"].snapshot(self.catalog_size)
            sim_snap = self._buckets["simulated"].snapshot(self.catalog_size)

            combined = _TrafficBucket(
                request_count=(
                    self._buckets["real"].request_count
                    + self._buckets["simulated"].request_count
                ),
                error_count=(
                    self._buckets["real"].error_count
                    + self._buckets["simulated"].error_count
                ),
                latencies_ms=(
                    self._buckets["real"].latencies_ms
                    + self._buckets["simulated"].latencies_ms
                ),
                endpoint_counts={
                    k: (
                        self._buckets["real"].endpoint_counts.get(k, 0)
                        + self._buckets["simulated"].endpoint_counts.get(k, 0)
                    )
                    for k in (
                        set(self._buckets["real"].endpoint_counts)
                        | set(self._buckets["simulated"].endpoint_counts)
                    )
                },
                rec_impressions=(
                    self._buckets["real"].rec_impressions
                    + self._buckets["simulated"].rec_impressions
                ),
                rec_clicks=(
                    self._buckets["real"].rec_clicks
                    + self._buckets["simulated"].rec_clicks
                ),
                recommended_movies=(
                    self._buckets["real"].recommended_movies
                    | self._buckets["simulated"].recommended_movies
                ),
                cache_hits=(
                    self._buckets["real"].cache_hits
                    + self._buckets["simulated"].cache_hits
                ),
                cache_misses=(
                    self._buckets["real"].cache_misses
                    + self._buckets["simulated"].cache_misses
                ),
            )
            return {
                "overall": combined.snapshot(self.catalog_size),
                "real": real_snap,
                "simulated": sim_snap,
            }
