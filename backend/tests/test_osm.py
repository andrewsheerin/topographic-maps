"""Overpass transport (F-24/F-26 regressions) and the combined-query parsing:
one request serves roads, water, buildings and parks, split by tags. No
network calls — requests.post is monkeypatched."""

import pytest
import requests
from shapely.geometry import box

import constants
from core import osm
from core.osm import OsmRequest, build_query, parse_elements, parse_height_m


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_connection_error_fails_fast_to_next_endpoint(monkeypatch):
    calls = []

    def fake_post(endpoint, **kwargs):
        calls.append(endpoint)
        if endpoint == constants.OVERPASS_ENDPOINTS[0]:
            raise requests.exceptions.ConnectionError("getaddrinfo failed")
        return _FakeResponse({"elements": []})

    monkeypatch.setattr(osm.requests, "post", fake_post)
    monkeypatch.setattr(osm.time, "sleep", lambda s: pytest.fail("slept"))
    assert osm._post_overpass("q") == {"elements": []}
    assert calls == [constants.OVERPASS_ENDPOINTS[0], constants.OVERPASS_ENDPOINTS[1]]


def test_http_errors_still_retry_with_backoff(monkeypatch):
    calls, sleeps = [], []

    def fake_post(endpoint, **kwargs):
        calls.append(endpoint)
        raise requests.exceptions.HTTPError("504 Gateway Timeout")

    monkeypatch.setattr(osm.requests, "post", fake_post)
    monkeypatch.setattr(osm.time, "sleep", sleeps.append)
    with pytest.raises(RuntimeError) as exc:
        osm._post_overpass("q", max_retries=3)
    assert len(calls) == 3 * len(constants.OVERPASS_ENDPOINTS)
    assert sleeps == [1, 2] * len(constants.OVERPASS_ENDPOINTS)
    for ep in constants.OVERPASS_ENDPOINTS:  # every endpoint's failure reported
        assert ep in str(exc.value)


def test_rate_limit_honours_retry_after(monkeypatch):
    sleeps = []

    class _Resp:
        status_code = 429
        headers = {"Retry-After": "30"}

    def fake_post(endpoint, **kwargs):
        err = requests.exceptions.HTTPError("429")
        err.response = _Resp()
        raise err

    monkeypatch.setattr(osm.requests, "post", fake_post)
    monkeypatch.setattr(osm.time, "sleep", sleeps.append)
    with pytest.raises(RuntimeError):
        osm._post_overpass("q", max_retries=2)
    assert all(s >= 30 for s in sleeps)


def test_user_agent_is_identifying(monkeypatch):
    seen = {}

    def fake_post(endpoint, **kwargs):
        seen.update(kwargs.get("headers", {}))
        return _FakeResponse({"elements": []})

    monkeypatch.setattr(osm.requests, "post", fake_post)
    osm._post_overpass("q")
    assert seen["User-Agent"] == constants.OVERPASS_USER_AGENT
    assert "python-requests" not in seen["User-Agent"]


def test_build_query_contains_only_requested_layers():
    area = box(-71.36, 41.45, -71.28, 41.52)
    q = build_query(
        area, OsmRequest(road_classes=("primary", "residential"), buildings=True)
    )
    assert '["highway"~"^(primary|residential)$"]' in q
    assert '["building"]' in q
    assert "waterway" not in q and "natural" not in q and "leisure" not in q
    assert "out geom" in q
    q2 = build_query(area, OsmRequest(lakes=True, streams=True, parks=True))
    assert '["waterway"~"^(river|stream|brook)$"]["name"]' in q2
    assert 'relation["natural"="water"]' in q2
    # F-55: untagged water and landuse=reservoir, as ways and relations.
    assert 'way["natural"="water"][!"water"]' in q2
    assert 'relation["natural"="water"][!"water"]' in q2
    assert 'relation["landuse"~"^(reservoir)$"]' in q2
    assert '["leisure"~"^(' in q2
    q3 = build_query(area, OsmRequest(streams=True, named_streams_only=False))
    assert '["name"]' not in q3


def _way(tags, pts):
    return {
        "type": "way",
        "tags": tags,
        "geometry": [{"lon": x, "lat": y} for x, y in pts],
    }


SQ = [(0.0, 0.0), (0.001, 0.0), (0.001, 0.001), (0.0, 0.001), (0.0, 0.0)]


def test_parse_elements_splits_layers_by_tags():
    elements = [
        _way({"highway": "primary"}, [(0, 0), (1, 1)]),
        _way({"highway": "footway"}, [(0, 0), (1, 1)]),  # not requested
        _way({"waterway": "stream", "name": "Brook"}, [(0, 0), (1, 1)]),
        _way({"natural": "water", "water": "lake"}, SQ),
        _way({"natural": "water", "name": "Easton Pond"}, SQ),  # untagged (F-55)
        _way({"landuse": "reservoir"}, SQ),  # older reservoir tagging (F-55)
        _way({"natural": "water", "water": "river"}, SQ),  # flowing: excluded
        _way({"building": "yes", "height": "12.5"}, SQ),
        _way({"building": "house", "building:levels": "2"}, SQ),
        _way({"building": "no"}, SQ),
        _way({"leisure": "park"}, SQ),
        _way({"landuse": "retail"}, SQ),
    ]
    want = OsmRequest(
        road_classes=("primary",), lakes=True, streams=True, buildings=True, parks=True
    )
    out = parse_elements(elements, want)
    assert [c for c, _ in out.roads] == ["primary"]
    assert [c for c, _ in out.streams] == ["stream"]
    assert len(out.lakes) == 3
    assert len(out.buildings) == 2
    assert [(b.height_m, b.height_source) for b in out.buildings] == [
        (12.5, "height"),
        (2 * constants.BUILDING_LEVEL_HEIGHT_M, "levels"),
    ]
    assert len(out.parks) == 1


def test_parse_height_m_rules():
    assert parse_height_m({"height": "10 m"}) == (10.0, "height")
    assert parse_height_m({"height": "40 ft"}) == pytest.approx((12.192, "height")) or (
        parse_height_m({"height": "40 ft"})[0]
        == pytest.approx(40 * constants.FEET_TO_M)
    )
    assert parse_height_m({"building:levels": "3"}) == (
        3 * constants.BUILDING_LEVEL_HEIGHT_M,
        "levels",
    )
    assert parse_height_m({}) == (constants.BUILDING_DEFAULT_HEIGHT_M, "default")
    assert parse_height_m({"height": "tall"}) == (
        constants.BUILDING_DEFAULT_HEIGHT_M,
        "default",
    )
