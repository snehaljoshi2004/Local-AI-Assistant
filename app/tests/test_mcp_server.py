"""The MCP tools, called directly as Python functions."""

import pytest
import requests
from mcp.server.mcpserver.exceptions import ToolError

import mcp_server
from mcp_server import calculate, get_current_time, get_weather


@pytest.mark.parametrize("expression, expected", [
    ("25 * 4 + 10", 110),
    ("2450 * 0.18", 441),          # a whole number comes back as int, not 441.0
    ("2^10", 1024),                # ^ means power
    ("2 ** 10", 1024),
    ("0.1 + 0.2", 0.3),            # rounded, not 0.30000000000000004
    ("10 / 4", 2.5),
    ("7 // 2", 3),
    ("7 % 3", 1),
    ("-5 + +3", -2),
    ("(3 + 4) * 5 - 2 ** 3", 27),
    ("sqrt(7921)", 89),
    ("factorial(10)", 3628800),
    ("round(pi * 2, 2)", 6.28),
    ("5 × 3 ÷ 2", 7.5),
    ("abs(-3) + floor(2.7) + ceil(2.1)", 8),
    ("2 ** -2000", 0),             # tiny, not "too large"
    ("10 ** 300", 10 ** 300),
])
def test_calculate(expression, expected):
    assert calculate(expression) == expected


def test_whole_results_are_ints():
    assert isinstance(calculate("2450 * 0.18"), int)
    assert isinstance(calculate("10 / 4"), float)


@pytest.mark.parametrize("expression", [
    "__import__('os').system('echo hacked')",   # the old eval() calculator ran this
    "open('secrets.txt')",
    "().__class__",
    "[1, 2, 3]",
    "'ab' * 3",
    "True + 1",
    "x + 1",
    "lambda: 1",
    "2 +",
    "1 / 0",
    "9 ** 9 ** 9",                               # would hang
    "factorial(5000)",
    "sqrt(-1)",
    "(-8) ** (1 / 3)",                           # complex result
    "1" * 201,                                   # too long
    "1e308 * 10",                                # infinity
    "factorial(1000) * factorial(1000)",         # 5,000+ digits broke the MCP client's JSON reader
    "10 ** 301",
])
def test_calculate_refuses(expression):
    with pytest.raises(ToolError):
        calculate(expression)


def test_time_in_a_timezone():
    result = get_current_time("Asia/Kolkata")
    assert result["timezone"] == "Asia/Kolkata"
    assert result["iso"].endswith("+05:30")
    assert len(result["time"]) == 5


def test_time_on_this_computer():
    assert get_current_time()["iso"]


def test_unknown_timezone():
    with pytest.raises(ToolError, match="Unknown timezone"):
        get_current_time("Mars/Olympus")


class FakeResponse:
    def __init__(self, data, status=200):
        self.data, self.status = data, status

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.HTTPError(str(self.status))

    def json(self):
        return self.data


def fake_weather_api(url, params, timeout):
    if "geocoding" in url:
        if params["name"] == "Nowhereville":
            return FakeResponse({"generationtime_ms": 0.1})
        return FakeResponse({"results": [{"name": "Ahmedabad", "admin1": "Gujarat", "country": "India",
                                          "latitude": 23.03, "longitude": 72.58}]})
    return FakeResponse({"current": {"time": "2026-12-22T11:30", "temperature_2m": 24.0,
                                     "apparent_temperature": 23.8, "relative_humidity_2m": 44,
                                     "weather_code": 3, "wind_speed_10m": 3.2}})


def test_weather(monkeypatch):
    monkeypatch.setattr(mcp_server.requests, "get", fake_weather_api)
    assert get_weather("Ahmedabad") == {
        "place": "Ahmedabad, Gujarat, India", "conditions": "overcast", "temperature_c": 24.0,
        "feels_like_c": 23.8, "humidity_percent": 44, "wind_kmh": 3.2, "local_time": "2026-12-22T11:30"}


def test_weather_unknown_place(monkeypatch):
    monkeypatch.setattr(mcp_server.requests, "get", fake_weather_api)
    with pytest.raises(ToolError, match="No place called"):
        get_weather("Nowhereville")


def test_weather_needs_a_city():
    with pytest.raises(ToolError, match="name of a city"):
        get_weather("  ")


def test_weather_service_down(monkeypatch):
    monkeypatch.setattr(mcp_server.requests, "get", lambda *a, **k: FakeResponse({}, 503))
    with pytest.raises(ToolError, match="could not be reached"):
        get_weather("Ahmedabad")
