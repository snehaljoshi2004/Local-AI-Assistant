"""MCP server with three tools: a calculator, the current time and live weather.

Any MCP client can use it: the agent in this project (app/agent.py), Claude
Desktop, VS Code and others. It talks over stdio, so the client starts it:

    python app/mcp_server.py
"""

import ast
import math
import operator
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import requests
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

# WARNING: expected tool errors (e.g. division by zero) go back to the model, not to the log
mcp = MCPServer("local-ai-tools", log_level="WARNING")


# ---------- calculator ----------

_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_FUNCTIONS = {
    "sqrt": math.sqrt, "log": math.log, "log10": math.log10, "exp": math.exp,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "abs": abs, "round": round, "floor": math.floor, "ceil": math.ceil, "factorial": math.factorial,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}
MAX_EXPRESSION_LENGTH = 200
MAX_RESULT = 1e300   # larger numbers have hundreds of digits and break the JSON sent to the client


def _evaluate(node):
    """Work out a parsed expression. Only numbers, + - * / // % **, brackets and
    the functions above are allowed, so nothing else can ever run."""
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        # refuse powers whose result would be enormous (e.g. 9**9**9 would hang)
        if isinstance(node.op, ast.Pow) and right > 1 and abs(left) > 1 and right * math.log10(abs(left)) > 300:
            raise ToolError("That power is too large to calculate.")
        return _OPERATORS[type(node.op)](left, right)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCTIONS and not node.keywords):
        args = [_evaluate(a) for a in node.args]
        if node.func.id == "factorial" and args and args[0] > 1000:
            raise ToolError("factorial is limited to numbers up to 1000.")
        return _FUNCTIONS[node.func.id](*args)
    raise ToolError("Only numbers, + - * / // % ** ^, brackets, pi, e and "
                    f"these functions are allowed: {', '.join(_FUNCTIONS)}.")


@mcp.tool()
def calculate(expression: str) -> int | float:
    """Calculate a maths expression exactly, e.g. "25 * 4 + 10", "sqrt(2) / 3" or "2^10".
    Supports + - * / // % and ** or ^ for powers, brackets, pi, e and the
    functions sqrt, log, log10, exp, sin, cos, tan, abs, round, floor, ceil, factorial."""
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ToolError(f"The expression is longer than {MAX_EXPRESSION_LENGTH} characters.")
    cleaned = expression.replace("^", "**").replace("×", "*").replace("÷", "/").replace("−", "-")
    try:
        result = _evaluate(ast.parse(cleaned, mode="eval"))
    except SyntaxError:
        raise ToolError(f"Not a valid expression: {expression}") from None
    except ZeroDivisionError:
        raise ToolError("Division by zero.") from None
    except (OverflowError, ValueError, TypeError) as e:
        raise ToolError(f"Cannot calculate that: {e}") from None
    if isinstance(result, complex):
        raise ToolError("The result is not a real number.")
    if (isinstance(result, float) and not math.isfinite(result)) or abs(result) > MAX_RESULT:
        raise ToolError("The result is too large to show.")
    if isinstance(result, float):
        result = round(result, 10)       # avoid answers like 0.30000000000000004
        if result.is_integer() and abs(result) < 1e15:
            result = int(result)         # 2450 * 0.18 -> 441, not 441.0
    return result


# ---------- time ----------

@mcp.tool()
def get_current_time(timezone: str = "") -> dict:
    """Get the current date and time. Give an IANA timezone such as "Asia/Kolkata",
    "Europe/London" or "America/New_York", or leave it empty for this computer's time."""
    if timezone:
        try:
            now = datetime.now(ZoneInfo(timezone))
        except (ZoneInfoNotFoundError, ValueError):
            raise ToolError(f"Unknown timezone '{timezone}'. Use an IANA name such as Asia/Kolkata.") from None
    else:
        now = datetime.now().astimezone()
    return {
        "timezone": timezone or str(now.tzinfo),
        "date": now.strftime("%A %d %B %Y"),
        "time": now.strftime("%H:%M"),
        "iso": now.isoformat(timespec="seconds"),
    }


# ---------- weather ----------

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "depositing rime fog",
    51: "light drizzle", 53: "moderate drizzle", 55: "dense drizzle",
    56: "light freezing drizzle", 57: "dense freezing drizzle",
    61: "slight rain", 63: "moderate rain", 65: "heavy rain",
    66: "light freezing rain", 67: "heavy freezing rain",
    71: "slight snowfall", 73: "moderate snowfall", 75: "heavy snowfall", 77: "snow grains",
    80: "slight rain showers", 81: "moderate rain showers", 82: "violent rain showers",
    85: "slight snow showers", 86: "heavy snow showers",
    95: "thunderstorm", 96: "thunderstorm with slight hail", 99: "thunderstorm with heavy hail",
}


def _get_json(url, params):
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as e:
        raise ToolError(f"The weather service could not be reached: {e}") from None


@mcp.tool()
def get_weather(city: str) -> dict:
    """Get the current weather in a city, e.g. "Ahmedabad" or "Paris, France".
    Uses live data from Open-Meteo. Temperatures are in °C, wind in km/h."""
    if not city.strip():
        raise ToolError("Give the name of a city.")
    places = _get_json(GEOCODING_URL, {"name": city, "count": 1, "language": "en", "format": "json"})
    if not places.get("results"):
        raise ToolError(f"No place called '{city}' was found.")
    place = places["results"][0]
    weather = _get_json(FORECAST_URL, {
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
        "timezone": "auto",
    })
    now = weather.get("current", {})
    return {
        "place": ", ".join(p for p in (place.get("name"), place.get("admin1"), place.get("country")) if p),
        "conditions": WEATHER_CODES.get(now.get("weather_code"), "unknown"),
        "temperature_c": now.get("temperature_2m"),
        "feels_like_c": now.get("apparent_temperature"),
        "humidity_percent": now.get("relative_humidity_2m"),
        "wind_kmh": now.get("wind_speed_10m"),
        "local_time": now.get("time"),
    }


if __name__ == "__main__":
    mcp.run()  # stdio
