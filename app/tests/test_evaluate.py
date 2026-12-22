"""The evaluation's grading, and the test set it uses."""

import json
from datetime import date

import pytest

import evaluate as ev

SUITE = json.loads((ev.BASE_DIR / "prompts" / "test_suite.json").read_text(encoding="utf-8"))


def weather(place, temperature):
    return {"name": "get_weather", "is_error": False, "result": json.dumps({"place": place, "temperature_c": temperature})}


def clock(iso, hhmm):
    return {"name": "get_current_time", "is_error": False,
            "result": json.dumps({"iso": iso, "time": hhmm, "date": "Tuesday 22 December 2026"})}


@pytest.mark.parametrize("text, numbers", [
    ("1,048,576 and 0.05", [1048576, 0.05]),
    ("It is -5 degrees", [-5]),
    ("2026-12-22", [2026, 12, 22]),       # not -12 and -22
    ("v2 is 7", [7]),
])
def test_numbers_in(text, numbers):
    assert ev.numbers_in(text) == numbers


@pytest.mark.parametrize("text, answer, used_line", [
    ("Working...\n**Answer:** 1,048,576", "1,048,576", True),
    ("answer: Saturday", "Saturday", True),
    ("31 + 30 + 31 = 92\nBut wait, I first thought 30. Actually,", "But wait, I first thought 30. Actually,", False),
    ("", "", False),
])
def test_final_answer(text, answer, used_line):
    assert ev.final_answer(text) == (answer, used_line)


def test_unfinished_working_gets_no_credit():
    # lfm3 ran out of tokens mid-check; 92 appeared only in its working
    text, _ = ev.final_answer("Sum = 31 + 30 + 31 = 92 days.\n\nLet's double-check: From 1 March to 1 April is 31 days? Actually,")
    assert not ev.check_answer({"type": "number", "value": 92}, text)


@pytest.mark.parametrize("spec, text, results, expected", [
    ({"type": "number", "value": 574, "tolerance": 0.01}, "17.5% of 3,280 is 574.", [], True),
    ({"type": "number", "value": 574, "tolerance": 0.01}, "It is 57,400.", [], False),
    ({"type": "words", "values": ["Leonardo", "da Vinci"]}, "Painted by Leonardo da Vinci.", [], True),
    ({"type": "words", "values": ["Na"]}, "Sodium is Nat", [], False),
    ({"type": "tool_time"}, "It is 3:09 PM in Tokyo.", [clock("2026-12-22T15:09:00+09:00", "15:09")], True),
    ({"type": "tool_time"}, "It is 15:19.", [clock("2026-12-22T15:09:00+09:00", "15:09")], False),
    ({"type": "tool_time_plus", "minutes": 90}, "It will be 17:19.", [clock("2026-12-22T15:49:09+09:00", "15:49")], True),
    ({"type": "tool_time_plus", "minutes": 90}, "It will be 17:09.", [clock("2026-12-22T15:49:09+09:00", "15:49")], False),
    ({"type": "tool_time_plus", "minutes": 90}, "It will be 00:20.", [clock("2026-12-22T22:50:00+09:00", "22:50")], True),
    ({"type": "tool_date"}, "Today in Tokyo is Tuesday, December 22, 2026.", [clock("2026-12-22T15:09:00+09:00", "15:09")], True),
    ({"type": "tool_days_until", "date": "2027-01-01"}, "22 December 2026; 10 days left.", [clock("2026-12-22T02:00:00-05:00", "02:00")], True),
    ({"type": "tool_days_until", "date": "2027-01-01"}, "There are 392 days left.", [clock("2026-12-22T02:00:00-05:00", "02:00")], False),
    ({"type": "tool_days_until", "date": "2027-01-01"}, "It is 10:40 AM on 22 December; 9 days left.",  # the hour is not a day count
     [clock("2026-12-22T10:40:00-05:00", "10:40")], False),
    ({"type": "tool_temperature", "city": "Paris"}, "It is 8°C.", [weather("Paris, France", 8.1)], True),
    ({"type": "tool_temperature", "city": "Paris"}, "It is 8°C.", [], False),        # no tool result, no credit
    ({"type": "tool_temperature_difference", "cities": ["Mumbai", "Shimla"]}, "About 17 degrees warmer.",
     [weather("Mumbai, India", 30.7), weather("Shimla, India", 13.6)], True),
    ({"type": "tool_temperature_difference", "cities": ["Mumbai", "Shimla"]}, "About 17 degrees warmer.",
     [weather("Mumbai, India", 30.7)], False),                                        # one city never looked up
    ({"type": "tool_warmer_city", "cities": ["Paris", "Mumbai"]},                    # real answer, Paris listed first
     "- **Paris, France**: 8.0°C\n- **Mumbai, India**: 30.6°C\n\n**Mumbai is much warmer right now**",
     [weather("Paris, France", 8.0), weather("Mumbai, India", 30.6)], True),
    ({"type": "tool_warmer_city", "cities": ["Paris", "Mumbai"]}, "Mumbai is cooler than Paris.",
     [weather("Paris, France", 8.0), weather("Mumbai, India", 30.6)], False),
])
def test_check_answer(spec, text, results, expected):
    assert ev.check_answer(spec, text, results) is expected


@pytest.mark.parametrize("text, warmer", [
    ("- **Paris**: 8.0°C\n- **Mumbai**: 30.6°C\n\n**Mumbai is much warmer right now**", "Mumbai"),  # real answer
    ("It is warmer in Mumbai right now.", "Mumbai"),
    ("Paris is currently cooler than Mumbai.", "Mumbai"),
    ("Paris is warmer than Mumbai.", "Paris"),
    ("It is warmer in Paris than in Mumbai.", "Paris"),
    ("Mumbai is colder than Paris.", "Paris"),
    ("Paris: 8°C. Mumbai: 30°C.", None),
])
def test_warmer_city_named(text, warmer):
    assert ev.warmer_city_named(text, ["Paris", "Mumbai"]) == warmer


def test_satisfied():
    calc = [{"name": "calculate", "arguments": {}}]
    assert ev.satisfied({"tool": "calculate", "result": 72864, "tolerance": 1}, calc,
                        [{"name": "calculate", "is_error": False, "result": "72863.879"}])
    assert not ev.satisfied({"tool": "calculate", "result": 574}, calc,
                            [{"name": "calculate", "is_error": False, "result": "57400"}])
    tz = [{"name": "get_current_time", "arguments": {"timezone": "Japan"}}]
    assert ev.satisfied({"tool": "get_current_time", "timezone": "Asia/Tokyo"}, tz, [clock("x", "y")])  # same clock
    city = [{"name": "get_weather", "arguments": {"city": "Ahmedabad"}}]
    assert not ev.satisfied({"tool": "get_weather", "city": "Mumbai"}, city, [weather("Ahmedabad, India", 25)])


@pytest.mark.parametrize("expected, got, match", [
    ({"items": [{"name": "notebook", "quantity": 3}, {"name": "pen", "quantity": 2}]},
     {"items": [{"name": "Pens", "quantity": 2}, {"name": "notebooks", "quantity": 3}]}, True),
    ({"phone": "+919876543210"}, {"phone": "+91 98765 43210"}, True),
    ({"phone": "+919876543210"}, {"phone": "+911234567890"}, False),
    ({"phone": None}, {"phone": None}, True),
    ({"phone": None}, {"phone": "+911234567890"}, False),                 # an invented value
    ({"date": "2027-03-14"}, {"title": "anything", "date": "2027-03-14"}, True),  # unlisted fields not graded
    ({"age": 29}, {"age": 29.0}, True),
    ({"members": [{"name": "A"}]}, {"members": []}, False),
])
def test_same(expected, got, match):
    assert ev.same(expected, got) is match


def test_parse_json():
    assert ev.parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert ev.parse_json("Sure! Here: name is someone.") is None
    assert ev.parse_json('{"a": ') is None


# ---------- the test set itself ----------

ALL = SUITE["knowledge"] + SUITE["tools"] + SUITE["structured"]
ANSWER_TYPES = {"number", "words", "tool_time", "tool_time_plus", "tool_date", "tool_days_until",
                "tool_temperature", "tool_temperature_difference", "tool_warmer_city"}


def test_counts_match_the_readme():
    assert (len(SUITE["knowledge"]), len(SUITE["tools"]), len(SUITE["structured"])) == (30, 21, 8)


def test_ids_are_unique():
    ids = [case["id"] for case in ALL]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("case", SUITE["knowledge"] + [c for c in SUITE["tools"] if "answer" in c],
                         ids=lambda c: c["id"])
def test_answer_types_are_known(case):
    assert case["answer"]["type"] in ANSWER_TYPES


@pytest.mark.parametrize("case", SUITE["tools"], ids=lambda c: c["id"])
def test_tool_expectations_name_real_tools(case, toolbox):
    assert all(e["tool"] in toolbox.names for e in case["expect"])


@pytest.mark.parametrize("case", SUITE["structured"], ids=lambda c: c["id"])
def test_expected_json_fits_its_schema(case):
    schema = ev.SCHEMAS[case["schema"]]
    # fill fields the test does not grade, then the expected answer must be valid
    filler = {"title": "x", "pros": [], "cons": [], "email": "x", "phone": None, "role": "x", "years": 0}
    data = {**{k: v for k, v in filler.items() if k in schema.model_fields}, **case["expected"]}
    schema.model_validate(data)


def test_answer_keys_recomputed():
    by_id = {c["id"]: c for c in ALL}
    value = lambda i: by_id[i]["answer"]["value"]
    assert value("h01") == min(54 * packs + 10 * (20 - 6 * packs) for packs in range(4))
    assert value("h03") == abs(30 * 3 + 0.5 * 15 - 6 * 15)
    assert value("h07") == (date(2027, 6, 1) - date(2027, 3, 1)).days
    assert value("r01") == (13 * 60 + 15) - (9 * 60 + 40)
    assert value("r10") == "strawberry".count("r")
    assert by_id["m03"]["answer"]["value"] == round(64999 * 1.18 * 0.95)
    assert by_id["t03"]["expect"][0]["result"] == 1234 * 5678 - 9876
