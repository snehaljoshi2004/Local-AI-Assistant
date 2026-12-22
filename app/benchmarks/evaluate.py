"""Evaluate local models on answer quality, tool use, structured output and speed.

Every question in prompts/test_suite.json has an answer that is checked
automatically (no model grades another model). Results are saved to
results/eval_<date>_<time>.json; make charts with visualize_results.py.

    python app/benchmarks/evaluate.py                      # default models
    python app/benchmarks/evaluate.py --models llama3.2:3b --limit 3   # quick check
"""

import argparse
import json
import platform
import re
import statistics
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import List, Literal, Optional
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, ValidationError

# Folder of this script, so it works no matter where it is run from
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parent))  # to import from app/
import ollama_client as ollama
from agent import ToolBox, run_agent

DEFAULT_MODELS = ["qwen3.5:4b", "lfm3", "llama3.2:3b"]
DEFAULT_THINKING = ["qwen3.5:4b"]       # also tested with thinking on
# temperature 0 and a seed: the same answer every run, as far as the model allows.
# num_ctx: Ollama's default context window (4096 tokens) is too small for thinking,
# which can use thousands of tokens before the answer, so every model gets 8192.
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": ollama.CONTEXT_WINDOW}
MAX_TOKENS = 1024                        # per answer without thinking
MAX_TOKENS_THINKING = 6144               # thinking needs room before the answer
KNOWLEDGE_SUFFIX = "\nKeep it short. End with a final line in the form 'Answer: <your answer>'."


# ---------- schemas for the structured output test ----------

class Person(BaseModel):
    name: str
    age: int
    city: str
    job: str


class OrderItem(BaseModel):
    name: str = Field(description="item name in singular, e.g. notebook")
    quantity: int
    unit_price: float


class Order(BaseModel):
    order_id: int
    items: List[OrderItem]


class Event(BaseModel):
    title: str
    date: str = Field(description="YYYY-MM-DD")
    time: str = Field(description="24-hour HH:MM")
    location: str


class Review(BaseModel):
    sentiment: Literal["positive", "negative", "mixed"]
    pros: List[str]
    cons: List[str]


class Contact(BaseModel):
    name: str
    email: str
    phone: str = Field(description="the phone number from the text, with its country code, digits only")


class Member(BaseModel):
    name: str
    role: str
    years: int = Field(description="years of experience")


class Team(BaseModel):
    members: List[Member]


class Booking(BaseModel):
    name: str
    people: int
    date: str = Field(description="YYYY-MM-DD")
    time: str = Field(description="24-hour HH:MM")
    phone: Optional[str] = Field(description="null if the text gives no phone number")


SCHEMAS = {"person": Person, "order": Order, "event": Event, "review": Review, "contact": Contact,
           "team": Team, "booking": Booking}


# ---------- grading ----------

# a minus sign only counts at the start of a number, not inside dates like 2026-12-22
NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def numbers_in(text):
    found = []
    for match in NUMBER.findall(text):
        try:
            found.append(float(match.replace(",", "")))
        except ValueError:
            pass
    return found


def final_answer(text):
    """The text after the last 'Answer:' (and whether the model used that line).
    Without that line only the last line counts, so numbers in unfinished
    working (e.g. an answer cut off by the token limit) are not taken as the answer."""
    matches = re.findall(r"answer\s*[:：]\s*(.+)", text, flags=re.IGNORECASE)
    if matches:
        return matches[-1].replace("*", "").strip(), True
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return (lines[-1] if lines else ""), False


WARM_WORDS = ("warmer", "hotter")
COLD_WORDS = ("cooler", "colder")


def warmer_city_named(text, cities):
    """Which city does the answer say is warmer? Looks at the first sentence with
    warmer/hotter/cooler/colder and the city that word is about: the nearest one
    before it ("Mumbai is warmer"), else the first one after it ("warmer in Mumbai")."""
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        lower = sentence.lower()
        words = [(m.start(), m.group()) for m in re.finditer(r"warmer|hotter|cooler|colder", lower)]
        found = sorted((lower.find(c.lower()), c) for c in cities if c.lower() in lower)
        if not words or not found:
            continue
        position, word = words[0]
        before = [c for pos, c in found if pos < position]
        city = before[-1] if before else found[0][1]
        if word in WARM_WORDS:
            return city
        others = [c for c in cities if c != city]
        return others[0] if others else None
    return None


def has_words(text, values):
    return any(re.search(r"(?<!\w)" + re.escape(v) + r"(?!\w)", text, flags=re.IGNORECASE) for v in values)


def tool_output(tool_results, name, city=None):
    """The parsed result of the first successful call to a tool (for weather: for that city)."""
    for r in tool_results:
        if r["name"] == name and not r["is_error"]:
            try:
                data = json.loads(r["result"])
            except json.JSONDecodeError:
                continue
            if city is None or (isinstance(data, dict) and data.get("place", "").lower().startswith(city.lower())):
                return data
    return None


def mentions_time(text, hour, minute):
    """Does the text give this time, as 24-hour or 12-hour (e.g. 15:05 or 3:05)?"""
    return any(re.search(rf"(?<!\d)0?{h}[:.]{minute:02d}(?!\d)", text) for h in {hour, hour % 12 or 12})


def check_answer(spec, text, tool_results=()):
    """Is the answer right? spec comes from the test set."""
    kind = spec["type"]
    if kind == "number":
        tolerance = max(spec.get("tolerance", 0), 1e-9)
        return any(abs(n - spec["value"]) <= tolerance for n in numbers_in(text))
    if kind == "words":
        return has_words(text, spec["values"])
    if kind in ("tool_time", "tool_time_plus"):
        result = tool_output(tool_results, "get_current_time")
        if not result:
            return False
        now = datetime.fromisoformat(result["iso"]) + timedelta(minutes=spec.get("minutes", 0))
        # the clock may tick over while the model writes, so a minute either way counts
        return any(mentions_time(text, t.hour, t.minute) for t in (now - timedelta(minutes=1), now, now + timedelta(minutes=1)))
    if kind == "tool_date":
        result = tool_output(tool_results, "get_current_time")
        if not result:
            return False
        day = int(result["iso"][8:10])
        month = result["date"].split()[2]  # "Tuesday 22 December 2026"
        return (result["iso"][:10] in text
                or (re.search(rf"(?<!\d){day}(?!\d)", text) is not None
                    and month[:3].lower() in text.lower()))
    if kind == "tool_days_until":
        result = tool_output(tool_results, "get_current_time")
        if not result:
            return False
        days = (date.fromisoformat(spec["date"]) - date.fromisoformat(result["iso"][:10])).days
        # ignore clock times, or the hour in "10:40 AM" could pass for "10 days"
        return days in numbers_in(re.sub(r"\d{1,2}[:.]\d{2}", " ", text))
    if kind == "tool_temperature":
        result = tool_output(tool_results, "get_weather", spec.get("city"))
        return bool(result) and any(abs(n - result["temperature_c"]) <= 1 for n in numbers_in(text))
    if kind in ("tool_temperature_difference", "tool_warmer_city"):
        a, b = (tool_output(tool_results, "get_weather", c) for c in spec["cities"])
        if not a or not b:
            return False
        if kind == "tool_temperature_difference":
            difference = abs(a["temperature_c"] - b["temperature_c"])
            return any(abs(n - difference) <= 1 for n in numbers_in(text))
        warmer = spec["cities"][0] if a["temperature_c"] >= b["temperature_c"] else spec["cities"][1]
        return warmer_city_named(text, spec["cities"]) == warmer
    raise ValueError(f"Unknown answer type {kind}")


def satisfied(requirement, calls, tool_results):
    """Did one of the calls do what this requirement asks? (calls and results are in the same order)"""
    tool = requirement["tool"]
    for call, result in zip(calls, tool_results):
        if call["name"] != tool or result["is_error"]:
            continue
        args = call["arguments"]
        if tool == "calculate":
            # the arguments are right if the calculation gives the expected number
            try:
                value = float(json.loads(result["result"]))
            except (ValueError, TypeError):
                continue
            if abs(value - requirement["result"]) <= max(requirement.get("tolerance", 0), 1e-9):
                return True
        elif tool == "get_current_time":
            try:
                given = ZoneInfo(str(args.get("timezone", "")))
            except Exception:
                continue
            now = datetime.now()
            # any name for the same clock counts (e.g. Asia/Calcutta for Asia/Kolkata)
            if now.astimezone(given).utcoffset() == now.astimezone(ZoneInfo(requirement["timezone"])).utcoffset():
                return True
        elif tool == "get_weather":
            if requirement["city"].lower() in str(args.get("city", "")).lower():
                return True
    return False


def normalise(value, key=""):
    if isinstance(value, str):
        text = " ".join(value.casefold().split())
        if key == "phone":
            return re.sub(r"[^\d]", "", text)
        if key == "name" and text.endswith("s"):  # notebooks -> notebook
            text = text[:-1]
        return text
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value), 2)
    return value


def same(expected, got, key=""):
    """Does the model's JSON match? Only the listed fields are graded; None means it must be null."""
    if expected is None:
        return got is None
    if isinstance(expected, dict):
        return isinstance(got, dict) and all(same(v, got.get(k), k) for k, v in expected.items())
    if isinstance(expected, list):
        if not isinstance(got, list) or len(got) != len(expected):
            return False
        key_of = lambda d: normalise(d.get("name", ""), "name") if isinstance(d, dict) else normalise(d)
        return all(same(e, g) for e, g in zip(sorted(expected, key=key_of), sorted(got, key=key_of)))
    return normalise(expected, key) == normalise(got, key)


def parse_json(text):
    """The JSON object in a reply (models sometimes wrap it in ``` fences or text)."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


# ---------- running ----------

def ask(model, prompt, think, max_tokens, format=None):
    """One question, one answer. Returns (text, thinking, stats, error)."""
    stream = ollama.Stream(model, messages=[{"role": "user", "content": prompt}],
                           options={**OPTIONS, "num_predict": max_tokens}, think=think, format=format)
    text, thinking = "", ""
    try:
        for kind, value in stream.events():
            if kind == "text":
                text += value
            elif kind == "thinking":
                thinking += value
    except ollama.OllamaError as e:
        return text, thinking, None, str(e)
    return text, thinking, stream.stats, None


def run_knowledge(model, think, cases, max_tokens):
    records = []
    for case in cases:
        text, thinking, stats, error = ask(model, case["question"] + KNOWLEDGE_SUFFIX, think, max_tokens)
        answer, used_format = final_answer(text)
        correct = not error and check_answer(case["answer"], answer)
        records.append({"id": case["id"], "category": case["category"], "correct": correct,
                        "answer_line_used": used_format, "response": text, "thinking_chars": len(thinking),
                        "stats": stats, "error": error})
        print(f"    {case['id']} {'ok  ' if correct else 'FAIL'} {answer[:60]!r}")
    return records


def run_tools(model, think, cases, toolbox, max_tokens):
    records = []
    for case in cases:
        calls, results, text, stats, error = [], [], "", None, None
        try:
            for kind, value in run_agent(model, [{"role": "user", "content": case["question"]}], toolbox,
                                         options={**OPTIONS, "num_predict": max_tokens}, think=think):
                if kind == "tool_call":
                    calls.append(value)
                elif kind == "tool_result":
                    results.append(value)
                elif kind == "text":
                    text += value
                elif kind == "done":
                    stats = value
        except ollama.OllamaError as e:
            error = str(e)
        expected = case["expect"]
        if expected:
            right_tool = all(any(c["name"] == e["tool"] for c in calls) for e in expected)
            right_args = right_tool and all(satisfied(e, calls, results) for e in expected)
        else:  # no tool should be used
            right_tool = right_args = not calls
        right_answer = not error and ("answer" not in case or check_answer(case["answer"], text, results))
        records.append({"id": case["id"], "category": case["category"], "expected_calls": expected,
                        "calls": calls, "results": results, "response": text,
                        "right_tool": right_tool, "right_arguments": right_args, "right_answer": right_answer,
                        "success": right_tool and right_args and right_answer, "stats": stats, "error": error})
        print(f"    {case['id']} {'ok  ' if records[-1]['success'] else 'FAIL'} "
              f"tools={[c['name'] for c in calls]} answer={text.strip()[:50]!r}")
    return records


def run_structured(model, think, cases, max_tokens):
    records = []
    for case in cases:
        schema = SCHEMAS[case["schema"]]
        json_schema = schema.model_json_schema()
        prompt = ("Extract the information from the text below as a JSON object that follows this JSON schema:\n"
                  f"{json.dumps(json_schema)}\nReply with the JSON object only.\n\nText: {case['text']}")
        for mode in ("prompt only", "schema enforced"):
            text, _, stats, error = ask(model, prompt, think, max_tokens,
                                        format=json_schema if mode == "schema enforced" else None)
            data = parse_json(text)
            try:
                valid = data is not None and schema.model_validate(data) is not None
            except ValidationError:
                valid = False
            correct = valid and same(case["expected"], data)
            records.append({"id": case["id"], "mode": mode, "valid_json": data is not None,
                            "matches_schema": valid, "correct": correct, "response": text,
                            "stats": stats, "error": error})
            print(f"    {case['id']} {mode:15} {'ok  ' if correct else 'FAIL'} "
                  f"(json {'yes' if data is not None else 'no'}, schema {'yes' if valid else 'no'})")
    return records


def percent(records, key):
    return round(100 * sum(1 for r in records if r[key]) / len(records), 1) if records else None


def summarise(variant):
    knowledge, tools, structured = variant["knowledge"], variant["tools"], variant["structured"]
    timed = [r["stats"] for r in knowledge if r["stats"] and r["stats"]["tokens_per_second"]]
    summary = {
        "factual_accuracy": percent([r for r in knowledge if r["category"] == "factual"], "correct"),
        "reasoning_accuracy": percent([r for r in knowledge if r["category"] == "reasoning"], "correct"),
        "hard_reasoning_accuracy": percent([r for r in knowledge if r["category"] == "hard reasoning"], "correct"),
        "answer_line_followed": percent(knowledge, "answer_line_used"),
        "tool_success": percent(tools, "success"),
        "right_tool": percent(tools, "right_tool"),
        "right_arguments": percent(tools, "right_arguments"),
        "right_final_answer": percent(tools, "right_answer"),
        "tool_success_by_category": {c: percent([r for r in tools if r["category"] == c], "success")
                                     for c in sorted({r["category"] for r in tools})},
        "structured": {mode: {"valid_json": percent(rs, "valid_json"), "matches_schema": percent(rs, "matches_schema"),
                              "correct": percent(rs, "correct")}
                       for mode in ("prompt only", "schema enforced")
                       for rs in [[r for r in structured if r["mode"] == mode]] if rs},
        "ran_out_of_tokens": sum(1 for r in knowledge + structured
                                 if r["stats"] and r["stats"]["done_reason"] == "length"),
        "errors": sum(1 for r in knowledge + tools + structured if r["error"]),
    }
    if timed:
        summary["speed"] = {
            "median_tokens_per_second": round(statistics.median(s["tokens_per_second"] for s in timed), 1),
            "median_first_token_ms": round(statistics.median(s["time_to_first_token_ms"] for s in timed if s["time_to_first_token_ms"] is not None)),
            "median_seconds_per_answer": round(statistics.median(s["total_time_seconds"] for s in timed), 2),
            "median_tokens_per_answer": statistics.median(s["tokens_generated"] for s in timed),
            "answers_timed": len(timed),
        }
    return summary


def print_table(variants):
    columns = [("Setup", 24), ("Factual", 8), ("Reasoning", 10), ("Hard", 6), ("Tools", 6), ("JSON*", 6), ("tok/s", 6), ("s/answer", 8)]
    print("\n" + " ".join(name.ljust(width) for name, width in columns))
    for v in variants:
        s = v["summary"]
        speed = s.get("speed", {})
        row = [v["label"], s["factual_accuracy"], s["reasoning_accuracy"], s["hard_reasoning_accuracy"], s["tool_success"],
               s["structured"].get("schema enforced", {}).get("correct"),
               speed.get("median_tokens_per_second"), speed.get("median_seconds_per_answer")]
        print(" ".join(str(x if x is not None else "-").ljust(width) for x, (_, width) in zip(row, columns)))
    print("Accuracy in %. *JSON = structured output correct with the schema enforced.")


def main():
    parser = argparse.ArgumentParser(description="Evaluate local models on quality, tool use and speed.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--thinking", nargs="*", default=DEFAULT_THINKING,
                        help="models to test a second time with thinking on")
    parser.add_argument("--limit", type=int, help="only the first N questions of each part (quick check)")
    args = parser.parse_args()

    suite = json.loads((BASE_DIR / "prompts" / "test_suite.json").read_text(encoding="utf-8"))
    parts = {k: suite[k][:args.limit] if args.limit else suite[k] for k in ("knowledge", "tools", "structured")}

    try:
        installed = ollama.list_models()
    except ollama.OllamaError as e:
        print(e)
        return 1
    full = lambda m: m if ":" in m else m + ":latest"
    setups = []
    for model in args.models:
        if full(model) not in installed:
            print(f"Skipping {model}: not installed (ollama pull {model})")
            continue
        caps = ollama.model_capabilities(full(model))
        setups.append((full(model), False if "thinking" in caps else None, caps))
        if model in args.thinking and "thinking" in caps:
            setups.append((full(model), True, caps))
    if not setups:
        print("No models to test.")
        return 1

    started = datetime.now()
    output = {"started": started.isoformat(timespec="seconds"), "ollama_version": ollama.version(),
              "platform": platform.platform(), "python": platform.python_version(),
              "options": OPTIONS, "questions": {k: len(v) for k, v in parts.items()}, "variants": []}

    with ToolBox() as toolbox:
        for model, think, caps in setups:
            label = model.removesuffix(":latest") + (" + thinking" if think else "")
            max_tokens = MAX_TOKENS_THINKING if think else MAX_TOKENS
            print(f"\n=== {label} ===")
            for other in ollama.loaded_models():  # give this model the whole GPU
                try:
                    ollama.unload_model(other)
                except ollama.OllamaError:
                    pass
            load_seconds = ollama.load_model(model, {"num_ctx": OPTIONS["num_ctx"]})
            memory_mb, gpu_memory_mb = ollama.model_memory_mb(model)
            print(f"  loaded in {load_seconds} s, {memory_mb} MB ({gpu_memory_mb} MB on the GPU)")
            variant = {"label": label, "model": model, "think": think, "capabilities": caps,
                       "load_seconds": load_seconds, "memory_mb": memory_mb, "gpu_memory_mb": gpu_memory_mb}
            t0 = time.perf_counter()
            print("  knowledge and reasoning")
            variant["knowledge"] = run_knowledge(model, think, parts["knowledge"], max_tokens)
            print("  tool use")
            variant["tools"] = (run_tools(model, think, parts["tools"], toolbox, max_tokens)
                                if "tools" in caps else [])
            print("  structured output")
            variant["structured"] = run_structured(model, think, parts["structured"], max_tokens)
            variant["minutes"] = round((time.perf_counter() - t0) / 60, 1)
            variant["summary"] = summarise(variant)
            output["variants"].append(variant)

    results_dir = BASE_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    path = results_dir / f"eval_{started.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print_table(output["variants"])
    print(f"\nSaved: {path}")
    print("Charts: python app/benchmarks/visualize_results.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
