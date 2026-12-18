#!/usr/bin/env python3
"""Run the NELL ontology relationship experiment (23 conditions, C0-C22).

The extracted class-chain CSV defines the evaluation units and their gold
properties. The extracted subproperty-chain CSV defines all complete reference
property sequences. The OWL file supplies descriptions, the full retrieval
catalog, direct class/property links, and checks against stale extraction files.

C0-C5: class context; C6-C15: fixed property context and hierarchy cues;
C16-C19: sequential generation; C20: oracle; C21: mismatched context;
C22: unrestricted class-pair selection. Prompts and evaluation logic retain
the original experimental protocol. Billable switches below are enabled in
this configuration; --dry-run disables all new API calls. Concurrent requests
use up to 50 workers by default; dependent chain steps remain sequential.

Python >= 3.10; pip install rdflib openai pydantic pandas numpy
Run with --dry-run before enabling --run-all. See --help for path overrides.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import sqlite3
import time
from collections import Counter, defaultdict, deque, ChainMap
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from threading import Lock, local
from functools import lru_cache
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
import math

from rdflib import Graph, URIRef, Literal as RDFLiteral
from rdflib.namespace import OWL, RDF, RDFS, XSD

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

# User configuration
BASE_DIR = Path(__file__).resolve().parent
ONTOLOGY_FILE = BASE_DIR / "Onto-NELL.owl"
CHAINS_FILE = BASE_DIR / "fully_aligned_class_chains.csv"
PROPERTY_CHAINS_FILE = BASE_DIR / "fully_aligned_subproperty_chains.csv"
OUTPUT_DIR = BASE_DIR / "nell_results_C0_C22_extracted"

# For unrenamed extraction outputs, point CHAINS_FILE and PROPERTY_CHAINS_FILE
# at the matching files inside nell_hierarchy_results. Do not mix exports
# produced with different extraction settings.

# Always inspect the free preview before enabling billable calls.
RUN_GENERATION = True
RUN_EMBEDDINGS = True
# Enable extension generation separately, after C2 anchors have been generated.
RUN_PROPERTY_CONTEXT_GENERATION = True
# Set to a small integer for a billable extension pilot; None = all planned.
PROPERTY_CONTEXT_MAX_API_CALLS_PER_EXECUTION = None

GENERATION_MODELS = ("gpt-6.1-terra", "gpt-6-luna", "gpt-6-sol")
REPETITIONS = 1
EMBEDDING_MODEL = "text-embedding-3-large"

# Use 0.3 if your selected API models support temperature. If one model
# rejects temperature, set that model to None (parameter omitted), and run in
# a NEW OUTPUT_DIR so that configurations are never silently mixed.
TEMPERATURE_BY_MODEL = {"gpt-6.1-terra": 0.1, "gpt-6-luna": 0.1, "gpt-6-sol": 0.1}
REASONING_EFFORT_BY_MODEL = {"gpt-6.1-terra": "none", "gpt-6-luna": "none", "gpt-6-sol": "none"}

# Keep maximal and non-maximal paths for the NELL experiment.
ONLY_MAXIMAL_CHAINS = False
MAX_CHAINS = None
RANDOM_SEED = 20261105
# Keep the corrupted order FIXED across runs to isolate sampling variability.
# The original V1 randomized the rotation with repetition; this change is
# deliberate and recorded in the manifest.
FIXED_CORRUPTED_HIERARCHY_ACROSS_REPETITIONS = True

CONDITIONS = (
    "C0_pair_independent", "C1_flat_independent", "C2_ordered_independent",
    "C3_flat_joint", "C4_ordered_joint", "C5_shuffled_joint",
)

MAX_API_CALLS_PER_EXECUTION = None  # e.g. 20 for a live pilot, None for all
# Execution-only setting. Does not enter prompt hashes or experiment signatures.
MAX_WORKERS = 50
MAX_OUTPUT_TOKENS = 10000
API_TIMEOUT_SECONDS = 120
API_RETRIES = 3
EMBED_BATCH_SIZE = 64
BOOTSTRAP_SAMPLES = 2000
PROMPT_VERSION = "nell-free-class-relations-v3-baseline-plus-property-context-2026-11-16"
RUN_SEQUENTIAL_GENERATION = True  # billable, separate switch
RUN_FREE_PAIR_GENERATION = True  # billable, separate switch
RUN_SEMANTIC_JUDGE = True       # billable OPTIONAL proxy; human review preferred
SEMANTIC_JUDGE_MODEL = "gpt-5.6-luna"     # e.g. a model ID with supported structured output
SEMANTIC_JUDGE_TEMPERATURE = 0.0
MAX_NEW_API_CALLS_PER_EXECUTION = None  # integer for a small pilot
BOOTSTRAP_SAMPLES_V4 = None  # None uses BOOTSTRAP_SAMPLES

# Protocol and prompt constants

SYSTEM_INSTRUCTIONS = (
    "You are an ontology-learning researcher. Propose a meaningful, DIRECTED "
    "NON-TAXONOMIC object property from a SOURCE CLASS to a TARGET CLASS. "
    "The property should describe what an instance of the source class could "
    "meaningfully relate to an instance of the target class. Do NOT output "
    "subClassOf, isA, or type membership. Avoid reversing direction. "
    "Return a short property identifier and a clear one-sentence definition. "
    "You are not selecting from a catalog and you have no example object "
    "properties. If there is not enough basis for a useful relationship, "
    "set abstain=true and leave name/definition blank. "
    "Do not invent facts about particular individuals."
)

CONTRASTS = (
    ("C1_flat_independent", "C0_pair_independent", "added_flat_vocabulary"),
    ("C2_ordered_independent", "C1_flat_independent", "ordered_vs_flat_independent"),
    ("C4_ordered_joint", "C3_flat_joint", "ordered_vs_flat_joint"),
    ("C4_ordered_joint", "C5_shuffled_joint", "correct_vs_corrupted_joint"),
    ("C4_ordered_joint", "C2_ordered_independent", "joint_vs_independent_ordered"),
)
METRICS = (
    "exact_match", "hit_at_1", "hit_at_5", "gold_recall_at_1",
    "gold_recall_at_5", "reciprocal_rank",
)


class OneProperty(BaseModel):
    model_config = ConfigDict(extra="forbid")
    property_name: str = Field(description="Short original property name; empty when abstaining")
    definition: str = Field(description="One sentence defining the directed property")
    abstain: bool


class JointPropertyItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pair_id: str
    source_class: str
    target_class: str
    property_name: str
    definition: str
    abstain: bool


class JointProperties(BaseModel):
    model_config = ConfigDict(extra="forbid")
    properties: list[JointPropertyItem]


@dataclass(frozen=True)
class Level:
    level: int
    source: str
    target: str
    source_uri: str
    target_uri: str
    gold_properties: tuple[str, ...]


@dataclass(frozen=True)
class Chain:
    chain_id: str
    levels: tuple[Level, ...]


def digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, ensure_ascii=False,
        default=lambda x: x.item() if isinstance(x, np.generic) else str(x)
    ).encode()).hexdigest()[:20]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(name: str) -> str:
    name = str(name or "").strip()
    if name.startswith("NELL:"):
        name = name[5:]
    return name.rsplit("#", 1)[-1].rsplit("/", 1)[-1]


def normal_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", canonical(value).casefold())


def read_dicts(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}. Check ONTOLOGY_FILE, CHAINS_FILE and PROPERTY_CHAINS_FILE.")
    with path.open(encoding="utf-8-sig", newline="") as f:
        delimiter = "\t" if "\t" in f.readline() else ","
        f.seek(0)
        return list(csv.DictReader(f, delimiter=delimiter))


def result_path(name: str) -> Path:
    """Route baseline and fixed-context artifacts to their analysis folders."""
    if name.startswith(EXTENSION_DIR_NAME + "/"):
        return new_file(name.split("/", 1)[1])
    family = "fixed_property_context" if name.startswith("property_context_") else "baseline"
    if name == "embeddings.sqlite":
        folder = OUTPUT_DIR / "cache"
    elif "manifest" in name or name.endswith(".json") or "hidden_reference" in name or "edge_labels" in name:
        folder = OUTPUT_DIR / "audit" / family
    elif "cache" in name:
        folder = OUTPUT_DIR / "cache" / family
    elif name.endswith(".jsonl") or "api_usage" in name or "api_call_usage" in name or "pending_anchors" in name:
        folder = OUTPUT_DIR / "audit" / family
    elif "contrast" in name or "vs_C2" in name or "interaction" in name:
        folder = OUTPUT_DIR / "comparisons" / family
    elif "predictions" in name or "reference_evaluation" in name or name == "chain_metrics.csv":
        folder = OUTPUT_DIR / "details" / family
    else:
        folder = OUTPUT_DIR / "experiment_summaries" / family
    folder.mkdir(parents=True, exist_ok=True)
    return folder / name


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = sorted(set().union(*(r.keys() for r in rows))) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        if not columns:
            f.write("# no rows\n")
            return
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else v
                             for k, v in row.items()})


_JSONL_WRITE_LOCK = Lock()


def append_jsonl(path: Path, row: dict) -> None:
    # Serialize outside the lock; write and fsync one complete record at a time.
    line = json.dumps(row, ensure_ascii=False, default=str) + "\n"
    with _JSONL_WRITE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"WARNING: corrupt JSONL record in {path.name}, line {line_no}; ignoring")
    return rows


# Ontology and extracted evaluation data

def named_links(graph: Graph, predicate) -> list[tuple[str, str]]:
    """Return explicitly declared links between named RDF resources."""
    return [(str(a), str(b)) for a, b in graph.subject_objects(predicate)
            if isinstance(a, URIRef) and isinstance(b, URIRef)]


def load_schema() -> dict:
    """Load ontology-wide references and links without OWL/RDFS reasoning."""
    if not ONTOLOGY_FILE.is_file():
        raise FileNotFoundError(f"Ontology not found: {ONTOLOGY_FILE}")
    graph = Graph().parse(str(ONTOLOGY_FILE), format="xml")
    domains, ranges, parents, gold = (defaultdict(set) for _ in range(4))
    subclass_edges = set()
    identifiers = {}

    def name(uri: str) -> str:
        # The NELL experiment uses local names in prompts and reference IDs.
        # Fail rather than conflate two different URIs with the same name.
        local = canonical(uri)
        if local in identifiers and identifiers[local] != uri:
            raise ValueError(f"Ambiguous local identifier {local}: {uri}")
        identifiers[local] = uri
        return local

    for prop, cls in named_links(graph, RDFS.domain):
        domains[prop].add(cls)
    for prop, cls in named_links(graph, RDFS.range):
        ranges[prop].add(cls)
    datatype_props = {str(p) for p in graph.subjects(RDF.type, OWL.DatatypeProperty)}
    props = set()
    # Preserve the extraction script's eligible object-like property policy.
    # Keep ALL eligible ontology properties in the embedding retrieval catalog,
    # including properties not present in the selected evaluation chains.
    for prop in sorted((domains.keys() & ranges.keys()) - datatype_props):
        for source in domains[prop]:
            for target in ranges[prop]:
                if target == str(RDFS.Literal) or target.startswith(str(XSD)):
                    continue
                props.add(name(prop))
                gold[name(source), name(target)].add(name(prop))
    for child, parent in named_links(graph, RDFS.subPropertyOf):
        if child != parent:
            parents[name(child)].add(name(parent))
    for child, parent in named_links(graph, RDFS.subClassOf):
        if child != parent:
            subclass_edges.add((name(child), name(parent)))

    # Prefer English comments, then language-neutral comments, with stable
    # lexical ordering if more than one candidate remains. Never invent text.
    comments = {}
    for prop in sorted(props):
        values = [v for v in graph.objects(URIRef(identifiers[prop]), RDFS.comment)
                  if isinstance(v, RDFLiteral) and str(v).strip()]
        if values:
            chosen = min(values, key=lambda v: (
                0 if (v.language or "").lower().split("-")[0] == "en" else
                1 if not v.language else 2, str(v), v.language or ""))
            comments[prop] = " ".join(str(chosen).split())[:500]
    if not props:
        raise ValueError("No eligible object-like properties in the ontology")
    return {"comments": comments, "parents": parents, "subclass_edges": subclass_edges,
            "properties": sorted(props), "gold_by_pair": gold, "identifiers": identifiers}


def select_chains(rows: list[dict], chains: list[Chain]) -> list[Chain]:
    """Apply the experimental subset settings after validating the full export."""
    if ONLY_MAXIMAL_CHAINS:
        maximal = {r["chain_id"] for r in rows
                   if str(r["maximal_class_chain"]).strip().lower() in ("1", "true")}
        chains = [ch for ch in chains if ch.chain_id in maximal]
    if MAX_CHAINS is not None:
        if MAX_CHAINS <= 0:
            raise ValueError("MAX_CHAINS must be > 0")
        if MAX_CHAINS < len(chains):
            rng = random.Random(RANDOM_SEED)
            by_depth = defaultdict(list)
            for ch in chains:
                by_depth[len(ch.levels)].append(ch)
            chosen = ([rng.choice(by_depth[d]) for d in sorted(by_depth)]
                      if MAX_CHAINS >= len(by_depth) else [])
            remaining = [ch for ch in chains if ch not in chosen]
            chosen += rng.sample(remaining, MAX_CHAINS - len(chosen))
            chains = sorted(chosen, key=lambda ch: ch.chain_id)
    if not chains:
        raise ValueError("No aligned chains selected")
    return chains


def read_chains(schema: dict) -> list[Chain]:
    """Read evaluation units and gold properties directly from the class CSV.

    The OWL checks detect a stale or mismatched export rather than replacing
    the exported gold properties with newly inferred or expanded sets.
    """
    rows = sorted(read_dicts(CHAINS_FILE), key=lambda r: r["chain_id"])
    chains, seen_ids, seen_paths = [], set(), set()
    for row in rows:
        cid = row["chain_id"]
        if cid in seen_ids:
            raise ValueError(f"Duplicate class chain ID: {cid}")
        seen_ids.add(cid)
        levels = []
        for i, entry in enumerate(json.loads(row["all_level_pairs_and_properties_json"]), 1):
            src, dst = canonical(entry["source"]), canonical(entry["target"])
            su, tu = entry["source_uri"], entry["target_uri"]
            if src == dst or su == tu or int(entry["level"]) != i:
                raise ValueError(f"Invalid class pair/level: {cid}, level {i}")
            gold = tuple(sorted(canonical(p) for p in entry["properties"]))
            uris = sorted(entry["property_uris"])
            if (not gold or len(set(gold)) != len(gold)
                    or set(gold) != schema["gold_by_pair"].get((src, dst), set())
                    or uris != sorted(schema["identifiers"][p] for p in gold)
                    or schema["identifiers"].get(src) != su
                    or schema["identifiers"].get(dst) != tu):
                raise ValueError(f"Inconsistent exported reference gold: {cid}, level {i}")
            levels.append(Level(i, src, dst, su, tu, gold))
        if len(levels) < 2 or len(levels) != int(row["levels"]):
            raise ValueError(f"Invalid number of levels: {cid}")
        source = tuple(lv.source_uri for lv in levels)
        target = tuple(lv.target_uri for lv in levels)
        if set(source) & set(target):
            raise ValueError(f"Shared source/target classes: {cid}. Use the strict NELL extraction.")
        if (source, target) in seen_paths:
            raise ValueError(f"Duplicate class path: {cid}")
        seen_paths.add((source, target))
        if (list(source) != json.loads(row["source_class_uris"])
                or list(target) != json.loads(row["target_class_uris"])
                or [len(lv.gold_properties) for lv in levels] != json.loads(row["number_of_property_options_by_level"])
                or int(row["subclass_hops_each_side"]) != len(levels)-1
                or int(row["shared_class_across_paths"]) != 0):
            raise ValueError(f"Inconsistent class-chain metadata: {cid}")
        for upper, lower in zip(levels, levels[1:]):
            if ((lower.source, upper.source) not in schema["subclass_edges"]
                    or (lower.target, upper.target) not in schema["subclass_edges"]):
                raise ValueError(f"Missing direct subclass assertion: {cid}")
        chains.append(Chain(cid, tuple(levels)))
    schema["property_sequences"] = read_property_sequences(chains, rows, schema)
    chosen = select_chains(rows, chains)
    print(f"Validated {len(chains)} class chains and "
          f"{sum(map(len, schema['property_sequences'].values()))} explicit property sequences; "
          f"selected {len(chosen)} class chains.")
    return chosen


def read_property_sequences(chains: list[Chain], class_rows: list[dict], schema: dict) -> dict:
    """Read all concrete reference sequences and verify completeness and paths.

    Complete sequences are exported only for fully aligned class chains.
    Their absence does not prove that properties are semantically unrelated;
    adjacent forward/reverse relationships still come from the full OWL graph.
    """
    by_id = {ch.chain_id: ch for ch in chains}
    sequences = {ch.chain_id: set() for ch in chains}
    parents = schema["parents"]
    seen_ids = set()

    @lru_cache(maxsize=None)
    def distance(child: str, parent: str) -> int | None:
        # Positive-length shortest path upward through explicit assertions.
        if child == parent:
            return None
        queue, seen = deque([(child, 0)]), {child}
        while queue:
            node, hops = queue.popleft()
            for p in parents.get(node, ()):
                if p == parent:
                    return hops + 1
                if p not in seen:
                    seen.add(p)
                    queue.append((p, hops + 1))
        return None

    for row in read_dicts(PROPERTY_CHAINS_FILE):
        cid, pid = row["chain_id"], row["property_chain_id"]
        if cid not in by_id or pid in seen_ids:
            raise ValueError(f"Unknown class chain or duplicate property chain: {cid}, {pid}")
        seen_ids.add(pid)
        chain = by_id[cid]
        props = tuple(canonical(p) for p in json.loads(row["property_uris"]))
        if (len(props) != len(chain.levels) or int(row["levels"]) != len(props)
                or any(p not in lv.gold_properties for p, lv in zip(props, chain.levels))
                or json.loads(row["property_uris"]) != [schema["identifiers"][p] for p in props]
                or row["properties"] != " > ".join(props)
                or row["source_classes"] != " > ".join(lv.source for lv in chain.levels)
                or row["target_classes"] != " > ".join(lv.target for lv in chain.levels)):
            raise ValueError(f"Inconsistent exported property sequence: {pid}")
        if props in sequences[cid]:
            raise ValueError(f"Duplicate property sequence: {cid}, {pid}")
        hops = json.loads(row["subproperty_hops_by_step"])
        paths = json.loads(row["property_paths_general_to_specific"])
        expected_hops = [distance(b, a) for a, b in zip(props, props[1:])]
        if (None in expected_hops or hops != expected_hops
                or len(paths) != len(hops)
                or int(row["total_subproperty_hops"]) != sum(hops)
                or int(row["maximum_subproperty_hops_in_one_step"]) != max(hops)
                or int(row["all_adjacent_property_links_direct"]) != int(all(h == 1 for h in hops))):
            raise ValueError(f"Invalid exported hop counts: {pid}")
        for a, b, path, h in zip(props, props[1:], paths, hops):
            if (len(path) != h+1 or path[0] != a or path[-1] != b
                    or any(x not in parents.get(y, ()) for x, y in zip(path, path[1:]))):
                raise ValueError(f"Invalid exported subproperty path: {pid}")
        sequences[cid].add(props)

    # Verify both positive and negative flags. Extend only compatible prefixes,
    # so a missing full chain never hides an omitted valid property sequence.
    for row in class_rows:
        cid = row["chain_id"]
        expected = {(p,) for p in by_id[cid].levels[0].gold_properties}
        for lv in by_id[cid].levels[1:]:
            expected = {prefix + (p,) for prefix in expected for p in lv.gold_properties
                        if distance(p, prefix[-1]) is not None}
        if (sequences[cid] != expected
                or len(expected) != int(row["number_of_full_subproperty_chains"])
                or bool(expected) != bool(int(row["has_full_subproperty_chain"]))):
            raise ValueError(f"Missing, extra or inconsistent property sequences: {cid}")
    return sequences


# Baseline prompts and planned API calls (C0-C5)

def conditions_are_independent(condition: str) -> bool:
    return condition in CONDITIONS[:3]


def generate_shuffled_order(chain: Chain, repetition: int) -> tuple[list[str], list[str]]:
    src = [lv.source for lv in chain.levels]
    dst = [lv.target for lv in chain.levels]
    if len(dst) == 2:
        return src, dst[::-1]
    # Fixed corruption across repetitions by default; original varied per run.
    rep_seed = 0 if FIXED_CORRUPTED_HIERARCHY_ACROSS_REPETITIONS else repetition
    shift = 1 + ((RANDOM_SEED + rep_seed) % (len(dst) - 1))
    return src, dst[shift:] + dst[:shift]


def joint_pair_identifiers(chain: Chain) -> tuple[list[int], dict[int, str]]:
    order = list(range(len(chain.levels)))
    rng = random.Random(int(digest([RANDOM_SEED, chain.chain_id, "pair-ids"]), 16))
    rng.shuffle(order)
    ids = {original_index: f"Q{position+1}" for position, original_index in enumerate(order)}
    return order, ids


def build_prompt(chain: Chain, condition: str, repetition: int, target_level: int | None) -> str:
    # CRITICAL: Never reference schema comments, gold properties, or property IDs.
    a_path = [l.source for l in chain.levels]
    b_path = [l.target for l in chain.levels]
    pairs = [(l.source, l.target) for l in chain.levels]
    basic = (
        "Propose a directed, non-taxonomic object property for each requested class pair. "
        "Class names are concepts, not individual instances. "
    )
    if conditions_are_independent(condition):
        assert target_level is not None
        lv = chain.levels[target_level - 1]
        basic += f"\nTARGET PAIR: source={lv.source}; target={lv.target}.\n"
        if condition == CONDITIONS[0]:
            basic += "No further class context is provided."
        elif condition == CONDITIONS[1]:
            basic += ("Surrounding source-side vocabulary (UNORDERED): " + json.dumps(sorted(a_path))
                      + "\nSurrounding target-side vocabulary (UNORDERED): " + json.dumps(sorted(b_path))
                      + "\nNo parent-child relations are provided.")
        elif condition == CONDITIONS[2]:
            basic += ("Source path (general -> specific): " + " -> ".join(a_path)
                      + "\nTarget path (general -> specific): " + " -> ".join(b_path)
                      + "\nEach arrow means: the next class is a subclass of the previous class.")
        basic += "\nReturn exactly ONE property for the target pair."
    else:
        order, ids = joint_pair_identifiers(chain)
        basic += "\nGenerate exactly ONE property for EACH of these directed class pairs:\n"
        for index in order:
            src, dst = pairs[index]
            basic += f"  Pair ID {ids[index]}: {src} -> {dst}\n"
        if condition == CONDITIONS[3]:
            basic += "These pairs form an UNORDERED collection. No subclass organization is given."
        else:
            if condition == CONDITIONS[4]:
                x, y = a_path, b_path
            elif condition == CONDITIONS[5]:
                x, y = generate_shuffled_order(chain, repetition)
            else:
                raise ValueError(condition)
            basic += ("\nAdditional presented subclass ordering:\n"
                      + "Source hierarchy (general -> specific): " + " -> ".join(x)
                      + "\nTarget hierarchy (general -> specific): " + " -> ".join(y)
                      + "\nEach arrow means: the next class is a subclass of the previous class."
                      + "\nThe hierarchy paths are context; generate for the fixed Pair ID pairs above.")
        basic += "\nReturn the exact Pair ID, source class, and target class for every generated property."
    return basic


def model_generation_parameters(model: str) -> dict:
    params = {"max_output_tokens": MAX_OUTPUT_TOKENS, "store": False}
    temperature = TEMPERATURE_BY_MODEL.get(model)
    effort = REASONING_EFFORT_BY_MODEL.get(model)
    if temperature is not None:
        params["temperature"] = float(temperature)
    if effort is not None:
        params["reasoning"] = {"effort": effort}
    return params


def build_calls(chains: list[Chain]) -> list[dict]:
    calls = []
    for model in GENERATION_MODELS:
        params = model_generation_parameters(model)
        for rep in range(1, REPETITIONS + 1):
            for chain in chains:
                for condition in CONDITIONS:
                    levels = [lv.level for lv in chain.levels] if conditions_are_independent(condition) else [None]
                    for target_level in levels:
                        prompt = build_prompt(chain, condition, rep, target_level)
                        key = digest([PROMPT_VERSION, model, condition, rep, chain.chain_id,
                                      target_level, SYSTEM_INSTRUCTIONS, prompt, params])
                        calls.append({"call_id": key, "model": model, "repetition": rep,
                                      "chain_id": chain.chain_id, "condition": condition,
                                      "target_level": target_level, "chain_levels": len(chain.levels),
                                      "prompt": prompt, "system_instructions": SYSTEM_INSTRUCTIONS,
                                      "request_parameters": params,
                                      "joint": not conditions_are_independent(condition)})
    if len({c["call_id"] for c in calls}) != len(calls):
        raise AssertionError("Duplicate API call key")
    return calls


def experiment_signature(schema: dict, chains: list[Chain]) -> str:
    # Repetitions may grow while resuming. Model list and API generation
    # settings, prompts, data, chain subset and embedding model must not change
    # within an output folder; start a new folder for a new scientific protocol.
    return digest({"prompt_version": PROMPT_VERSION, "schema": sha256_file(ONTOLOGY_FILE),
                   "chains": sha256_file(CHAINS_FILE),
                   "property_chains": sha256_file(PROPERTY_CHAINS_FILE),
                   "input_protocol": "validated-extraction-owl-v1", "selected": [c.chain_id for c in chains],
                   "models": GENERATION_MODELS,
                   "model_params": {m: model_generation_parameters(m) for m in GENERATION_MODELS},
                   "conditions": CONDITIONS, "system": SYSTEM_INSTRUCTIONS,
                   "fixed_corruption": FIXED_CORRUPTED_HIERARCHY_ACROSS_REPETITIONS,
                   "seed": RANDOM_SEED, "embedding_model": EMBEDDING_MODEL})


def write_preview_and_manifest(calls: list[dict], chains: list[Chain], schema: dict) -> None:
    signature = experiment_signature(schema, chains)
    manifest_path = result_path("manifest.json")
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("experiment_signature") != signature:
            raise RuntimeError("Existing OUTPUT_DIR has incompatible scientific settings. "
                               "Choose a NEW OUTPUT_DIR; do not mix experiments.")
    with (result_path("prompt_preview.jsonl")).open("w", encoding="utf-8") as f:
        for call in calls:
            row = {k: v for k, v in call.items() if k != "prompt"}
            row["user_prompt"] = call["prompt"]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_csv(result_path("hidden_reference.csv"), [
        {"chain_id": ch.chain_id, "level": lv.level, "source_class": lv.source,
         "target_class": lv.target, "reference_properties": list(lv.gold_properties)}
        for ch in chains for lv in ch.levels
    ])
    # Export explicit reference sequences for reproducibility, never for prompts.
    write_csv(result_path("hidden_reference_property_sequences.csv"), [
        {"chain_id": ch.chain_id, "properties_general_to_specific": list(seq)}
        for ch in chains for seq in sorted(schema["property_sequences"][ch.chain_id])],
        ["chain_id", "properties_general_to_specific"])
    unique_pairs = {(lv.source_uri, lv.target_uri) for c in chains for lv in c.levels}
    manifest = {
        "prompt_version": PROMPT_VERSION, "experiment_signature": signature,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "only_maximal": ONLY_MAXIMAL_CHAINS, "number_chains": len(chains),
        "levels_count": {str(k): int(v) for k, v in
                         pd.Series([len(c.levels) for c in chains]).value_counts().sort_index().items()},
        "n_level_occurrences": sum(len(c.levels) for c in chains),
        "n_unique_pairs": len(unique_pairs),
        "models": list(GENERATION_MODELS), "repetitions": REPETITIONS,
        "conditions": list(CONDITIONS), "generated_calls": len(calls),
        "embedding_model": EMBEDDING_MODEL,
        "total_schema_reference_properties": len(schema["properties"]),
        "reference_properties_in_selected_chains": len({p for ch in chains for lv in ch.levels for p in lv.gold_properties}),
        "selected_chains_with_complete_property_sequence": sum(has_known_property_chain(ch, schema) for ch in chains),
        "selected_concrete_property_sequences": sum(len(schema["property_sequences"][ch.chain_id]) for ch in chains),
        "input_policy": "class and property sequence CSVs define gold; OWL validates and supplies the global catalog, direct links and comments",
        "random_seed": RANDOM_SEED,
        "fixed_corrupted_hierarchy_across_repetitions": FIXED_CORRUPTED_HIERARCHY_ACROSS_REPETITIONS,
        "model_parameters": {model: model_generation_parameters(model) for model in GENERATION_MODELS},
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "metric_definition": {
            "hit_at_k": "at least one gold property occurs among top-k globally retrieved properties",
            "gold_recall_at_k": "number of gold properties among top-k divided by number of gold properties",
            "recall_at_1_and_recall_at_5": "DEPRECATED compatibility aliases for hit_at_1/hit_at_5",
            "mrr": "mean reciprocal rank of the highest-ranked gold property",
        },
        "aggregation_policy": "per-run results require all six conditions and levels per chain; "
                              "across-run/model metrics require all selected chains for every included model-run; "
                              "equal model weight for across-model summaries",
        "known_limitations": [
            "all cases selected for existing class-pair properties",
            "same NELL ontology on both sides",
            "embedding retrieval is not semantic correctness",
            "shuffled control is deliberately invalid",
            "chain overlaps cause dependence; unique-pair analyses are sensitivity checks",
            "models are fixed, not sampled from all LLMs",
        ],
        "schema_sha256": sha256_file(ONTOLOGY_FILE),
        "chains_sha256": sha256_file(CHAINS_FILE),
        "property_chains_sha256": sha256_file(PROPERTY_CHAINS_FILE),
        "ontology_file": str(ONTOLOGY_FILE),
        "class_chains_file": str(CHAINS_FILE),
        "property_chains_file": str(PROPERTY_CHAINS_FILE),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def get_client():
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY in your environment before making API calls.")
    from openai import OpenAI
    return OpenAI(timeout=API_TIMEOUT_SECONDS, max_retries=0)


_WORKER_CLIENT = local()


def worker_client():
    # One reusable SDK client per worker thread; no API call is made here.
    client = getattr(_WORKER_CLIENT, "client", None)
    if client is None:
        client = get_client()
        _WORKER_CLIENT.client = client
    return client


def parallel_results(items, work, workers=None):
    """Yield completed (item, result) pairs; keep at most MAX_WORKERS in flight.

    Workers persist billable generation results before returning. On interruption
    or failure, no new work is scheduled; already running workers finish and
    save their records. Use only one script process per output directory.
    """
    workers = MAX_WORKERS if workers is None else workers
    if workers < 1:
        raise ValueError("MAX_WORKERS must be positive")
    if workers == 1:
        for item in items:
            yield item, work(item)
        return
    iterator = iter(items)
    executor = ThreadPoolExecutor(max_workers=workers)
    pending = {}

    def submit_next():
        try:
            item = next(iterator)
        except StopIteration:
            return False
        pending[executor.submit(work, item)] = item
        return True

    try:
        for _ in range(workers):
            if not submit_next():
                break
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                item = pending.pop(future)
                yield item, future.result()
            for _ in finished:
                if not submit_next():
                    break
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def retry_delay(exc: Exception, attempt: int) -> float:
    """Keep the original retry count; stagger 429 retries and honor retry-after."""
    delay = min(2 ** attempt, 20)
    if getattr(exc, "status_code", None) == 429:
        headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
        for key, scale in (("retry-after-ms", .001), ("retry-after", 1.0)):
            try:
                delay = max(delay, float(headers.get(key, "")) * scale)
            except (TypeError, ValueError):
                pass
        # OS randomness does not touch the experiment's seeded random generators.
        delay += int.from_bytes(os.urandom(2), "big") / 65535
    return delay


def api_response(model: str, prompt: str, system: str, fmt: type,
                 params: dict, client: Any = None) -> dict:
    """Request a structured response, with bounded retries and complete audit data."""
    if client is None:
        client = worker_client()
    call = {"model": model, "input": [{"role": "system", "content": system},
                                    {"role": "user", "content": prompt}],
            "text_format": fmt, **params}
    for attempt in range(1, API_RETRIES + 1):
        try:
            answer = client.responses.parse(**call)
            parsed = getattr(answer, "output_parsed", None)
            if parsed is None:
                raise RuntimeError("Structured response missing output_parsed")
            usage = getattr(answer, "usage", None)
            return {"status": "ok", "data": parsed.model_dump(),
                    "raw_output_text": getattr(answer, "output_text", ""),
                    "raw_api_response": answer.model_dump(mode="json", warnings=False),
                    "response_id": getattr(answer, "id", None),
                    "usage": usage.model_dump(mode="json") if usage else {},
                    "attempts": attempt}
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            if any(t in msg.lower() for t in ("unsupported", "model_not_found", "does not exist",
                                              "invalid model", "reasoning.effort", "temperature")):
                return {"status": "error", "error": msg[:2000], "attempts": attempt}
            if attempt == API_RETRIES:
                return {"status": "error", "error": msg[:2000], "attempts": attempt}
            time.sleep(retry_delay(exc, attempt))
    raise AssertionError("unreachable")


def call_openai(client, call: dict) -> dict:
    """Use the common request helper for baseline independent/joint calls."""
    fmt = JointProperties if call["joint"] else OneProperty
    return api_response(call["model"], call["prompt"], SYSTEM_INSTRUCTIONS,
                        fmt, call["request_parameters"], client)


def execute_calls(calls: list[dict]) -> None:
    cache = result_path("generation_cache.jsonl")
    prior = read_jsonl(cache)
    done = {r.get("call_id") for r in prior if r.get("status") == "ok"}
    pending = [c for c in calls if c["call_id"] not in done]
    print(f"Generation calls: {len(calls)} planned; {len(calls)-len(pending)} cached; "
          f"{len(pending)} remaining")
    if not RUN_GENERATION:
        print("DRY RUN: generation disabled. Review prompt_preview.jsonl")
        return
    limit = len(pending) if MAX_API_CALLS_PER_EXECUTION is None else min(MAX_API_CALLS_PER_EXECUTION, len(pending))

    def work(call):
        result = call_openai(worker_client(), call)
        # Full prompt and raw result are stored for EVERY attempted call.
        row = {**{k: v for k, v in call.items() if k != "prompt"},
               "user_prompt": call["prompt"], "completed_utc": datetime.now(timezone.utc).isoformat(),
               **result}
        append_jsonl(cache, row)
        return result

    print(f"Baseline execution: up to {MAX_WORKERS} workers")
    for index, (call, result) in enumerate(parallel_results(pending[:limit], work), 1):
        print(f"[{index}/{limit}] {call['model']} rep={call['repetition']} "
              f"{call['chain_id']} {call['condition']} level={call['target_level']} "
              f"=> {result['status']}")
        if result["status"] == "error" and any(x in result.get("error", "").lower() for x in
                                                  ("unsupported parameter", "does not exist", "model_not_found")):
            raise RuntimeError(f"API configuration error; details saved in generation_cache.jsonl:\n"
                               f"{result['error']}")
    if limit < len(pending):
        print(f"API cap reached; {len(pending)-limit} calls not yet attempted.")


def export_prompt_response_pairs(calls: list[dict]) -> None:
    """Convenient one-row-per-successful-call export, including the exact prompt.

    generation_cache.jsonl remains the audit log (including failed attempts).
    This export is regenerated on every invocation and is safe to inspect with
    a JSONL viewer. The separate API usage CSV avoids counting joint calls once
    per predicted class pair when calculating total cost.
    """
    known = {call["call_id"]: call for call in calls}
    latest: dict[str, dict] = {}
    for record in read_jsonl(result_path("generation_cache.jsonl")):
        if record.get("call_id") not in known:
            continue
        if (record["call_id"] not in latest
                or record.get("status") == "ok"
                or latest[record["call_id"]].get("status") != "ok"):
            # Never let an unsuccessful retry replace a saved success.
            latest[record["call_id"]] = record
    export_path = result_path("prompt_response_pairs.jsonl")
    usages = []
    with export_path.open("w", encoding="utf-8") as f:
        for call in calls:
            record = latest.get(call["call_id"])
            if record is None:
                continue
            usage = record.get("usage") or {}
            usages.append({"call_id": call["call_id"], "model": call["model"],
                           "repetition": call["repetition"], "chain_id": call["chain_id"],
                           "condition": call["condition"], "target_level": call["target_level"],
                           "status": record.get("status", ""),
                           "input_tokens": usage.get("input_tokens", 0),
                           "output_tokens": usage.get("output_tokens", 0),
                           "response_id": record.get("response_id", ""),
                           "error": record.get("error", "")})
            if record.get("status") != "ok":
                continue
            pair = {"call_id": call["call_id"], "model": call["model"],
                    "repetition": call["repetition"], "chain_id": call["chain_id"],
                    "condition": call["condition"], "target_level": call["target_level"],
                    "joint": call["joint"], "system_instructions": SYSTEM_INSTRUCTIONS,
                    "user_prompt": call["prompt"],
                    "request_parameters": call["request_parameters"],
                    "parsed_output": record.get("data"),
                    "raw_output_text": record.get("raw_output_text", ""),
                    "response_id": record.get("response_id"),
                    "usage": usage}
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    write_csv(result_path("api_call_usage.csv"), usages)


def prediction_row(call: dict, level: Level, obj: dict, structurally_valid: bool,
                   record: dict) -> dict:
    name = str(obj.get("property_name", "") or "").strip()
    definition = str(obj.get("definition", "") or "").strip()
    abstain_flag = bool(obj.get("abstain", False))
    # Non-abstained predictions must contain both a name and definition.
    valid = bool(structurally_valid and (abstain_flag or (name and definition)))
    abstained = bool(abstain_flag or not name or not valid)
    if abstained:
        name = definition = ""
    usage = record.get("usage") or {}
    return {
        "call_id": call["call_id"], "model": call["model"],
        "repetition": call["repetition"], "chain_id": call["chain_id"],
        "condition": call["condition"], "level": level.level,
        "total_levels": int(call["chain_levels"]),
        "source_class": level.source, "target_class": level.target,
        "source_uri": level.source_uri, "target_uri": level.target_uri,
        "generated_property": name, "generated_definition": definition,
        "abstained": int(abstained), "valid_output": int(valid),
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
    }


def flatten_predictions(chains: list[Chain], calls: list[dict]) -> list[dict]:
    chain_index = {ch.chain_id: ch for ch in chains}
    known_calls = {call["call_id"]: call for call in calls}
    # Take successful result for each call_id, even if an earlier attempt failed.
    cached: dict[str, dict] = {}
    for record in read_jsonl(result_path("generation_cache.jsonl")):
        if record.get("call_id") in known_calls and record.get("status") == "ok":
            cached[record["call_id"]] = record
    rows = []
    for call in calls:
        record = cached.get(call["call_id"])
        if record is None:
            continue
        ch = chain_index[call["chain_id"]]
        data = record["data"]
        if call["joint"]:
            generated = data.get("properties", [])
            _, ids = joint_pair_identifiers(ch)
            supplied: dict[str, list[dict]] = defaultdict(list)
            for item in generated:
                supplied[str(item.get("pair_id", ""))].append(item)
            for lv in ch.levels:
                pair_id = ids[lv.level-1]
                matches = [g for g in supplied[pair_id]
                           if g.get("source_class") == lv.source and g.get("target_class") == lv.target]
                structural = (len(matches) == 1 and len(supplied[pair_id]) == 1
                              and len(generated) == len(ch.levels))
                rows.append(prediction_row(call, lv, matches[0] if structural else {}, structural, record))
        else:
            lv = ch.levels[int(call["target_level"]) - 1]
            structural = all(field in data for field in ("property_name", "definition", "abstain"))
            rows.append(prediction_row(call, lv, data, structural, record))
    write_csv(result_path("predictions.csv"), rows)
    return rows


class EmbeddingCache:
    def __init__(self, path: Path):
        self.db = sqlite3.connect(str(path))
        self.db.execute("CREATE TABLE IF NOT EXISTS embeddings "
                        "(key TEXT PRIMARY KEY, model TEXT, dim INTEGER, vector BLOB)")
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    @staticmethod
    def key(model: str, text: str) -> str:
        return digest([model, text])

    def get(self, model: str, text: str) -> np.ndarray | None:
        row = self.db.execute("SELECT vector FROM embeddings WHERE key=?",
                              (self.key(model, text),)).fetchone()
        return np.frombuffer(row[0], dtype=np.float32).copy() if row else None

    def put_many(self, model: str, texts: list[str], vectors: list[list[float]]) -> None:
        values = []
        for text, vector in zip(texts, vectors):
            arr = np.asarray(vector, dtype=np.float32)
            arr /= max(1e-12, np.linalg.norm(arr))
            values.append((self.key(model, text), model, len(arr), arr.tobytes()))
        self.db.executemany("INSERT OR REPLACE INTO embeddings VALUES (?,?,?,?)", values)
        self.db.commit()


def ensure_embeddings(cache: EmbeddingCache, texts: list[str]) -> None:
    unique = list(dict.fromkeys(t for t in texts if t.strip()))
    missing = [t for t in unique if cache.get(EMBEDDING_MODEL, t) is None]
    if not missing:
        return
    if not RUN_EMBEDDINGS:
        print(f"Embedding evaluation pending: {len(missing)} uncached texts.")
        return
    print(f"Embedding {len(missing)} texts with {EMBEDDING_MODEL}")
    batches = [missing[start:start + EMBED_BATCH_SIZE]
               for start in range(0, len(missing), EMBED_BATCH_SIZE)]

    def work(batch):
        client = worker_client()
        for attempt in range(1, API_RETRIES + 1):
            try:
                response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
                break
            except Exception as exc:
                if attempt >= API_RETRIES:
                    raise
                time.sleep(retry_delay(exc, attempt))
        ordered = sorted(response.data, key=lambda x: x.index)
        return [x.embedding for x in ordered]

    for batch, vectors in parallel_results(batches, work):
        cache.put_many(EMBEDDING_MODEL, batch, vectors)


def reference_embedding_text(prop: str, schema: dict) -> str:
    comment = schema["comments"].get(prop, "")
    return f"Property: {prop}. Definition: {comment}" if comment else f"Property: {prop}."


def predicted_embedding_text(row: dict) -> str:
    return f"Property: {row['generated_property']}. Definition: {row['generated_definition']}"


def reachable_subproperty(child: str, parent: str, parents: dict[str, set[str]]) -> bool:
    if child == parent:
        return False
    q = deque([child])
    seen = {child}
    while q:
        for next_parent in parents.get(q.popleft(), ()):
            if next_parent == parent:
                return True
            if next_parent not in seen:
                q.append(next_parent)
                seen.add(next_parent)
    return False


def has_known_property_chain(chain: Chain, schema: dict) -> bool:
    """A complete reference sequence exists in the validated extraction CSV."""
    return bool(schema["property_sequences"][chain.chain_id])


def recovered_property_chain(chain_id: str, properties: list[str], schema: dict) -> bool:
    """Accept ANY complete reference sequence, not a single chosen gold path."""
    return tuple(properties) in schema["property_sequences"][chain_id]


def evaluate_predictions(rows: list[dict], chains: list[Chain], schema: dict,
                         output_filename: str = "reference_evaluation.csv") -> list[dict]:
    if not rows:
        return []
    ch_map = {ch.chain_id: ch for ch in chains}
    cache = EmbeddingCache(result_path("embeddings.sqlite"))
    props = schema["properties"]
    ref_texts = [reference_embedding_text(prop, schema) for prop in props]
    active = [r for r in rows if int(r["valid_output"]) and not int(r["abstained"])
              and r["generated_property"]]
    pred_texts = [predicted_embedding_text(r) for r in active]
    if active:
        ensure_embeddings(cache, ref_texts + pred_texts)
    emb_enabled = bool(ref_texts) and all(
        cache.get(EMBEDDING_MODEL, text) is not None for text in ref_texts + pred_texts)
    if emb_enabled:
        reference_matrix = np.vstack([cache.get(EMBEDDING_MODEL, t) for t in ref_texts])
        prop_index = {p: i for i, p in enumerate(props)}
    else:
        print("Embedding metrics deferred until all vectors are cached.")
    out = []
    for row in rows:
        lv = ch_map[row["chain_id"]].levels[int(row["level"])-1]
        gold = list(lv.gold_properties)
        active_row = bool(int(row["valid_output"])) and not bool(int(row["abstained"]))
        exact = active_row and normal_name(row["generated_property"]) in {normal_name(x) for x in gold}
        result = {
            **row, "gold_properties": gold, "gold_count": len(gold),
            "exact_match": int(exact), "embedding_evaluated": int(emb_enabled),
            "hit_at_1": "", "hit_at_5": "",
            "gold_recall_at_1": "", "gold_recall_at_5": "",
            "recall_at_1": "", "recall_at_5": "",  # legacy aliases == Hit@k
            "reciprocal_rank": "", "best_gold_cosine": "",
            "top1_property": "", "top1_cosine": "", "top5_properties": [],
        }
        if emb_enabled:
            if not active_row:
                result.update({"hit_at_1": 0, "hit_at_5": 0,
                               "gold_recall_at_1": 0., "gold_recall_at_5": 0.,
                               "recall_at_1": 0, "recall_at_5": 0,
                               "reciprocal_rank": 0.})
            else:
                vector = cache.get(EMBEDDING_MODEL, predicted_embedding_text(row))
                scores = reference_matrix @ vector
                ranked = np.argsort(-scores, kind="stable")
                rank_positions = np.empty(len(props), dtype=int)
                rank_positions[ranked] = np.arange(1, len(props)+1)
                indices = [prop_index[p] for p in gold if p in prop_index]
                best_rank = min((int(rank_positions[i]) for i in indices), default=len(props)+1)
                hit1, hit5 = int(best_rank == 1), int(best_rank <= 5)
                result.update({
                    "hit_at_1": hit1, "hit_at_5": hit5,
                    "recall_at_1": hit1, "recall_at_5": hit5,
                    "gold_recall_at_1": (sum(rank_positions[i] <= 1 for i in indices)/len(indices)) if indices else 0.,
                    "gold_recall_at_5": (sum(rank_positions[i] <= 5 for i in indices)/len(indices)) if indices else 0.,
                    "reciprocal_rank": 1/best_rank if indices else 0.,
                    "best_gold_cosine": round(max(float(scores[i]) for i in indices), 6) if indices else "",
                    "top1_property": props[int(ranked[0])],
                    "top1_cosine": round(float(scores[ranked[0]]), 6),
                    "top5_properties": [props[int(i)] for i in ranked[:5]],
                })
        out.append(result)
    cache.close()
    write_csv(result_path(output_filename), out)
    return out


def completed_chain_keys(df: pd.DataFrame, chains: list[Chain]) -> set[tuple[str, int, str]]:
    lengths = {c.chain_id: len(c.levels) for c in chains}
    complete = set()
    for (model, rep, chain_id), g in df.groupby(["model", "repetition", "chain_id"], sort=False):
        expected = set(range(1, lengths[chain_id]+1))
        valid_group = True
        for condition in CONDITIONS:
            ids = [int(v) for v in g.loc[g.condition == condition, "level"]]
            if len(ids) != len(expected) or set(ids) != expected:
                valid_group = False
                break
        if valid_group:
            complete.add((model, int(rep), chain_id))
    return complete


def run_completeness_report(df: pd.DataFrame, chains: list[Chain], calls: list[dict],
                            completed: set[tuple[str, int, str]]) -> pd.DataFrame:
    rows = []
    successful_calls = set(df.call_id) if not df.empty else set()
    for model in GENERATION_MODELS:
        for rep in range(1, REPETITIONS+1):
            finished_chains = [ch for ch in chains if (model, rep, ch.chain_id) in completed]
            planned = [c for c in calls if c["model"] == model and c["repetition"] == rep]
            rows.append({"model": model, "repetition": rep,
                         "completed_chains": len(finished_chains),
                         "expected_chains": len(chains),
                         "complete_run": int(len(finished_chains) == len(chains)),
                         "successful_api_calls": sum(c["call_id"] in successful_calls for c in planned),
                         "planned_api_calls": len(planned)})
    write_csv(result_path("run_completion.csv"), rows)
    return pd.DataFrame(rows)


def bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    a = np.asarray(values, dtype=float)
    if len(a) == 0:
        return float("nan"), float("nan")
    means = rng.choice(a, size=(BOOTSTRAP_SAMPLES, len(a)), replace=True).mean(axis=1)
    return float(np.quantile(means, .025)), float(np.quantile(means, .975))


def paired_chain_contrasts(chain_df: pd.DataFrame, available_metrics: tuple[str, ...]) -> list[dict]:
    rows = []
    for (model, rep), g in chain_df.groupby(["model", "repetition"], sort=True):
        for better, baseline, contrast_id in CONTRASTS:
            for metric in available_metrics:
                m = f"mean_level_{metric}"
                pivot = g.pivot_table(index="chain_id", columns="condition", values=m,
                                      aggfunc="first")
                if better not in pivot or baseline not in pivot:
                    continue
                pair = pivot[[better, baseline]].dropna()
                if pair.empty:
                    continue
                differences = (pair[better] - pair[baseline]).to_numpy(float)
                rng = np.random.default_rng(int(digest([RANDOM_SEED, model, int(rep), contrast_id, metric, "chain"]),16))
                low, high = bootstrap_mean_ci(differences, rng)
                rows.append({"model": model, "repetition": int(rep), "contrast": contrast_id,
                             "better_condition": better, "baseline_condition": baseline,
                             "metric": m, "n_paired_chains": len(differences),
                             "mean_difference": float(np.mean(differences)),
                             "bootstrap_ci_2_5": low, "bootstrap_ci_97_5": high,
                             "note": "paired chain bootstrap; overlapping pairs create dependence"})
    write_csv(result_path("paired_contrasts.csv"), rows)
    return rows


def mean_sd_bootstrap_summary(df: pd.DataFrame, key_cols: list[str],
                              numeric_cols: list[str], filename: str,
                              subject: str = "runs") -> list[dict]:
    rows = []
    for keys, g in df.groupby(key_cols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(key_cols, keys))
        for metric in numeric_cols:
            nums = pd.to_numeric(g[metric], errors="coerce").dropna().to_numpy(float)
            if not len(nums):
                continue
            rng = np.random.default_rng(int(digest([RANDOM_SEED, base, metric, subject]), 16))
            low, high = bootstrap_mean_ci(nums, rng)
            rows.append({**base, "metric": metric, "n_units": len(nums),
                         "mean": float(nums.mean()),
                         "sd": float(nums.std(ddof=1)) if len(nums)>1 else "",
                         "bootstrap_ci_2_5": low, "bootstrap_ci_97_5": high,
                         "aggregation_unit": subject})
    write_csv(result_path(filename), rows)
    return rows


def pair_bootstrap_contrasts(evaluated_df: pd.DataFrame, complete_runs: set[tuple[str, int]],
                             available_metrics: tuple[str, ...]) -> tuple[list[dict], list[dict]]:
    """Two-way paired resampling of runs and UNIQUE PAIRS, holding models fixed.

    Repeated occurrences of a directed pair are averaged WITHIN each model/run
    before calculating differences. For each bootstrap sample, run indices and
    pair indices are independently resampled, preserving pairwise comparisons.
    The across-model difference is the equal-weight mean of model differences.
    """
    subset = evaluated_df[evaluated_df.apply(
        lambda r: (r["model"], int(r["repetition"])) in complete_runs, axis=1)].copy()
    if subset.empty:
        write_csv(result_path("paired_unique_pair_across_runs.csv"), [])
        write_csv(result_path("paired_unique_pair_across_models.csv"), [])
        return [], []
    group_cols = ["model", "repetition", "source_uri", "target_uri", "condition"]
    paired = subset.groupby(group_cols, as_index=False)[list(available_metrics)].mean()
    per_model = []
    across_models = []
    for better, baseline, contrast_id in CONTRASTS:
        for metric in available_metrics:
            model_means = []
            model_boots = []
            for model in GENERATION_MODELS:
                g = paired[paired.model == model]
                if g.empty:
                    continue
                pivot = g.pivot_table(index=["repetition", "source_uri", "target_uri"],
                                      columns="condition", values=metric, aggfunc="first")
                if better not in pivot or baseline not in pivot:
                    continue
                diff_series = (pivot[better] - pivot[baseline]).dropna()
                matrix = diff_series.unstack(["source_uri", "target_uri"])
                # Require pairs to appear in all complete runs for THIS model.
                matrix = matrix.dropna(axis=1, how="any")
                if matrix.empty:
                    continue
                d = matrix.to_numpy(float)  # repetition x distinct directed pairs
                seed = int(digest([RANDOM_SEED, contrast_id, metric, model, "unique-pair"]), 16)
                rng = np.random.default_rng(seed)
                boot = np.empty(BOOTSTRAP_SAMPLES)
                for i in range(BOOTSTRAP_SAMPLES):
                    rep_indices = rng.integers(0, d.shape[0], size=d.shape[0])
                    pair_indices = rng.integers(0, d.shape[1], size=d.shape[1])
                    boot[i] = float(d[np.ix_(rep_indices, pair_indices)].mean())
                low, high = np.quantile(boot, [.025, .975])
                actual = float(d.mean())
                model_means.append(actual)
                model_boots.append(boot)
                per_model.append({"model": model, "contrast": contrast_id,
                                  "better_condition": better, "baseline_condition": baseline,
                                  "metric": metric, "n_repetitions": d.shape[0],
                                  "n_unique_pairs": d.shape[1],
                                  "mean_difference": actual,
                                  "bootstrap_ci_2_5": float(low),
                                  "bootstrap_ci_97_5": float(high),
                                  "bootstrap_unit": "paired run and distinct directed class pair"})
            if model_means:
                combined_boot = np.mean(np.vstack(model_boots), axis=0)
                low, high = np.quantile(combined_boot, [.025, .975])
                across_models.append({"contrast": contrast_id,
                                      "better_condition": better, "baseline_condition": baseline,
                                      "metric": metric, "n_models": len(model_means),
                                      "mean_difference": float(np.mean(model_means)),
                                      "bootstrap_ci_2_5": float(low),
                                      "bootstrap_ci_97_5": float(high),
                                      "note": "fixed-model equal-weight estimate; "
                                              "paired resampling of runs and unique pairs within each model"})
    write_csv(result_path("paired_unique_pair_across_runs.csv"), per_model)
    write_csv(result_path("paired_unique_pair_across_models.csv"), across_models)
    return per_model, across_models


def summarize_and_compare(evaluated: list[dict], chains: list[Chain],
                          schema: dict, calls: list[dict]) -> None:
    if not evaluated:
        print("No completed predictions yet; summaries deferred.")
        return
    df = pd.DataFrame(evaluated)
    for col in ("level", "repetition", "valid_output", "abstained", "embedding_evaluated", "exact_match"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    complete = completed_chain_keys(df, chains)
    progress = run_completeness_report(df, chains, calls, complete)
    df = df[df.apply(lambda r: (r["model"], int(r["repetition"]), r["chain_id"]) in complete,
                     axis=1)].copy()
    if df.empty:
        print("No chain with all six conditions completed; comparison deferred.")
        return
    emb_complete = (df.embedding_evaluated.min() == 1)
    available_metrics = METRICS if emb_complete else ("exact_match",)
    for metric in available_metrics:
        df[metric] = pd.to_numeric(df[metric], errors="coerce")
    metric_list = list(available_metrics)
    main = []
    for (model, rep, condition), g in df.groupby(["model", "repetition", "condition"], sort=True):
        row = {"model": model, "repetition": int(rep), "condition": condition,
               "n_level_predictions": len(g),
               "n_unique_pairs": g[["source_uri", "target_uri"]].drop_duplicates().shape[0],
               "output_valid_rate": float(g.valid_output.mean()),
               "abstain_rate": float(g.abstained.mean())}
        for metric in metric_list:
            row[metric] = float(g[metric].mean())
        pair_macro = g.groupby(["source_uri", "target_uri"])[metric_list].mean()
        for metric in metric_list:
            row[f"unique_pair_macro_{metric}"] = float(pair_macro[metric].mean())
        if emb_complete:
            # Preserve the ORIGINAL CSV metric columns for existing downstream code.
            for prefix in ("", "unique_pair_macro_"):
                row[f"{prefix}recall_at_1"] = row[f"{prefix}hit_at_1"]
                row[f"{prefix}recall_at_5"] = row[f"{prefix}hit_at_5"]
        main.append(row)
    write_csv(result_path("condition_metrics.csv"), main)

    chains_by_id = {ch.chain_id: ch for ch in chains}
    known_property_chains = {ch.chain_id: has_known_property_chain(ch, schema) for ch in chains}
    chain_rows = []
    for (model, rep, condition, chain_id), g in df.groupby(
            ["model", "repetition", "condition", "chain_id"], sort=True):
        ch = chains_by_id[chain_id]
        ordered = g.sort_values("level")
        complete_levels = (list(ordered.level.astype(int)) == list(range(1, len(ch.levels)+1)))
        all_exact = bool(complete_levels and ordered.exact_match.all())
        row = {"model": model, "repetition": int(rep), "condition": condition,
               "chain_id": chain_id, "levels": len(ch.levels), "completed": int(complete_levels),
               "known_gold_subproperty_chain": int(known_property_chains[chain_id]),
               "all_levels_exact": int(all_exact),
               "all_levels_top1_reference": "", "all_levels_hit_at_1": "",
               "known_subproperty_chain_recovered": "",
               "mean_level_exact": float(g.exact_match.mean())}
        for metric in metric_list:
            row[f"mean_level_{metric}"] = float(g[metric].mean())
        if emb_complete:
            all_top1 = bool(complete_levels and ordered.hit_at_1.all())
            top1_names = ordered.top1_property.tolist()
            recovered = bool(all_top1 and recovered_property_chain(chain_id, top1_names, schema))
            row["all_levels_top1_reference"] = int(all_top1)  # legacy name
            row["all_levels_hit_at_1"] = int(all_top1)
            if known_property_chains[chain_id]:
                row["known_subproperty_chain_recovered"] = int(recovered)
            row["mean_level_recall_at_1"] = row["mean_level_hit_at_1"]
            row["mean_level_recall_at_5"] = row["mean_level_hit_at_5"]
        chain_rows.append(row)
    write_csv(result_path("chain_metrics.csv"), chain_rows)
    cd = pd.DataFrame(chain_rows)
    chain_summaries = []
    for (model, rep, condition), g in cd.groupby(["model", "repetition", "condition"], sort=True):
        row = {"model": model, "repetition": int(rep), "condition": condition,
               "n_chains_with_predictions": len(g),
               "n_known_subproperty_chains": int(g.known_gold_subproperty_chain.sum()),
               "fraction_chains_all_levels_exact": float(g.all_levels_exact.mean()),
               "macro_chain_level_exact": float(g.mean_level_exact.mean())}
        for metric in metric_list:
            row[f"macro_chain_level_{metric}"] = float(g[f"mean_level_{metric}"].mean())
        if emb_complete:
            row["fraction_chains_all_levels_top1"] = float(g.all_levels_hit_at_1.mean())
            row["fraction_chains_all_levels_hit_at_1"] = row["fraction_chains_all_levels_top1"]
            known = g[g.known_gold_subproperty_chain == 1]
            row["known_subproperty_chain_recovery_rate"] = (
                float(pd.to_numeric(known.known_subproperty_chain_recovered).mean())
                if len(known) else "")
        for depth, gd in g.groupby("levels"):
            row[f"depth_{int(depth)}_n"] = len(gd)
            row[f"depth_{int(depth)}_mean_exact"] = float(gd.mean_level_exact.mean())
        chain_summaries.append(row)
    write_csv(result_path("chain_summary.csv"), chain_summaries)
    paired_chain_contrasts(cd, available_metrics)

    # IMPORTANT: only COMPLETELY finished (model, repetition) experiments are
    # used for model/run aggregates, preventing biased partial-run comparisons.
    complete_runs = {(r.model, int(r.repetition)) for r in progress.itertuples()
                     if int(r.complete_run) == 1}
    if not complete_runs:
        print("No complete model/repetition across all chains. Individual metrics saved; "
              "across-run/model reports deferred.")
        return
    main_df = pd.DataFrame(main)
    summary_df = pd.DataFrame(chain_summaries)
    main_full = main_df[main_df.apply(
        lambda r: (r["model"], int(r["repetition"])) in complete_runs, axis=1)].copy()
    chain_full = summary_df[summary_df.apply(
        lambda r: (r["model"], int(r["repetition"])) in complete_runs, axis=1)].copy()

    basic_metrics = ["output_valid_rate", "abstain_rate"] + metric_list + [
        f"unique_pair_macro_{metric}" for metric in metric_list]
    condition_across_runs = mean_sd_bootstrap_summary(
        main_full, ["model", "condition"], basic_metrics,
        "condition_metrics_across_runs.csv")
    chain_metrics = ["fraction_chains_all_levels_exact", "macro_chain_level_exact"]
    chain_metrics += [f"macro_chain_level_{m}" for m in metric_list if m != "exact_match"]
    if emb_complete:
        chain_metrics += ["fraction_chains_all_levels_hit_at_1",
                          "known_subproperty_chain_recovery_rate"]
    mean_sd_bootstrap_summary(chain_full, ["model", "condition"], chain_metrics,
                              "chain_summary_across_runs.csv")

    # Equal weight to each MODEL, regardless of number of API calls or runs.
    model_averages = pd.DataFrame(condition_across_runs)
    across = []
    for (condition, metric), g in model_averages.groupby(["condition", "metric"], sort=True):
        model_values = g["mean"].to_numpy(float)
        across.append({"condition": condition, "metric": metric,
                       "n_models": len(model_values), "n_complete_model_runs": int(g.n_units.sum()),
                       "mean_across_models_equal_weight": float(model_values.mean()),
                       "sd_across_model_means": float(model_values.std(ddof=1))
                       if len(model_values) > 1 else "",
                       "note": "fixed models: descriptive mean, not generalization to all LLMs"})
    write_csv(result_path("condition_metrics_across_models.csv"), across)

    # Same equal-model weighting for the chain summary.
    chain_runs_file = result_path("chain_summary_across_runs.csv")
    chain_avg = pd.read_csv(chain_runs_file)
    chain_across = []
    for (condition, metric), g in chain_avg.groupby(["condition", "metric"], sort=True):
        arr = g["mean"].to_numpy(float)
        chain_across.append({"condition": condition, "metric": metric,
                             "n_models": len(arr), "mean_across_models_equal_weight": float(arr.mean()),
                             "sd_across_model_means": float(arr.std(ddof=1)) if len(arr)>1 else ""})
    write_csv(result_path("chain_summary_across_models.csv"), chain_across)

    pair_bootstrap_contrasts(df, complete_runs, available_metrics)
    print("\n=== Results for COMPLETED model/run combinations ===")
    print(main_full[["model", "repetition", "condition", "exact_match"]
                    + (["hit_at_1", "unique_pair_macro_hit_at_1"] if emb_complete else [])]
          .to_string(index=False))
    print(f"\nComplete model-runs: {len(complete_runs)} / {len(GENERATION_MODELS)*REPETITIONS}")
    print("See condition_metrics_across_runs.csv, condition_metrics_across_models.csv, "
          "paired_unique_pair_across_runs.csv and paired_unique_pair_across_models.csv")


# Fixed generated-property context (C6-C15)
# Unlike C0-C5, the eight parent-context interventions expose a previously generated parent
# property. They are a separate experiment, not a property-free baseline.
# All eight have the SAME previous-level anchor from C2 for a given experiment unit.
# They predict only descendant levels 2..d, and do not feed back their own output
# into deeper levels: this prevents unequal autoregressive error propagation.
EXTENSION_VERSION = "nell-zs-v5-fixed-bidirectional-2026-12-16"
PARENT_ANCHOR_CONDITION = "C2_ordered_independent"
CONTEXT_FACTORS = {
    "C6_parent_name_unconstrained": ("name", "unspecified"),
    "C7_parent_name_definition_unconstrained": ("name_and_definition", "unspecified"),
    "C10_parent_name_subproperty": ("name", "strict_subproperty"),
    "C11_parent_name_definition_subproperty": ("name_and_definition", "strict_subproperty"),
    "C12_parent_name_nonhierarchical": ("name", "no_sub_or_super"),
    "C13_parent_name_definition_nonhierarchical": ("name_and_definition", "no_sub_or_super"),
    "C14_parent_name_superproperty": ("name", "strict_superproperty"),
    "C15_parent_name_definition_superproperty": ("name_and_definition", "strict_superproperty"),
}
CONTEXT_CONDITIONS = tuple(CONTEXT_FACTORS)  # original eight parent-cue arms
CHILD_FACTORS = {
    "C8_child_name_unconstrained": ("name", "unspecified"),
    "C9_child_name_definition_unconstrained": ("name_and_definition", "unspecified"),
}
FIXED_CONDITIONS = CONTEXT_CONDITIONS + tuple(CHILD_FACTORS)
CONTEXT_CONTRASTS = (
    ("C7_parent_name_definition_unconstrained", "C6_parent_name_unconstrained",
     "definition_effect_unspecified"),
    ("C11_parent_name_definition_subproperty", "C10_parent_name_subproperty",
     "definition_effect_strict_subproperty"),
    ("C13_parent_name_definition_nonhierarchical", "C12_parent_name_nonhierarchical",
     "definition_effect_explicit_nonhierarchical"),
    ("C15_parent_name_definition_superproperty", "C14_parent_name_superproperty",
     "definition_effect_strict_superproperty"),
    ("C10_parent_name_subproperty", "C6_parent_name_unconstrained", "subproperty_cue_name_only"),
    ("C11_parent_name_definition_subproperty", "C7_parent_name_definition_unconstrained",
     "subproperty_cue_with_definition"),
    ("C12_parent_name_nonhierarchical", "C6_parent_name_unconstrained",
     "nonhierarchical_cue_name_only"),
    ("C13_parent_name_definition_nonhierarchical", "C7_parent_name_definition_unconstrained",
     "nonhierarchical_cue_with_definition"),
    ("C14_parent_name_superproperty", "C6_parent_name_unconstrained",
     "superproperty_cue_name_only"),
    ("C15_parent_name_definition_superproperty", "C7_parent_name_definition_unconstrained",
     "superproperty_cue_with_definition"),
)
EXT_SYSTEM_INSTRUCTIONS = (
    "You are an ontology-learning researcher. Generate one ORIGINAL, directed, "
    "NON-TAXONOMIC object property relating instances of the specified source "
    "and target classes. Return a concise name and one-sentence definition, "
    "or abstain when an appropriate property cannot be proposed. Class "
    "subclassing does not itself entail object-property subPropertyOf. "
    "You may see ONE previously generated parent-level relationship as "
    "CONTEXT, not as a verified ontology fact or an existing NELL relation. "
    "Follow the requested experimental constraint explicitly, without "
    "inventing instance-level facts. Never return subClassOf or type membership."
)

CHILD_SYSTEM_INSTRUCTIONS = EXT_SYSTEM_INSTRUCTIONS.replace(
    "parent-level relationship", "child-level relationship")


def fixed_system(spec: dict) -> str:
    return CHILD_SYSTEM_INSTRUCTIONS if spec.get("context_direction") == "child" else EXT_SYSTEM_INSTRUCTIONS


class ContextOneProperty(BaseModel):
    model_config = ConfigDict(extra="forbid")
    property_name: str = Field(description="Proposed original property identifier, or empty if abstaining")
    definition: str = Field(description="One-sentence directed relationship definition")
    abstain: bool
    relation_to_parent: Literal["unspecified", "strict_subproperty", "strict_superproperty", "no_sub_or_super"] = Field(
        description="Label the requested experimental relation to the supplied context property; unspecified when no hierarchy constraint is given"
    )


def context_plan(chains: list[Chain], baseline_calls: list[dict], direction: str = "parent") -> list[dict]:
    """One unit = a directed, adjacent upper->lower pair of class pairs.

    The parent property's generation is a dependency, not a gold fact. Thus
    only a prompt TEMPLATE is known in advance. Resolved actual prompts are
    saved verbatim when the parent C2 output has been generated.
    """
    baseline_index = {
        (c["model"], c["repetition"], c["chain_id"], int(c["target_level"])): c
        for c in baseline_calls
        if c["condition"] == PARENT_ANCHOR_CONDITION
    }
    plan = []
    for model in GENERATION_MODELS:
        for rep in range(1, REPETITIONS + 1):
            for chain in chains:
                for level in (chain.levels[1:] if direction == "parent" else chain.levels[:-1]):
                    parent = chain.levels[level.level - 2 if direction == "parent" else level.level]
                    anchor = baseline_index[(model, rep, chain.chain_id, parent.level)]
                    for condition, (definition_mode, cue) in (CONTEXT_FACTORS if direction == "parent" else CHILD_FACTORS).items():
                        spec_id = digest([EXTENSION_VERSION, model, rep, chain.chain_id,
                                          level.level, condition, anchor["call_id"]])
                        plan.append({
                            "spec_id": spec_id, "context_direction": direction, "model": model, "repetition": rep,
                            "chain_id": chain.chain_id, "condition": condition,
                            "target_level": level.level, "parent_level": parent.level,
                            "chain_levels": len(chain.levels),
                            "parent_source_class": parent.source,
                            "parent_target_class": parent.target,
                            "source_class": level.source, "target_class": level.target,
                            "parent_anchor_call_id": anchor["call_id"],
                            "parent_anchor_condition": PARENT_ANCHOR_CONDITION,
                            "definition_mode": definition_mode, "relation_cue": cue,
                            "prompt_requires_generated_parent": True,
                            "request_parameters": model_generation_parameters(model),
                        })
    return plan


def extension_signature(schema: dict, chains: list[Chain]) -> str:
    return digest({"extension": EXTENSION_VERSION,
                   "baseline_experiment_signature": experiment_signature(schema, chains),
                   "conditions": {**CONTEXT_FACTORS, **CHILD_FACTORS}, "system": EXT_SYSTEM_INSTRUCTIONS, "child_system": CHILD_SYSTEM_INSTRUCTIONS})


def write_extension_plan(plan: list[dict], schema: dict, chains: list[Chain]) -> None:
    sig = extension_signature(schema, chains)
    path = result_path("property_context_manifest.json")
    if path.exists() and json.loads(path.read_text()).get("experiment_signature") != sig:
        raise RuntimeError("Incompatible property-context settings in OUTPUT_DIR: use new directory")
    num_edges = sum(len(ch.levels) - 1 for ch in chains)
    edge_truths = [gold_edge_labels(c.levels[i-1], c.levels[i], schema)
                   for c in chains for i in range(1, len(c.levels))]
    manifest = {
        "experiment_signature": sig, "version": EXTENSION_VERSION,
        "n_chains": len(chains), "n_adjacent_edges_per_model_run": num_edges,
        "n_edges_with_known_child_subproperty": sum(x["known_child_subproperty"] for x in edge_truths),
        "n_edges_with_known_child_superproperty": sum(x["known_child_superproperty"] for x in edge_truths),
        "n_edges_with_no_known_sub_or_super": sum(not x["known_any_sub_or_super"] for x in edge_truths),
        "n_conditions": len(CONTEXT_CONDITIONS),
        "models": list(GENERATION_MODELS), "repetitions": REPETITIONS,
        "additional_parent_planned_calls": len(plan),
        "additional_child_planned_calls": 2*num_edges*len(GENERATION_MODELS)*REPETITIONS,
        "baseline_planned_calls": (3*sum(len(c.levels) for c in chains) + 3*len(chains))
                                  * len(GENERATION_MODELS) * REPETITIONS,
        "name_only_vs_definition": "Parent property NAME only vs same name PLUS its model-generated definition; child output always requires a definition",
        "explicit_property_hierarchy_conditions": ["unspecified", "strict_subproperty", "strict_superproperty", "no_sub_or_super"],
        "parent_anchor": "C2 generated property from immediately preceding level, fixed across eight conditions",
        "additional_child_context_conditions": list(CHILD_FACTORS),
        "child_anchor": "C2 generated property from immediately subsequent level, fixed across two conditions",
        "gold_subproperty_strata": (
            "known_child_subproperty: at least one NELL reference child property is "
            "a strict (possibly transitive) subPropertyOf a reference parent property; "
            "no_known_child_subproperty: none of those subPropertyOf assertions is "
            "entailed by the supplied schema. Absence is NOT a verified negative."
        ),
        "data_leakage_policy": "no NELL reference relation IDs, property comments, "
                               "or gold subPropertyOf facts sent to generation API",
        "analyses": "separate descendant-only factorial analysis; complete matched "
                    "eight-condition units; complete model/runs only in across-run aggregates",
        "causal_cautions": "definition and cue are randomized only by deterministic "
                           "within-unit assignments; generated parent name is fixed across conditions; "
                           "different conditions can induce different meanings",
        "models_are_fixed": True,
        "source_schema_sha256": sha256_file(ONTOLOGY_FILE),
        "source_property_chains_sha256": sha256_file(PROPERTY_CHAINS_FILE),
        "source_chain_sha256": sha256_file(CHAINS_FILE),
    }
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    with (result_path("property_context_prompt_preview.jsonl")).open("w", encoding="utf-8") as f:
        for spec in plan:
            # No fake 'exact' prompt preview: the parent's generated content is
            # not yet known. The plan is complete, but prompt is a template.
            f.write(json.dumps({**spec, "user_prompt": "[resolved after C2 parent generation]"},
                               ensure_ascii=False) + "\n")
    write_csv(result_path("property_context_edge_labels.csv"), [
        {"chain_id": c.chain_id, "parent_level": i, "target_level": i + 1,
         "parent_source_class": c.levels[i-1].source, "parent_target_class": c.levels[i-1].target,
         "source_class": c.levels[i].source, "target_class": c.levels[i].target,
         **gold_edge_labels(c.levels[i-1], c.levels[i], schema)}
        for c in chains for i in range(1, len(c.levels))
    ])


def gold_edge_labels(parent: Level, child: Level, schema: dict) -> dict:
    """Computed strictly for output/evaluation, never included in prompts."""
    parr = parent.gold_properties
    carr = child.gold_properties
    pmap = schema["parents"]
    known_sub = [(p_child, p_parent) for p_child in carr for p_parent in parr
                 if reachable_subproperty(p_child, p_parent, pmap)]
    known_super = [(p_child, p_parent) for p_child in carr for p_parent in parr
                   if reachable_subproperty(p_parent, p_child, pmap)]
    direct_sub = [(p_child, p_parent) for p_child, p_parent in known_sub
                  if p_parent in pmap.get(p_child, set())]
    direct_super = [(p_child, p_parent) for p_child, p_parent in known_super
                    if p_child in pmap.get(p_parent, set())]
    return {
        "known_child_subproperty": int(bool(known_sub)),
        "known_child_superproperty": int(bool(known_super)),
        "known_any_sub_or_super": int(bool(known_sub or known_super)),
        "known_direct_child_subproperty": int(bool(direct_sub)),
        "known_direct_child_superproperty": int(bool(direct_super)),
        "gold_edge_stratum": "known_child_subproperty" if known_sub
                             else "no_known_child_subproperty",
        "gold_any_link_stratum": "known_any_sub_or_super" if (known_sub or known_super)
                                 else "no_known_sub_or_super",
        "gold_reverse_stratum": "known_child_superproperty" if known_super
                                else "no_known_child_superproperty",
        "gold_both_directions_stratum": (
            "known_both" if known_sub and known_super else
            "known_child_subproperty_only" if known_sub else
            "known_child_superproperty_only" if known_super else "no_known_link"),
        "n_known_subproperty_pairs": len(known_sub),
        "n_known_superproperty_pairs": len(known_super),
        "gold_child_subproperty_pairs": known_sub,
        "gold_child_superproperty_pairs": known_super,
    }


def build_extension_prompt(spec: dict, chain: Chain,
                           parent_name: str, parent_definition: str) -> str:
    definition_mode = spec["definition_mode"]
    cue = spec["relation_cue"]
    level = chain.levels[int(spec["target_level"]) - 1]
    parent = chain.levels[int(spec["parent_level"]) - 1]
    lines = [
        "Generate ONE ORIGINAL directed, non-taxonomic object property for the TARGET pair.",
        "The source and target hierarchy paths below are each GENERAL -> SPECIFIC;",
        "every successive class is an explicit subclass of the preceding class.",
        "Source class hierarchy: " + " -> ".join(l.source for l in chain.levels),
        "Target class hierarchy: " + " -> ".join(l.target for l in chain.levels),
        f"PREVIOUS (PARENT) CLASS PAIR: {parent.source} -> {parent.target}",
        f"TARGET (CHILD) CLASS PAIR: {level.source} -> {level.target}",
        "The following parent property was generated independently by an LLM;",
        "it is neither a gold label nor an externally verified ontology axiom.",
        "Previously generated parent property name: " + parent_name,
    ]
    if definition_mode == "name_and_definition":
        lines.append("Previously generated parent property definition: " + parent_definition)
    if cue == "unspecified":
        lines += ["RELATION CUE: unspecified.",
                  "No subPropertyOf relation between this property and the supplied "
                  "parent property is asserted. Do not infer one solely from class subclassing."]
    elif cue == "strict_subproperty":
        lines += ["RELATION CUE: explicit experimental STRICT subPropertyOf requirement.",
                  "For this prompt, propose a child property whose intended meaning "
                  "is strictly narrower than the supplied parent property, "
                  "such that YOUR NEW property would be a subPropertyOf the supplied "
                  "parent property. This is an EXPERIMENTAL CONSTRAINT, not a "
                  "claim that such a relation already exists in NELL."]
    elif cue == "strict_superproperty":
        lines += ["RELATION CUE: explicit experimental STRICT superPropertyOf requirement.",
                  "For this prompt, propose a child-level property whose intended meaning "
                  "is STRICTLY BROADER than the supplied parent-level property, "
                  "such that YOUR NEW property would be a superPropertyOf the "
                  "supplied parent property. This may run counter to class "
                  "specificity; obey only if semantically plausible, otherwise abstain. "
                  "This is an EXPERIMENTAL CONSTRAINT, not a NELL assertion."]
    elif cue == "no_sub_or_super":
        lines += ["RELATION CUE: explicit experimental NON-HIERARCHICAL requirement.",
                  "For this prompt, propose a child property whose intended meaning "
                  "is neither a subPropertyOf nor a superPropertyOf the supplied "
                  "parent property. Do not assert either hierarchy relation. "
                  "This is an EXPERIMENTAL CONSTRAINT, not a verified claim "
                  "about NELL's open-world ontology."]
    else:
        raise ValueError(cue)
    lines += ["Return a short property_name, a one-sentence definition and abstain flag.",
              "The output field relation_to_parent refers to the supplied context property. Set it exactly to: " + cue + ".",
              "If no useful relationship can satisfy the condition, abstain=true "
              "and leave the property_name and definition empty."]
    prompt = "\n".join(lines)
    if spec.get("context_direction") == "child":
        assert cue == "unspecified"
        prompt = (prompt.replace("PREVIOUS (PARENT) CLASS PAIR", "SUBSEQUENT (CHILD) CLASS PAIR")
                  .replace("TARGET (CHILD) CLASS PAIR", "TARGET (PARENT) CLASS PAIR")
                  .replace("following parent property", "following child-level property")
                  .replace("Previously generated parent property", "Independently generated child-level property")
                  .replace("parent property is asserted", "child-level property is asserted"))
    return prompt


def extension_anchor_cache(baseline_calls: list[dict]) -> dict[str, dict]:
    allowed = {c["call_id"] for c in baseline_calls if c["condition"] == PARENT_ANCHOR_CONDITION}
    found: dict[str, dict] = {}
    for record in read_jsonl(result_path("generation_cache.jsonl")):
        if record.get("call_id") in allowed and record.get("status") == "ok":
            found[record["call_id"]] = record
    return found


def resolve_extension_spec(spec: dict, chain: Chain, parent_record: dict | None) -> dict | None:
    """None means anchor is PENDING; blocked means anchor abstained/invalid.

    Blocked children receive zero outcomes in the intention-to-treat analysis.
    They are excluded from the conditional-on-usable-parent analysis.
    """
    if parent_record is None:
        return None
    obj = parent_record.get("data") or {}
    name = str(obj.get("property_name", "") or "").strip()
    definition = str(obj.get("definition", "") or "").strip()
    usable = bool(name and definition and not obj.get("abstain", False))
    params = spec["request_parameters"]
    # Include whole model-derived parent context in the key, including a withheld
    # definition, to ensure correct provenance and reproducibility.
    prompt = build_extension_prompt(spec, chain, name, definition) if usable else ""
    key = digest([EXTENSION_VERSION, spec["spec_id"], name, definition,
                  fixed_system(spec), prompt, params])
    base = {**spec, "call_id": key, "joint": False,
            "system_instructions": fixed_system(spec),
            "anchor_property_name": name, "anchor_property_definition": definition,
            "anchor_response_id": parent_record.get("response_id", ""),
            "anchor_usable": int(usable)}
    if not usable:
        return {**base, "status": "blocked_parent", "user_prompt": "",
                "block_reason": "context C2 property abstained or missing name/definition"}
    return {**base, "status": "pending", "user_prompt": prompt}


def extension_openai(client, spec: dict) -> dict:
    """Use the common request helper for fixed generated-property context."""
    return api_response(spec["model"], spec["user_prompt"], spec["system_instructions"],
                        ContextOneProperty, spec["request_parameters"], client)


def extension_cache_latest() -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for record in read_jsonl(result_path("property_context_generation_cache.jsonl")):
        key = record.get("call_id")
        if key and (key not in latest or record.get("status") == "ok"
                    or latest[key].get("status") != "ok"):
            latest[key] = record
    return latest


def prepare_extension_calls(plan: list[dict], chains: list[Chain],
                            baseline_calls: list[dict]) -> tuple[list[dict], list[dict]]:
    anchor_cache = extension_anchor_cache(baseline_calls)
    chain_index = {c.chain_id: c for c in chains}
    pending_anchors = []
    resolved = []
    for spec in plan:
        anchor = anchor_cache.get(spec["parent_anchor_call_id"])
        record = resolve_extension_spec(spec, chain_index[spec["chain_id"]], anchor)
        if record is None:
            pending_anchors.append(spec)
        else:
            resolved.append(record)
    # Actual prompts, not templates, are saved once their dependency is resolved.
    with (result_path("property_context_resolved_prompts.jsonl")).open(
            "w", encoding="utf-8") as f:
        for c in resolved:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    write_csv(result_path("property_context_pending_anchors.csv"), pending_anchors)
    return resolved, pending_anchors


def execute_extension_calls(resolved: list[dict]) -> None:
    cache_path = result_path("property_context_generation_cache.jsonl")
    done = {k for k, v in extension_cache_latest().items()
            if v.get("status") in {"ok", "blocked_parent"}}
    missing = [c for c in resolved if c["call_id"] not in done]
    blocked = [c for c in missing if c["status"] == "blocked_parent"]
    for c in blocked:
        # Deterministically record blocked outputs to keep denominators honest.
        append_jsonl(cache_path, {**c, "completed_utc": datetime.now(timezone.utc).isoformat(),
                                 "usage": {}, "data": {}, "raw_output_text": ""})
    executable = [c for c in missing if c["status"] == "pending"]
    print(f"Context-extension: {len(resolved)} dependencies resolved, "
          f"{len(blocked)} blocked parents recorded, {len(executable)} calls remaining")
    if not RUN_PROPERTY_CONTEXT_GENERATION:
        print("DRY RUN: context-generation disabled. See property_context_resolved_prompts.jsonl")
        return
    limit = len(executable) if PROPERTY_CONTEXT_MAX_API_CALLS_PER_EXECUTION is None \
            else min(PROPERTY_CONTEXT_MAX_API_CALLS_PER_EXECUTION, len(executable))

    def work(spec):
        result = extension_openai(worker_client(), spec)
        row = {**{k: v for k, v in spec.items() if k != "status"},
               "completed_utc": datetime.now(timezone.utc).isoformat(), **result}
        append_jsonl(cache_path, row)
        return result

    print(f"Fixed-context execution: up to {MAX_WORKERS} workers")
    for i, (spec, result) in enumerate(parallel_results(executable[:limit], work), 1):
        print(f"[PROPERTY {i}/{limit}] {spec['model']} rep={spec['repetition']} "
              f"{spec['chain_id']} child={spec['target_level']} "
              f"{spec['condition']} => {result['status']}")
        if result["status"] == "error" and any(x in result.get("error", "").lower() for x in
                                                  ("unsupported parameter", "does not exist",
                                                   "model_not_found")):
            raise RuntimeError("Extension API config unsupported. Error saved: " + result["error"])
    if limit < len(executable):
        print(f"Property-context call cap reached; {len(executable)-limit} still require API calls")


def export_extension_prompt_responses(resolved: list[dict]) -> None:
    latest = extension_cache_latest()
    path = result_path("property_context_prompt_response_pairs.jsonl")
    usage = []
    with path.open("w", encoding="utf-8") as f:
        for spec in resolved:
            result = latest.get(spec["call_id"])
            if not result:
                continue
            tokens = result.get("usage") or {}
            usage.append({"call_id": spec["call_id"], "spec_id": spec["spec_id"],
                          "model": spec["model"], "repetition": spec["repetition"],
                          "chain_id": spec["chain_id"], "level": spec["target_level"],
                          "condition": spec["condition"], "status": result["status"],
                          "input_tokens": tokens.get("input_tokens", 0),
                          "output_tokens": tokens.get("output_tokens", 0),
                          "error": result.get("error", "")})
            if result["status"] not in {"ok", "blocked_parent"}:
                continue
            f.write(json.dumps({
                **spec, "status": result["status"],
                "parsed_output": result.get("data", {}),
                "raw_output_text": result.get("raw_output_text", ""),
                "raw_api_response": result.get("raw_api_response", None),
                "response_id": result.get("response_id", ""),
                "usage": tokens,
                "completed_utc": result.get("completed_utc", ""),
            }, ensure_ascii=False) + "\n")
    write_csv(result_path("property_context_api_usage.csv"), usage)


def flatten_extension_predictions(resolved: list[dict], chains: list[Chain],
                                  schema: dict) -> list[dict]:
    latest = extension_cache_latest()
    by_chain = {c.chain_id: c for c in chains}
    rows = []
    for spec in resolved:
        record = latest.get(spec["call_id"])
        if not record or record.get("status") not in {"ok", "blocked_parent"}:
            continue
        child = by_chain[spec["chain_id"]].levels[int(spec["target_level"]) - 1]
        parent = by_chain[spec["chain_id"]].levels[int(spec["parent_level"]) - 1]
        obj = record.get("data") or {}
        good_structure = (record["status"] == "ok" and
                          all(k in obj for k in ("property_name", "definition",
                                                  "abstain", "relation_to_parent")) and
                          obj.get("relation_to_parent") == spec["relation_cue"])
        call = {**spec, "target_level": spec["target_level"]}
        row = prediction_row(call, child, obj, good_structure, record)
        row.update({
            "spec_id": spec["spec_id"], "extension_status": record["status"],
            "parent_anchor_call_id": spec["parent_anchor_call_id"],
            "anchor_response_id": spec.get("anchor_response_id", ""),
            "parent_level": spec["parent_level"],
            "context_direction": spec.get("context_direction", "parent"),
            "context_level": spec["parent_level"],
            "parent_source_class": parent.source, "parent_target_class": parent.target,
            "context_source_class": parent.source, "context_target_class": parent.target,
            "anchor_property_name": spec["anchor_property_name"],
            "anchor_property_definition": spec["anchor_property_definition"],
            "anchor_usable": int(spec["anchor_usable"]),
            "definition_mode": spec["definition_mode"],
            "definition_exposed": int(spec["definition_mode"] == "name_and_definition"),
            "relation_cue": spec["relation_cue"],
            "model_reported_relation": obj.get("relation_to_parent", ""),
            **(gold_edge_labels(parent, child, schema) if spec.get("context_direction") != "child" else gold_edge_labels(child, parent, schema)),
        })
        rows.append(row)
    write_csv(result_path("property_context_predictions.csv"), rows)
    return rows


def extension_text_ablation_metrics(rows: list[dict], schema: dict) -> None:
    """Diagnostic: independently retrieve NELL references from generated NAME
    alone versus generated DEFINITION alone (vs original name+definition).

    This tests whether an output definition is informative for reference
    retrieval; it does NOT prove it is semantically correct or that a formal
    subPropertyOf holds. The prompt-level definition manipulation remains the
    primary causal factor.
    """
    props = schema["properties"]
    ref_texts = [reference_embedding_text(p, schema) for p in props]
    valid = [r for r in rows if int(r["valid_output"]) and not int(r["abstained"])]
    name_texts = {r["call_id"]: f"Property: {r['generated_property']}." for r in valid}
    def_texts = {r["call_id"]: f"Definition: {r['generated_definition']}" for r in valid}
    cache = EmbeddingCache(result_path("embeddings.sqlite"))
    try:
        if valid:
            ensure_embeddings(cache, ref_texts + list(name_texts.values()) + list(def_texts.values()))
        ready = bool(valid) and all(cache.get(EMBEDDING_MODEL, t) is not None
                                    for t in ref_texts + list(name_texts.values()) + list(def_texts.values()))
        if ready:
            ref_matrix = np.vstack([cache.get(EMBEDDING_MODEL, t) for t in ref_texts])
            prop_index = {p:i for i,p in enumerate(props)}
        for row in rows:
            row["text_ablation_embedding_evaluated"] = int(ready)
            for key in ("name_only_hit_at_1", "name_only_hit_at_5", "name_only_mrr",
                        "definition_only_hit_at_1", "definition_only_hit_at_5",
                        "definition_only_mrr", "full_minus_name_only_hit_at_1",
                        "full_minus_name_only_hit_at_5"):
                row[key] = ""
            if not ready:
                continue
            active = bool(int(row["valid_output"]) and not int(row["abstained"]))
            if not active:
                row.update({key: 0.0 for key in (
                    "name_only_hit_at_1", "name_only_hit_at_5", "name_only_mrr",
                    "definition_only_hit_at_1", "definition_only_hit_at_5",
                    "definition_only_mrr", "full_minus_name_only_hit_at_1",
                    "full_minus_name_only_hit_at_5")})
                continue
            gold_indices = [prop_index[p] for p in row["gold_properties"] if p in prop_index]
            for prefix, source in (("name_only", name_texts), ("definition_only", def_texts)):
                vec = cache.get(EMBEDDING_MODEL, source[row["call_id"]])
                ranked = np.argsort(-(ref_matrix @ vec), kind="stable")
                positions = np.empty(len(props), dtype=int)
                positions[ranked] = np.arange(1, len(props)+1)
                best_rank = min((int(positions[j]) for j in gold_indices), default=len(props)+1)
                row[f"{prefix}_hit_at_1"] = int(best_rank == 1)
                row[f"{prefix}_hit_at_5"] = int(best_rank <= 5)
                row[f"{prefix}_mrr"] = (1.0 / best_rank) if gold_indices else 0.0
            row["full_minus_name_only_hit_at_1"] = (
                float(row["hit_at_1"]) - float(row["name_only_hit_at_1"]))
            row["full_minus_name_only_hit_at_5"] = (
                float(row["hit_at_5"]) - float(row["name_only_hit_at_5"]))
    finally:
        cache.close()


def evaluate_extension_rows(preds: list[dict], chains: list[Chain], schema: dict,
                            baseline_evaluated: list[dict]) -> list[dict]:
    if not preds:
        return []
    evaluated = evaluate_predictions(preds, chains, schema,
                                     output_filename="property_context_reference_evaluation.csv")
    anchor_lookup = {(r["model"], int(r["repetition"]), r["chain_id"], int(r["level"])): r
                     for r in baseline_evaluated if r["condition"] == PARENT_ANCHOR_CONDITION}
    for r in evaluated:
        k = (r["model"], int(r["repetition"]), r["chain_id"], int(r["parent_level"]))
        anchor = anchor_lookup.get(k, {})
        a_top1 = anchor.get("top1_property", "")
        c_top1 = r.get("top1_property", "")
        emb_complete = bool(r.get("embedding_evaluated") == 1)
        emb_good = bool(a_top1 and c_top1 and emb_complete)
        r["anchor_top1_property"] = a_top1
        r["anchor_hit_at_1"] = anchor.get("hit_at_1", "")
        # Invalid/abstaining/blocked predictions count as ZERO whenever global
        # retrieval is available; never silently drop them from ITT means.
        r["retrieved_child_subproperty_parent_top1"] = (
            int(reachable_subproperty(c_top1, a_top1, schema["parents"]))
            if emb_good else (0 if emb_complete else ""))
        r["retrieved_child_superproperty_parent_top1"] = (
            int(reachable_subproperty(a_top1, c_top1, schema["parents"]))
            if emb_good else (0 if emb_complete else ""))
        r["retrieved_either_sub_or_super_top1"] = (
            int(bool(r["retrieved_child_subproperty_parent_top1"] or
                     r["retrieved_child_superproperty_parent_top1"]))
            if emb_good else (0 if emb_complete else ""))
        r["both_top1_reference_recovered"] = (
            int(int(r["hit_at_1"]) == 1 and int(anchor["hit_at_1"]) == 1)
            if emb_good and anchor.get("hit_at_1") not in (None, "")
            else (0 if emb_complete else ""))
    extension_text_ablation_metrics(evaluated, schema)
    write_csv(result_path("property_context_reference_evaluation.csv"), evaluated)
    return evaluated


def extension_complete_units(df: pd.DataFrame) -> set[tuple[str, int, str, int]]:
    out = set()
    if df.empty:
        return out
    for (model, rep, chain_id, level), g in df.groupby(
            ["model", "repetition", "chain_id", "level"], sort=False):
        actual = g.condition.tolist()
        if len(actual) == len(CONTEXT_CONDITIONS) and set(actual) == set(CONTEXT_CONDITIONS):
            out.add((str(model), int(rep), str(chain_id), int(level)))
    return out


def context_progress_report(plan: list[dict], evaluated: list[dict],
                            matched: set[tuple[str, int, str, int]]) -> tuple[pd.DataFrame, set]:
    records = []
    for model in GENERATION_MODELS:
        for rep in range(1, REPETITIONS + 1):
            all_sp = [p for p in plan if p["model"] == model and p["repetition"] == rep]
            finished = [k for k in matched if k[0] == model and k[1] == rep]
            blocked = [r for r in evaluated if r["model"] == model
                       and int(r["repetition"]) == rep and r["extension_status"] == "blocked_parent"]
            n_edges = len(all_sp) // len(CONTEXT_CONDITIONS)
            records.append({"model": model, "repetition": rep,
                            "expected_adjacent_edges": n_edges,
                            "complete_eight_condition_edges": len(finished),
                            "blocked_parent_predictions": len(blocked),
                            "complete_extension_run": int(len(finished) == n_edges),
                            "n_expected_intervention_calls": len(all_sp),
                            "n_results_or_blocked": len([r for r in evaluated
                                if r["model"] == model and int(r["repetition"]) == rep])})
    write_csv(result_path("property_context_run_completion.csv"), records)
    prog = pd.DataFrame(records)
    full = {(r.model, int(r.repetition)) for r in prog.itertuples()
            if int(r.complete_extension_run) == 1}
    return prog, full


def _context_pair_metric(g: pd.DataFrame, metric: str) -> float:
    return float(g.groupby(["source_uri", "target_uri"])[metric].mean().mean())


# Cache the same condition/metric pivot across paired contrasts.
# Retain the original pairing and aggregation rules.
_CONTEXT_PIVOT_CACHE = {"frame": None, "pivots": {}}
def context_paired_differences(df: pd.DataFrame, a: str, b: str,
                               metric: str, groupkeys: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    global _CONTEXT_PIVOT_CACHE
    if _CONTEXT_PIVOT_CACHE["frame"] is not df:
        _CONTEXT_PIVOT_CACHE = {"frame": df, "pivots": {}}
    index_key = (metric, tuple(groupkeys))
    pvt = _CONTEXT_PIVOT_CACHE["pivots"].get(index_key)
    if pvt is None:
        pvt = df.pivot_table(index=groupkeys, columns="condition", values=metric,
                             aggfunc="first")
        _CONTEXT_PIVOT_CACHE["pivots"][index_key] = pvt
    if a not in pvt.columns or b not in pvt.columns:
        return pd.DataFrame(), pd.DataFrame()
    matched = pvt[[a, b]].dropna().reset_index()
    if matched.empty:
        return pd.DataFrame(), pd.DataFrame()
    matched["difference"] = matched[a] - matched[b]
    distinct = matched.groupby(["model", "repetition", "source_uri", "target_uri"],
                               as_index=False).difference.mean()
    return matched, distinct


def summarize_directional_strata(df: pd.DataFrame, metrics: tuple[str, ...],
                                complete_runs: set[tuple[str, int]]) -> None:
    """Gold-stratified results for sub, super, and either-direction links.

    This is intentionally NOT a negative ground-truth classifier: every
    'no_known_*' status simply means no NELL subPropertyOf path is recorded.
    """
    stratum_columns = (
        "gold_edge_stratum", "gold_reverse_stratum", "gold_any_link_stratum",
    )
    group_keys = ["model", "repetition", "chain_id", "level", "source_uri", "target_uri"]
    rows, contrasts = [], []
    for population in ("conditional_usable_parent", "all_units_including_blocked"):
        pop = df[df.anchor_usable == 1] if population.startswith("conditional") else df
        for status_col in stratum_columns:
            for (model, rep, status, condition), g in pop.groupby(
                    ["model", "repetition", status_col, "condition"], sort=True):
                row = {"model": model, "repetition": int(rep), "population": population,
                       "stratum_type": status_col, "stratum": status,
                       "condition": condition, "n_occurrences": len(g),
                       "n_unique_pairs": g[["source_uri", "target_uri"]].drop_duplicates().shape[0],
                       "abstain_rate": float(g.abstained.mean())}
                for metric in metrics:
                    row[metric] = float(g[metric].mean()) if g[metric].notna().any() else ""
                    row["unique_pair_macro_" + metric] = (
                        _context_pair_metric(g, metric) if g[metric].notna().any() else "")
                rows.append(row)
            for status, g in pop.groupby(status_col, sort=True):
                for a, b, contrast_id in CONTEXT_CONTRASTS:
                    for metric in metrics:
                        occurrence, unique_pairs = context_paired_differences(
                            g, a, b, metric, group_keys)
                        if occurrence.empty:
                            continue
                        for (model, rep), q in occurrence.groupby(["model", "repetition"], sort=True):
                            u = unique_pairs[(unique_pairs.model == model) &
                                             (unique_pairs.repetition == rep)]
                            if u.empty:
                                continue
                            contrasts.append({
                                "model": model, "repetition": int(rep), "population": population,
                                "stratum_type": status_col, "stratum": status,
                                "contrast": contrast_id, "evaluation_metric": metric,
                                "n_occurrences": len(q), "n_unique_pairs": len(u),
                                "mean_occurrence_difference": float(q.difference.mean()),
                                "mean_unique_pair_difference": float(u.difference.mean()),
                            })
    write_csv(result_path("property_context_directional_strata_metrics.csv"), rows)
    write_csv(result_path("property_context_directional_strata_contrasts.csv"), contrasts)
    if not complete_runs:
        return
    if rows:
        rdf = pd.DataFrame(rows)
        rdf = rdf[rdf.apply(lambda r: (r["model"], int(r["repetition"])) in complete_runs, axis=1)]
        mean_sd_bootstrap_summary(
            rdf, ["model", "population", "stratum_type", "stratum", "condition"],
            [m for metric in metrics for m in (metric, "unique_pair_macro_" + metric)],
            "property_context_directional_metrics_across_runs.csv", subject="complete_runs")
        make_equal_model_means(
            result_path("property_context_directional_metrics_across_runs.csv"),
            ["population", "stratum_type", "stratum", "condition"],
            result_path("property_context_directional_metrics_across_models.csv"))
    if contrasts:
        cdf = pd.DataFrame(contrasts)
        cdf = cdf[cdf.apply(lambda r: (r["model"], int(r["repetition"])) in complete_runs, axis=1)]
        mean_sd_bootstrap_summary(
            cdf, ["model", "population", "stratum_type", "stratum", "contrast", "evaluation_metric"],
            ["mean_occurrence_difference", "mean_unique_pair_difference"],
            "property_context_directional_contrasts_across_runs.csv", subject="complete_runs")
        make_equal_model_means(
            result_path("property_context_directional_contrasts_across_runs.csv"),
            ["population", "stratum_type", "stratum", "contrast", "evaluation_metric"],
            result_path("property_context_directional_contrasts_across_models.csv"))


def make_equal_model_means(from_file: Path, columns: list[str], to_file: Path) -> None:
    """Descriptive equal model weight, leaving within-run uncertainty separate."""
    df = pd.read_csv(from_file)
    out = []
    for keys, g in df.groupby(columns + ["metric"], sort=True):
        vals = pd.to_numeric(g["mean"], errors="coerce").dropna().to_numpy(float)
        if len(vals) == 0:
            continue
        out.append({**dict(zip(columns + ["metric"], keys)),
                    "n_models": len(vals), "n_complete_model_runs": int(g.n_units.sum()),
                    "mean_across_models_equal_weight": float(vals.mean()),
                    "sd_across_model_means": float(vals.std(ddof=1)) if len(vals)>1 else "",
                    "note": "fixed-model descriptive comparison; do not infer generalization to all models"})
    write_csv(to_file, out)


def summarize_extension(evaluated: list[dict], plan: list[dict],
                        baseline_evaluated: list[dict], chains: list[Chain]) -> None:
    if not evaluated:
        print("No context predictions; extension summary deferred")
        return
    df = pd.DataFrame(evaluated)
    for c in ["repetition", "level", "anchor_usable", "abstained", "valid_output",
              "known_child_subproperty", "known_child_superproperty", "embedding_evaluated"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    matched = extension_complete_units(df)
    _, complete_runs = context_progress_report(plan, evaluated, matched)
    if not matched:
        print("No complete eight-condition descendant units yet; extension comparisons deferred")
        return
    df = df[df.apply(lambda r: (r["model"], int(r["repetition"]), r["chain_id"],
                                int(r["level"])) in matched, axis=1)].copy()
    emb_ready = bool(df.embedding_evaluated.min() == 1)
    metrics = tuple(METRICS) if emb_ready else ("exact_match",)
    if emb_ready:
        metrics += ("retrieved_child_subproperty_parent_top1",
                    "retrieved_child_superproperty_parent_top1", "retrieved_either_sub_or_super_top1",
                    "both_top1_reference_recovered")
    if "text_ablation_embedding_evaluated" in df and (
            df.text_ablation_embedding_evaluated.min() == 1):
        metrics += ("name_only_hit_at_1", "name_only_hit_at_5", "name_only_mrr",
                    "definition_only_hit_at_1", "definition_only_hit_at_5",
                    "definition_only_mrr", "full_minus_name_only_hit_at_1",
                    "full_minus_name_only_hit_at_5")
    for metric in metrics:
        df[metric] = pd.to_numeric(df[metric], errors="coerce")
    summarize_directional_strata(df, metrics, complete_runs)

    # Primary conditional analysis (parent had a usable generated relationship),
    # plus ITT where blocked parents score zero. Both have paired denominators.
    summary_rows = []
    for population in ("conditional_usable_parent", "all_units_including_blocked"):
        pop = df[df.anchor_usable == 1] if population.startswith("conditional") else df
        for (model, rep, cue, exposed, cond, stratum), g in pop.groupby(
                ["model", "repetition", "relation_cue", "definition_exposed",
                 "condition", "gold_edge_stratum"], sort=True):
            base = {"population": population, "model": model, "repetition": int(rep),
                    "relation_cue": cue, "definition_exposed": int(exposed),
                    "condition": cond, "gold_edge_stratum": stratum,
                    "n_occurrences": len(g), "n_chains": g.chain_id.nunique(),
                    "n_unique_pairs": g[["source_uri", "target_uri"]].drop_duplicates().shape[0],
                    "valid_output_rate": float(g.valid_output.mean()),
                    "abstain_rate": float(g.abstained.mean()),
                    "usable_parent_rate": float(g.anchor_usable.mean())}
            for m in metrics:
                base[m] = float(g[m].mean()) if g[m].notna().any() else ""
                base["unique_pair_macro_" + m] = (
                    _context_pair_metric(g, m) if g[m].notna().any() else "")
            summary_rows.append(base)
    write_csv(result_path("property_context_condition_metrics.csv"), summary_rows)

    # Define contrasts fully within identical model/run/chain/target-level units.
    # Gold status is measured *before*, from the reference ontology only.
    contrasts = []
    groupkeys = ["model", "repetition", "chain_id", "level", "source_uri", "target_uri"]
    for population in ("conditional_usable_parent", "all_units_including_blocked"):
        for stratum in ("known_child_subproperty", "no_known_child_subproperty", "all_gold_edges"):
            subset = df if population == "all_units_including_blocked" else df[df.anchor_usable == 1]
            if stratum != "all_gold_edges":
                subset = subset[subset.gold_edge_stratum == stratum]
            if subset.empty:
                continue
            for left, right, cid in CONTEXT_CONTRASTS:
                for metric in metrics:
                    occur, uniq = context_paired_differences(subset, left, right, metric, groupkeys)
                    if occur.empty:
                        continue
                    for (model, rep), g in occur.groupby(["model", "repetition"], sort=True):
                        u = uniq[(uniq.model == model) & (uniq.repetition == rep)]
                        # Separate chain and unique-pair weighting; exploratory
                        # single-run CIs are NOT misrepresented as independent runs.
                        diffs = u.difference.dropna().to_numpy(float)
                        if len(diffs) == 0:
                            continue
                        rng = np.random.default_rng(int(digest([
                            RANDOM_SEED, population, stratum, cid, metric,
                            model, int(rep), "context-pair-bootstrap"]), 16))
                        lo, hi = bootstrap_mean_ci(diffs, rng)
                        contrasts.append({"population": population, "gold_edge_stratum": stratum,
                                          "model": model, "repetition": int(rep),
                                          "contrast": cid, "condition_a": left, "condition_b": right,
                                          "metric": metric, "n_edge_occurrences": len(g),
                                          "n_unique_pairs": len(diffs),
                                          "occurrence_weighted_difference": float(g.difference.mean()),
                                          "unique_pair_macro_difference": float(diffs.mean()),
                                          "pair_bootstrap_ci_2_5": lo, "pair_bootstrap_ci_97_5": hi,
                                          "note": "within-unit paired; shared and overlapping hierarchy contexts remain"})
    write_csv(result_path("property_context_paired_contrasts.csv"), contrasts)

    # A clean comparison to the original C2 child-level control tests whether
    # including parent property information is useful at all.
    base = pd.DataFrame([r for r in baseline_evaluated
                         if r["condition"] == PARENT_ANCHOR_CONDITION])
    baselines = []
    if not base.empty:
        for metric in tuple(m for m in METRICS if m in df.columns):
            left_cols = ["model", "repetition", "chain_id", "level", "source_uri", "target_uri",
                         "gold_edge_stratum", "condition", "anchor_usable", metric]
            child = df[df.anchor_usable == 1][left_cols].copy()
            bb = base[["model", "repetition", "chain_id", "level", metric]].copy()
            bb["level"] = pd.to_numeric(bb["level"]).astype(int)
            bb["repetition"] = pd.to_numeric(bb["repetition"]).astype(int)
            child = child.merge(bb, on=["model", "repetition", "chain_id", "level"],
                                suffixes=("_context", "_C2"), how="inner")
            for (model, rep, cond, stratum), g in child.groupby(
                    ["model", "repetition", "condition", "gold_edge_stratum"], sort=True):
                x = pd.to_numeric(g[metric + "_context"], errors="coerce")
                y = pd.to_numeric(g[metric + "_C2"], errors="coerce")
                valid = x.notna() & y.notna()
                if not valid.any():
                    continue
                paired = g[valid].copy()
                paired["delta"] = (x[valid] - y[valid]).to_numpy()
                uniq = paired.groupby(["source_uri", "target_uri"]).delta.mean()
                baselines.append({"model": model, "repetition": int(rep),
                                  "condition": cond, "baseline_condition": "C2_target_level",
                                  "gold_edge_stratum": stratum, "metric": metric,
                                  "n_edges": len(paired), "n_unique_pairs": len(uniq),
                                  "difference_vs_C2_occurrence": float(paired.delta.mean()),
                                  "difference_vs_C2_unique_pair_macro": float(uniq.mean())})
    write_csv(result_path("property_context_vs_C2_baseline.csv"), baselines)
    if complete_runs and baselines:
        bdf = pd.DataFrame(baselines).rename(columns={"metric": "evaluation_metric"})
        bdf = bdf[bdf.apply(
            lambda r: (r["model"], int(r["repetition"])) in complete_runs, axis=1)]
        if not bdf.empty:
            mean_sd_bootstrap_summary(
                bdf, ["model", "condition", "gold_edge_stratum", "evaluation_metric"],
                ["difference_vs_C2_occurrence", "difference_vs_C2_unique_pair_macro"],
                "property_context_vs_C2_across_runs.csv", subject="complete_runs")
            make_equal_model_means(
                result_path("property_context_vs_C2_across_runs.csv"),
                ["condition", "gold_edge_stratum", "evaluation_metric"],
                result_path("property_context_vs_C2_across_models.csv"))

    # Cross-run summaries are gated on FULL completed extension runs, ensuring
    # all eight conditions and all expected descendant levels are present.
    sum_full = pd.DataFrame(summary_rows)
    ct_full = pd.DataFrame(contrasts)
    if complete_runs and not sum_full.empty:
        sum_full = sum_full[sum_full.apply(
            lambda r: (r["model"], int(r["repetition"])) in complete_runs, axis=1)]
        metric_cols = [m for m in metrics] + ["unique_pair_macro_" + m for m in metrics]
        mean_sd_bootstrap_summary(
            sum_full, ["model", "population", "gold_edge_stratum", "condition",
                       "relation_cue", "definition_exposed"], metric_cols,
            "property_context_metrics_across_runs.csv", subject="complete_runs")
        per_model = pd.read_csv(result_path("property_context_metrics_across_runs.csv"))
        across = []
        if not per_model.empty:
            for keys, g in per_model.groupby(["population", "gold_edge_stratum", "condition",
                                              "relation_cue", "definition_exposed", "metric"]):
                cols = ["population", "gold_edge_stratum", "condition", "relation_cue",
                        "definition_exposed", "metric"]
                arr = g["mean"].to_numpy(float)
                across.append({**dict(zip(cols, keys)), "n_models": len(arr),
                               "n_complete_model_runs": int(g.n_units.sum()),
                               "mean_across_models_equal_weight": float(arr.mean()),
                               "sd_across_model_means": float(arr.std(ddof=1)) if len(arr)>1 else "",
                               "note": "fixed-model descriptive average, not a random model sample"})
        write_csv(result_path("property_context_metrics_across_models.csv"), across)
        if not ct_full.empty:
            ct_full = ct_full[ct_full.apply(
                lambda r: (r["model"], int(r["repetition"])) in complete_runs, axis=1)]
            ct_full = ct_full.rename(columns={"metric": "evaluation_metric"})
            mean_sd_bootstrap_summary(
                ct_full, ["model", "population", "gold_edge_stratum", "contrast", "evaluation_metric"],
                ["occurrence_weighted_difference", "unique_pair_macro_difference"],
                "property_context_contrasts_across_runs.csv", subject="complete_runs")
            # Preserve evaluation_metric (Hit@1 etc.) separately from metric
            # (occurrence-weighted or unique-pair difference).
            full_ct = pd.DataFrame(read_dicts(result_path("property_context_contrasts_across_runs.csv")))
            if not full_ct.empty:
                rows_out = []
                for keys, g in full_ct.groupby(["population", "gold_edge_stratum", "contrast", "evaluation_metric", "metric"], sort=True):
                    vals = pd.to_numeric(g["mean"], errors="coerce").dropna().to_numpy(float)
                    if not len(vals):
                        continue
                    rows_out.append({**dict(zip(["population", "gold_edge_stratum", "contrast", "evaluation_metric", "metric"], keys)),
                                     "n_models": len(vals), "mean_across_models_equal_weight": float(vals.mean()),
                                     "sd_across_model_means": float(vals.std(ddof=1)) if len(vals)>1 else "",
                                     "note": "fixed-model average; uncertainty across models not established"})
                write_csv(result_path("property_context_contrasts_across_models.csv"), rows_out)
    else:
        print("No FULL extension model/run yet; cross-run and cross-model summaries deferred")

    # Cross-stratum interaction in the effect of revealing the PARENT DEFINITION:
    # (definition effect when known subproperty) MINUS (definition effect
    # when no known subproperty). This is descriptive; no-known is not negative.
    interactions = []
    cdf = pd.DataFrame(contrasts)
    if not cdf.empty:
        def_ids = {"definition_effect_unspecified", "definition_effect_strict_subproperty",
                   "definition_effect_explicit_nonhierarchical",
                   "definition_effect_strict_superproperty"}
        focus = cdf[(cdf.contrast.isin(def_ids)) &
                    (cdf.gold_edge_stratum != "all_gold_edges")]
        for keys, g in focus.groupby(["model", "repetition", "population", "contrast", "metric"]):
            by_stratum = dict(zip(g.gold_edge_stratum, g.unique_pair_macro_difference))
            if {"known_child_subproperty", "no_known_child_subproperty"} <= by_stratum.keys():
                interactions.append({**dict(zip(["model", "repetition", "population",
                                                 "contrast", "metric"], keys)),
                                     "known_link_definition_effect": by_stratum["known_child_subproperty"],
                                     "no_known_link_definition_effect": by_stratum["no_known_child_subproperty"],
                                     "difference_in_definition_effect": (
                                         by_stratum["known_child_subproperty"] -
                                         by_stratum["no_known_child_subproperty"]),
                                     "note": "exploratory interaction: strata not randomized; no known link is not a negative"})
    write_csv(result_path("property_context_definition_interactions.csv"), interactions)
    if complete_runs and interactions:
        fi = pd.DataFrame(interactions)
        fi = fi[fi.apply(lambda r: (r["model"], int(r["repetition"])) in complete_runs, axis=1)]
        if not fi.empty:
            fi = fi.rename(columns={"metric": "evaluation_metric"})
            mean_sd_bootstrap_summary(
                fi, ["model", "population", "contrast", "evaluation_metric"],
                ["difference_in_definition_effect"],
                "property_context_definition_interactions_across_runs.csv",
                subject="complete_runs")
            make_equal_model_means(
                result_path("property_context_definition_interactions_across_runs.csv"),
                ["population", "contrast", "evaluation_metric"],
                result_path("property_context_definition_interactions_across_models.csv"))
    print("\nContext extension: see property_context_condition_metrics.csv, "
          "property_context_paired_contrasts.csv, property_context_definition_interactions.csv")
    print("Matched eight-condition descendant units:", len(matched),
          "; full extension model-runs:", len(complete_runs),
          "/", len(GENERATION_MODELS) * REPETITIONS)


def run_baseline_and_fixed(chains: list[Chain], schema: dict) -> list[dict]:
    if not GENERATION_MODELS or REPETITIONS < 1 or BOOTSTRAP_SAMPLES < 100:
        raise ValueError("Check GENERATION_MODELS, REPETITIONS and BOOTSTRAP_SAMPLES")
    if len(set(GENERATION_MODELS)) != len(GENERATION_MODELS):
        raise ValueError("GENERATION_MODELS must not contain duplicates")
    baseline_calls = build_calls(chains)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_preview_and_manifest(baseline_calls, chains, schema)
    write_dataset_plan(chains, schema)
    plan = context_plan(chains, baseline_calls)
    write_extension_plan(plan, schema, chains)
    edge_counts = json.loads((result_path("property_context_manifest.json")).read_text())
    print("Property-edge strata:", edge_counts["n_edges_with_known_child_subproperty"],
          "known child subproperties,",
          edge_counts["n_edges_with_known_child_superproperty"],
          "known child superproperties,",
          edge_counts["n_edges_with_no_known_sub_or_super"],
          "without any known link (NOT verified negatives)")
    print(f"NELL: {len(schema['properties'])} reference properties, "
          f"{len(chains)} aligned chains, "
          f"{sum(len(c.levels)-1 for c in chains)} adjacent edges; "
          f"baseline planned calls: {len(baseline_calls)}; "
          f"additional parent-context calls: {len(plan)}; child-context calls: {2*sum(len(c.levels)-1 for c in chains)*len(GENERATION_MODELS)*REPETITIONS}")

    # Run the six baseline conditions first. C2 supplies the generated
    # anchors for the fixed and sequential interventions.
    execute_calls(baseline_calls)
    export_prompt_response_pairs(baseline_calls)
    base_predictions = flatten_predictions(chains, baseline_calls)
    base_evaluated = []
    if base_predictions:
        base_evaluated = evaluate_predictions(base_predictions, chains, schema)
        summarize_and_compare(base_evaluated, chains, schema, baseline_calls)

    # Templates are always written. Exact prompts appear only when C2 parents
    # are successfully generated. No gold properties are ever used here.
    child_plan = context_plan(chains, baseline_calls, "child")
    write_csv(result_path("property_context_child_plan.csv"), child_plan)
    resolved, pending_anchors = prepare_extension_calls(plan + child_plan, chains, baseline_calls)
    if pending_anchors:
        print(f"C2 context anchor calls still pending for {len(pending_anchors)} planned predictions")
    execute_extension_calls(resolved)
    export_extension_prompt_responses(resolved)
    new_predictions = flatten_extension_predictions(resolved, chains, schema)
    fixed_evaluated = []
    if new_predictions:
        parent_predictions = [r for r in new_predictions if r["condition"] in CONTEXT_CONDITIONS]
        child_predictions = [r for r in new_predictions if r["condition"] in CHILD_FACTORS]
        if parent_predictions:
            new_evaluated = evaluate_extension_rows(parent_predictions, chains, schema, base_evaluated)
            summarize_extension(new_evaluated, plan, base_evaluated, chains)
            fixed_evaluated.extend(new_evaluated)
        if child_predictions:
            child_eval = evaluate_predictions(child_predictions, chains, schema,
                        output_filename="property_context_child_reference_evaluation.csv")
            extension_text_ablation_metrics(child_eval, schema)
            write_csv(result_path("property_context_child_reference_evaluation.csv"), child_eval)
            fixed_evaluated.extend(child_eval)
    else:
        print("No extension outputs yet. Inspect property_context_prompt_preview.jsonl and "
              "property_context_resolved_prompts.jsonl")
    print(f"\nOutputs: {OUTPUT_DIR}")
    return base_evaluated + fixed_evaluated



# Sequential, oracle, incorrect-context and free-pair conditions (C16-C22)
EXTENSION_DIR_NAME = "sequential_and_joint"
V4_VERSION = "nell-zs-v5-bidirectional-2026-12-16"
MISSING_CONTEXT_POLICY = "explicit_unavailable_marker_continue"
ORACLE_MISSING_DEFINITION_POLICY = "explicit_schema_comment_unavailable"
INCORRECT_DONOR_SELECTION = "other_chain_same_level_generated_C2_screened_by_hidden_NELL_gold"

SEQUENTIAL_CONDITIONS = (
    "C16_seq_generated_parent",
    "C17_seq_generated_cumulative",
    "C18_seq_generated_child",
    "C19_seq_generated_descendants",
    "C20_seq_oracle_parent",
    "C21_seq_incorrect_parent",
)
FREE_CONDITION = "C22_free_pair_joint"
CONDITIONS_V4 = SEQUENTIAL_CONDITIONS + (FREE_CONDITION,)
BOTTOM_UP = ("C18_seq_generated_child", "C19_seq_generated_descendants")
ALL_CONDITIONS = tuple(sorted(CONDITIONS + FIXED_CONDITIONS + CONDITIONS_V4,
                              key=lambda c: int(c.split("_")[0][1:])))


def traversal(chain: Chain, condition: str) -> tuple[Level, ...]:
    return tuple(reversed(chain.levels)) if condition in BOTTOM_UP else chain.levels


def sequential_system(condition: str) -> str:
    return SYSTEM_SEQ.replace("Higher-level properties", "More-specific properties") if condition in BOTTOM_UP else SYSTEM_SEQ

CONTRASTS_V4 = (
    ("C16_seq_generated_parent", "C2_ordered_independent", "generated_vs_ordered_independent"),
    ("C16_seq_generated_parent", "C4_ordered_joint", "generated_vs_ordered_joint"),
    ("C20_seq_oracle_parent", "C16_seq_generated_parent", "oracle_vs_generated_parent"),
    ("C16_seq_generated_parent", "C21_seq_incorrect_parent", "generated_vs_incorrect_parent"),
    ("C17_seq_generated_cumulative", "C16_seq_generated_parent", "cumulative_vs_immediate"),
    ("C4_ordered_joint", "C5_shuffled_joint", "correct_vs_shuffled_joint"),
)
RECOVERY_METRICS = (
    "exact_match", "hit_at_1", "hit_at_5", "gold_recall_at_1",
    "gold_recall_at_5", "reciprocal_rank", "best_gold_cosine",
)
SYSTEM_SEQ = (
    "You are an ontology-learning researcher. Generate exactly one directed, "
    "non-taxonomic object property for the requested SOURCE CLASS -> TARGET CLASS. "
    "Return a concise property identifier and a single-sentence definition, "
    "or abstain if no meaningful directed relationship can be proposed. "
    "The class hierarchies are given only as context. Their subclass links "
    "DO NOT automatically establish any subPropertyOf link between properties. "
    "Higher-level properties provided in the prompt are context, not binding "
    "axioms or constraints. Do not claim subPropertyOf unless warranted by meanings. "
    "Do not output subclass or type-membership relations or invent instance facts."
)
SYSTEM_FREE = (
    "You are an ontology-learning researcher. Given TWO directed subclass paths, "
    "independently select directed class pairs SOURCE -> TARGET that support "
    "useful non-taxonomic object properties. Return any number of justified "
    "pairs (possibly zero) with a property identifier and one-sentence definition. "
    "No corresponding-level pairs have been predetermined. Do not assume "
    "that same-level pairs must be used, or that cross-level pairs are invalid. "
    "Do not generate subclass/type relations; do not invent instance facts."
)
SYSTEM_JUDGE = (
    "You independently assess the SEMANTIC MEANING of two generated relation "
    "definitions, not their NELL reference names. Decide whether the lower-level "
    "predicate meaning entails the higher-level predicate meaning for every "
    "applicable pair of instances. Do not conclude subproperty entailment merely "
    "from subclass/domain/range specificity. Be conservative when ambiguous. "
    "Never use NELL facts; judge only the texts supplied."
)


class SequentialOneProperty(OneProperty):
    """Exact same output fields as the unchanged baseline."""


class FreePair(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_class: str
    target_class: str
    property_name: str
    definition: str
    abstain: bool


class FreePairs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    relationships: list[FreePair]


class MeaningJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: Literal["strict_specialization", "equivalent", "compatible_not_entailed",
                   "reverse_entailment", "incompatible", "insufficient_information"]
    rationale: str = Field(description="Brief explanation grounded only in meanings")


def outdir() -> Path:
    path = OUTPUT_DIR / "experiment_summaries" / "all_conditions"
    path.mkdir(parents=True, exist_ok=True)
    return path


def new_file(name: str) -> Path:
    if "cache" in name:
        folder = OUTPUT_DIR / "cache" / EXTENSION_DIR_NAME
    elif name.startswith("semantic_"):
        folder = OUTPUT_DIR / "semantic_review"
    elif "manifest" in name or "audit" in name or name.endswith(".jsonl"):
        folder = OUTPUT_DIR / "audit" / EXTENSION_DIR_NAME
    elif "contrast" in name:
        folder = OUTPUT_DIR / "comparisons" / "all_conditions"
    elif "predictions" in name or "proposals" in name or "evaluation" in name or "edges" in name or "per_chain" in name or "hierarchy_chains" in name:
        folder = OUTPUT_DIR / "details" / "all_conditions"
    else:
        folder = OUTPUT_DIR / "experiment_summaries" / "all_conditions"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / name


def save_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf8")


def as_num(value: Any) -> float | None:
    try:
        if value is None or value == "" or pd.isna(value):
            return None
        v = float(value)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def i(x: Any) -> int:
    try:
        return int(float(x))
    except (ValueError, TypeError):
        return 0


def original_call_index(chains: list[Chain]) -> dict:
    return {(c["model"], c["repetition"], c["chain_id"], c["condition"], c["target_level"]): c
            for c in build_calls(chains)}


def successful_original_calls() -> dict[str, dict]:
    saved = {}
    for record in read_jsonl(result_path("generation_cache.jsonl")):
        if record.get("status") == "ok":
            saved[record.get("call_id")] = record
    return saved


def cached_successes(filename: str) -> dict[str, dict]:
    saved = {}
    for rec in read_jsonl(new_file(filename)):
        if rec.get("status") == "ok":
            saved[rec["call_id"]] = rec
    return saved


def property_status(obj: dict | None) -> str:
    if not isinstance(obj, dict):
        return "invalid_output"
    if obj.get("abstain", False):
        return "abstained"
    if not str(obj.get("property_name", "") or "").strip() or not str(obj.get("definition", "") or "").strip():
        return "invalid_output"
    return "usable"


def ctx_item(level: int, lv: Level, record: dict | None, source: str,
             reference_label: str = "") -> dict:
    if record is None:
        return {"level": level, "source_class": lv.source, "target_class": lv.target,
                "status": "missing_result", "property_name": "", "definition": "",
                "source": source, "reference_label": reference_label}
    obj = record.get("data", {})
    status = property_status(obj)
    return {"level": level, "source_class": lv.source, "target_class": lv.target,
            "status": status, "property_name": str(obj.get("property_name", "") or "").strip() if status == "usable" else "",
            "definition": str(obj.get("definition", "") or "").strip() if status == "usable" else "",
            "source": source, "reference_label": reference_label,
            "call_id": record.get("call_id", ""), "response_id": record.get("response_id", "")}


def oracle_context(lv: Level, schema: dict) -> dict:
    # Fixed, transparent choice using ONLY this preceding level's gold properties.
    # Prioritize NELL-defined comments; no cherry-picking based on child's gold.
    gold = sorted(lv.gold_properties, key=lambda p: (not bool(schema["comments"].get(p)), p))
    if not gold:
        return {"level": lv.level, "source_class": lv.source, "target_class": lv.target,
                "status": "missing_reference", "source": "oracle",
                "property_name": "", "definition": "", "reference_label": ""}
    prop = gold[0]
    desc = schema["comments"].get(prop, "").strip()
    return {"level": lv.level, "source_class": lv.source, "target_class": lv.target,
            "status": "usable" if desc else "name_only_missing_schema_definition",
            "source": "oracle", "property_name": prop, "definition": desc,
            "definition_from_nell_comment": int(bool(desc)), "reference_label": prop}


def select_incorrect_donors(chains: list[Chain], schema: dict) -> dict[tuple[str,int], dict]:
    """Reproducible donor CHAIN from elsewhere at the same preceding-level depth.

    Candidate REFERENCE relations are screened using NELL gold solely for
    NEGATIVE-CONTROL SELECTION. In the live prompt we pass a GENERATED C2
    property from that donor chain/model/run, NEVER the candidate NELL property
    or its NELL comment. A lack of known link is not proof of semantic unrelatedness.
    If no acceptable donor exists, use an explicit unavailable marker.
    """
    candidates = []
    for donor_ch in chains:
        for donor_lv in donor_ch.levels:
            for prop in donor_lv.gold_properties:
                candidates.append((donor_ch, donor_lv, prop))
    results = {}
    parents = schema["parents"]
    edges = schema["subclass_edges"]
    for chain in chains:
        for child in chain.levels[1:]:
            parent = chain.levels[child.level-2]
            banned = set(child.gold_properties) | set(parent.gold_properties)
            qualifying = []
            for donor_ch, donor_lv, prop in candidates:
                if donor_ch.chain_id == chain.chain_id or donor_lv.level != parent.level:
                    continue
                if (donor_lv.source, donor_lv.target) in {(child.source, child.target), (parent.source, parent.target)}:
                    continue
                if prop in banned:
                    continue
                if any(reachable_subproperty(prop, p, parents) or
                       reachable_subproperty(p, prop, parents) for p in banned):
                    continue
                endpoints = (donor_lv.source, donor_lv.target)
                current = (parent.source, parent.target, child.source, child.target)
                shared = sum(c in current for c in endpoints)
                class_links = sum((a,b) in edges or (b,a) in edges
                                  for a in endpoints for b in current)
                comment = schema["comments"].get(prop, "").strip()
                # First prefer ontology-separate classes, then an available
                # reference definition. Stable hash resolves all final ties.
                key = (shared, class_links, not bool(comment),
                       digest([RANDOM_SEED, chain.chain_id, child.level,
                            donor_ch.chain_id, prop]))
                qualifying.append((key, donor_ch, donor_lv, prop, comment))
            if not qualifying:
                results[(chain.chain_id, child.level)] = {
                    "status": "donor_unavailable", "source": "incorrect",
                    "level": parent.level, "source_class": parent.source,
                    "target_class": parent.target, "property_name": "", "definition": "",
                    "donor_chain_id": "", "selection_tier": "no_qualifying_donor"}
                continue
            qualifying.sort(key=lambda x: x[0])
            key, dch, dlv, prop, comment = qualifying[0]
            results[(chain.chain_id, child.level)] = {
                "status": "donor_candidate_selected_generated_output_pending",
                "source": "incorrect_model_generated_other_hierarchy",
                "level": parent.level,
                "source_class": dlv.source, "target_class": dlv.target,
                "property_name": "", "definition": "",
                "donor_chain_id": dch.chain_id, "donor_level": dlv.level,
                # This is for audit ONLY; NEVER passed to the model.
                "hidden_reference_label_used_for_screening": prop,
                "selection_tier": f"shared_endpoints={key[0]};related_classes={key[1]}",
                "donor_reference_definition_availability": int(bool(comment))}
    return results


def build_sequential_prompt(chain: Chain, level: Level,
                            condition: str, context: list[dict]) -> str:
    assert condition in SEQUENTIAL_CONDITIONS and level.level != traversal(chain, condition)[0].level
    names_a = " -> ".join(lv.source for lv in chain.levels)
    names_b = " -> ".join(lv.target for lv in chain.levels)
    _, ids = joint_pair_identifiers(chain)
    lines = [
        "Generate a directed, non-taxonomic object property for the target class pair.",
        "Source path (general -> specific): " + names_a,
        "Target path (general -> specific): " + names_b,
        "Each arrow denotes an asserted subclass relation between the adjacent classes.",
        f"TARGET PAIR ID {ids[level.level-1]}: source={level.source}; target={level.target}.",
        "Use the class paths and higher-level property information as context.",
        "Higher-level properties are not necessarily superproperties of the target property.",
        "PRECEDING LEVEL PROPERTY CONTEXT:",
    ]
    for item in context:
        n = item.get("property_name", "")
        d = item.get("definition", "")
        status = item["status"]
        # For an oracle missing its comment, DO NOT invent a definition.
        if status in {"usable", "name_only_missing_schema_definition"}:
            definition = d if d else "[No NELL rdfs:comment definition available]"
            lines.append(f"Level {item['level']}: {item['source_class']} -> {item['target_class']}"
                         f"; property_name={n}; definition={definition}.")
        else:
            lines.append(f"Level {item['level']}: property unavailable"
                         f" (status={status}). No reference substitution is permitted.")
    lines += ["Return exactly one property name, one-sentence definition, and abstain flag.",
              "Do not assume the target property is a subproperty merely because classes are subclasses."]
    prompt = "\n".join(lines)
    if condition in BOTTOM_UP:
        prompt = (prompt.replace("higher-level property information", "more-specific property information")
                  .replace("Higher-level properties are not necessarily superproperties", "More-specific properties are not necessarily subproperties")
                  .replace("PRECEDING LEVEL PROPERTY CONTEXT", "MORE-SPECIFIC LEVEL PROPERTY CONTEXT")
                  .replace("Do not assume the target property is a subproperty merely because classes are subclasses.",
                           "Do not assume the target property is a superproperty merely because its classes are superclasses."))
    return prompt


def build_free_prompt(chain: Chain) -> str:
    # ABSOLUTELY NO gold properties, pair correspondence, pair IDs or expected pairs.
    return ("Independently select directed source-class -> target-class pairs and propose "
            "a non-taxonomic object property (identifier and definition) for each selected pair.\n"
            "Source hierarchy (general -> specific): " + " -> ".join(l.source for l in chain.levels) + "\n"
            "Target hierarchy (general -> specific): " + " -> ".join(l.target for l in chain.levels) + "\n"
            "Each arrow means the following class is a subclass of the previous class.\n"
            "Choose meaningful directed pairs. Pairs need NOT connect corresponding levels; "
            "omit any pair lacking a useful relation. Return an empty list if none.\n"
            "Do not output existing relation examples, subClassOf, isA or type membership.\n"
            "Return the exact class names from the two paths, and a concise property name "
            "and one-sentence definition, for every selected pair.")


def v4_extension_signature(chains: list[Chain], schema: dict) -> str:
    return digest({
        "version": V4_VERSION, "baseline_signature": experiment_signature(schema, chains),
        "chain_ids": [ch.chain_id for ch in chains], "conditions": CONDITIONS_V4,
        "seed": RANDOM_SEED, "models": GENERATION_MODELS,
        "model_parameters": {m: model_generation_parameters(m) for m in GENERATION_MODELS},
        "missing": MISSING_CONTEXT_POLICY, "oracle_comment": ORACLE_MISSING_DEFINITION_POLICY,
        "negative_donor": INCORRECT_DONOR_SELECTION,
        "system_seq": SYSTEM_SEQ, "system_free": SYSTEM_FREE,
        "embedding_model": EMBEDDING_MODEL,
    })


def write_v4_manifest(chains: list[Chain], schema: dict, donors: dict) -> None:
    signature = v4_extension_signature(chains, schema)
    f = new_file("manifest_v4.json")
    if f.exists():
        old = json.loads(f.read_text(encoding="utf8"))
        if old["experiment_signature"] != signature:
            raise RuntimeError("V4 output directory contains incompatible settings; choose a NEW V3 OUTPUT_DIR")
    stats = Counter(x["status"] for x in donors.values())
    save_json(f, {
        "extension": V4_VERSION, "experiment_signature": signature,
        "original_baseline_unchanged": True,
        "all_conditions": list(ALL_CONDITIONS),
        "fixed_context_conditions": list(FIXED_CONDITIONS),
        "standalone_script_sha256": sha256_file(Path(__file__)),
        "original_baseline_manifest": str(result_path("manifest.json")),
        "schema_sha256": sha256_file(ONTOLOGY_FILE),
        "chains_sha256": sha256_file(CHAINS_FILE),
        "property_chains_sha256": sha256_file(PROPERTY_CHAINS_FILE),
        "ontology_file": str(ONTOLOGY_FILE),
        "class_chains_file": str(CHAINS_FILE),
        "property_chains_file": str(PROPERTY_CHAINS_FILE),
        "models": list(GENERATION_MODELS), "runs": REPETITIONS,
        "n_chains": len(chains), "conditions": list(CONDITIONS_V4),
        "original_baseline_conditions": list(CONDITIONS),
        "prompt_seed": RANDOM_SEED,
        "source_level_policy": "C16/C17/C20/C21 reuse C2 level 1; C18/C19 reuse C2 deepest level; cumulative arms share first generated response with immediate arm if available",
        "missing_context_policy": MISSING_CONTEXT_POLICY,
        "oracle_selector": "prefer preceding-level gold labels with NELL rdfs:comment, then lexical order",
        "incorrect_selector": INCORRECT_DONOR_SELECTION,
        "incorrect_donor_status_counts": dict(stats),
        "semantic_judge_optional": True,
        "known_ontology_limitations": [
            "absence of NELL subPropertyOf is unknown, not a negative",
            "class subclass alone never entails property subPropertyOf",
            "embedding retrieval and optional LLM semantic judgment are not logical proofs",
            "class pairs repeat across chains, so chain bootstrap dependence remains",
            "oracle is an upper-bound context intervention, not directly deployable",
            "free-pair cross-level selections are permitted; same-level correspondence is a reference-alignment metric, not ontology validity",
            "a NELL property missing rdfs:comment has no trustworthy textual definition",
        ],
        "bootstrap_samples": BOOTSTRAP_SAMPLES_V4 or BOOTSTRAP_SAMPLES,
    })


class ApiBudget:
    def __init__(self, maximum: int | None):
        self.remaining = maximum
        self.attempted = 0
        self._lock = Lock()

    def allowed(self) -> bool:
        with self._lock:
            return self.remaining is None or self.remaining > 0

    def used(self) -> None:
        with self._lock:
            self.attempted += 1
            if self.remaining is not None:
                self.remaining -= 1

    def select(self, pending: list) -> list:
        # Called by the coordinator before starting an independent stage.
        # Each selected task consumes exactly one budget unit, as before.
        with self._lock:
            return pending if self.remaining is None else pending[:max(0, self.remaining)]


def original_anchor(model: str, rep: int, chain: Chain,
                    calls: dict, cache: dict, condition: str = "C16_seq_generated_parent") -> tuple[dict | None, dict]:
    call = calls[(model, rep, chain.chain_id, "C2_ordered_independent", traversal(chain, condition)[0].level)]
    return cache.get(call["call_id"]), call


def sequential_context(condition: str, chain: Chain, child_level: int,
                       anchor_record: dict, preceding: list[dict],
                       schema: dict, donors: dict, model: str, rep: int,
                       original_calls: dict, baseline_success: dict) -> list[dict]:
    if condition == BOTTOM_UP[0]:
        return [preceding[-1]]
    if condition == BOTTOM_UP[1]:
        return preceding[:]
    parent = chain.levels[child_level-2]
    if condition == "C20_seq_oracle_parent":
        return [oracle_context(parent, schema)]
    if condition == "C21_seq_incorrect_parent":
        donor = donors[(chain.chain_id, child_level)]
        if not donor.get("donor_chain_id"):
            return [donor]
        # Reuse an ACTUALLY GENERATED property from the same model/run in a
        # different chain: no hidden NELL property name or comment enters this
        # prompt. The reference ontology only screened donor selection.
        dcall = original_calls[(model, rep, donor["donor_chain_id"],
                                "C2_ordered_independent", donor["donor_level"])]
        recorded = baseline_success.get(dcall["call_id"])
        if recorded is None:
            status, pname, pdefinition = "missing_donor_model_output", "", ""
        else:
            obj = recorded.get("data", {})
            status = property_status(obj)
            pname = str(obj.get("property_name", "") or "").strip() if status == "usable" else ""
            pdefinition = str(obj.get("definition", "") or "").strip() if status == "usable" else ""
            # Check generated label against hidden NELL gold as a
            # negative-control screening safeguard. Do not substitute gold.
            if status == "usable":
                banned = set(parent.gold_properties) | set(chain.levels[child_level-1].gold_properties)
                if (normal_name(pname) in {normal_name(p) for p in banned}
                    or any(reachable_subproperty(canonical(pname), p, schema["parents"]) or
                           reachable_subproperty(p, canonical(pname), schema["parents"]) for p in banned)):
                    status, pname, pdefinition = "donor_prediction_failed_relation_exclusion", "", ""
        return [{"status": status, "source": "incorrect_model_generated_other_hierarchy",
                 "level": donor["donor_level"],
                 # Keep the DISPLAYED parent class pair identical across
                 # experimental arms. The WRONG property is transplanted into
                 # this context; donor classes are audit-only metadata.
                 "source_class": parent.source, "target_class": parent.target,
                 "donor_original_source_class": donor["source_class"],
                 "donor_original_target_class": donor["target_class"],
                 "property_name": pname, "definition": pdefinition,
                 "donor_chain_id": donor["donor_chain_id"],
                 "donor_original_C2_call_id": dcall["call_id"]}]
    if condition == "C16_seq_generated_parent":
        return [preceding[-1]]
    if condition == "C17_seq_generated_cumulative":
        return preceding[:]
    raise AssertionError(condition)


def extension_spec(condition: str, model: str, rep: int, chain: Chain,
                   level: Level, context: list[dict]) -> dict:
    prompt = build_sequential_prompt(chain, level, condition, context)
    params = model_generation_parameters(model)
    _, ids = joint_pair_identifiers(chain)
    spec_id = digest([model, rep, chain.chain_id, condition, level.level])
    return {
        "spec_id": spec_id, "model": model, "repetition": rep,
        "chain_id": chain.chain_id, "condition": condition,
        "level": level.level, "total_levels": len(chain.levels),
        "source_class": level.source, "target_class": level.target,
        "pair_id": ids[level.level-1], "parent_context": context,
        "system_instructions": sequential_system(condition),
        "request_parameters": params, "user_prompt": prompt,
        "call_id": digest([V4_VERSION, spec_id, sequential_system(condition), prompt, params]),
    }


def write_extension_templates(chains: list[Chain]) -> None:
    f = new_file("seq_prompt_templates.jsonl")
    with f.open("w", encoding="utf8") as o:
        for m in GENERATION_MODELS:
            for rep in range(1, REPETITIONS+1):
                for ch in chains:
                    _, ids = joint_pair_identifiers(ch)
                    for cond in SEQUENTIAL_CONDITIONS:
                        for lv in traversal(ch, cond)[1:]:
                            row = {
                                "model": m, "repetition": rep, "chain_id": ch.chain_id,
                                "condition": cond, "level": lv.level, "pair_id": ids[lv.level-1],
                                "source_class": lv.source, "target_class": lv.target,
                                "note": "template; exact prompt resolved when preceding output is available",
                                "source_path": [x.source for x in ch.levels],
                                "target_path": [x.target for x in ch.levels],
                                "parent_context_policy": MISSING_CONTEXT_POLICY,
                            }
                            o.write(json.dumps(row, ensure_ascii=False) + "\n")
    f2 = new_file("free_pair_prompt_preview.jsonl")
    with f2.open("w", encoding="utf8") as o:
        for model in GENERATION_MODELS:
            for rep in range(1, REPETITIONS+1):
                for ch in chains:
                    o.write(json.dumps(free_spec(model, rep, ch), ensure_ascii=False) + "\n")


def run_sequential(chains: list[Chain], schema: dict, donors: dict,
                   index: dict, anchors: dict, budget: ApiBudget) -> list[dict]:
    succeeded = cached_successes("seq_generation_cache.jsonl")
    # Distinct model/repetition/chain groups have independent API call IDs.
    # Within each group, keep the original condition and traversal order, including
    # immediate/cumulative sharing and C2 donor/anchor dependencies.
    groups = [(model, rep, ch) for model in GENERATION_MODELS
              for rep in range(1, REPETITIONS+1) for ch in chains]

    def work(group):
        model, rep, ch = group
        # Base cache is read-only throughout the parallel stage. New successes
        # are local to this group; JSONL appends are globally synchronized.
        group_cache = ChainMap({}, succeeded)
        group_specs = []
        for cond in SEQUENTIAL_CONDITIONS:
            walk = traversal(ch, cond)
            initial = walk[0]
            anchor, anchor_call = original_anchor(model, rep, ch, index, anchors, cond)
            if anchor is None:
                continue
            preceding = [ctx_item(initial.level, initial, anchor, "shared_C2_no_context_anchor")]
            for lv in walk[1:]:
                ctx = sequential_context(cond, ch, lv.level, anchor,
                                         preceding, schema, donors, model, rep, index, anchors)
                # A donor call which has NOT FINISHED is a dependency,
                # not a missing/invalid model answer. Defer this arm
                # until the donor is available to avoid biased prompts.
                if (cond == "C21_seq_incorrect_parent" and
                        ctx[0]["status"] == "missing_donor_model_output"):
                    break
                spec = extension_spec(cond, model, rep, ch, lv, ctx)
                status = "cached" if spec["call_id"] in group_cache else "pending"
                group_specs.append({**spec, "status": status,
                                   "anchor_call_id": anchor_call["call_id"]})
                rec = group_cache.get(spec["call_id"])
                # The first new prediction has identical immediate/cumulative context.
                # Share it within each direction, and defer cumulative if pending.
                if rec is None and cond in ("C17_seq_generated_cumulative", BOTTOM_UP[1]) and lv == walk[1]:
                    immediate = BOTTOM_UP[0] if cond in BOTTOM_UP else "C16_seq_generated_parent"
                    shared_spec = extension_spec(immediate, model, rep, ch, lv, ctx)
                    shared = group_cache.get(shared_spec["call_id"])
                    if shared is not None:
                        rec = {**spec,
                               "status": "ok", "data": shared["data"],
                               "raw_output_text": shared.get("raw_output_text", ""),
                               "raw_api_response": shared.get("raw_api_response", {}),
                               "response_id": shared.get("response_id", ""),
                               "usage": {"input_tokens": 0, "output_tokens": 0},
                               "reused_result": 1,
                               "shared_from_call_id": shared_spec["call_id"],
                               "anchor_call_id": anchor_call["call_id"],
                               "completed_utc": datetime.now(timezone.utc).isoformat()}
                        append_jsonl(new_file("seq_generation_cache.jsonl"), rec)
                        group_cache[spec["call_id"]] = rec
                    else:
                        break  # do not independently sample the shared first step
                if rec is None and RUN_SEQUENTIAL_GENERATION and budget.allowed():
                    result = api_response(model, spec["user_prompt"], spec["system_instructions"],
                                          SequentialOneProperty, spec["request_parameters"])
                    record = {**spec, **result,
                              "completed_utc": datetime.now(timezone.utc).isoformat(),
                              "anchor_call_id": anchor_call["call_id"]}
                    append_jsonl(new_file("seq_generation_cache.jsonl"), record)
                    budget.used()
                    if result["status"] == "ok":
                        group_cache[spec["call_id"]] = record
                        rec = record
                    else:
                        print("V4 sequential API error:", result.get("error", ""))
                if rec is None:
                    # No response is not an abstention. Never use a future
                    # level's oracle or an invented property as a substitute.
                    break
                preceding.append(ctx_item(lv.level, lv, rec, "own_sequential_output"))
        return group_specs, group_cache.maps[0]

    # A finite pilot cap used to select requests in original nested-loop order.
    # Preserve that exact behavior rather than letting workers race for the cap.
    workers = MAX_WORKERS if budget.remaining is None else 1
    print(f"Sequential execution: up to {workers} independent chain workers")
    completed_groups = {}
    for done, ((model, rep, ch), result) in enumerate(
            parallel_results(groups, work, workers=workers), 1):
        completed_groups[(model, rep, ch.chain_id)] = result
        print(f"[SEQUENTIAL {done}/{len(groups)}] {model} rep={rep} {ch.chain_id}")
    specs_done = []
    # Merge in original order so resolved-prompt export ordering is unchanged.
    for model, rep, ch in groups:
        group_specs, new_successes = completed_groups[(model, rep, ch.chain_id)]
        specs_done.extend(group_specs)
        succeeded.update(new_successes)
    # Full exact prompts are persisted even when dry-run can resolve only level 2.
    with new_file("seq_resolved_prompts.jsonl").open("w", encoding="utf8") as f:
        for x in specs_done:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("V4 sequential: resolved", len(specs_done), "specifications;",
          len(succeeded), "cached successes")
    return specs_done


def flatten_sequential(chains: list[Chain], index: dict, anchors: dict,
                       schema: dict, donors: dict) -> list[dict]:
    saved = cached_successes("seq_generation_cache.jsonl")
    # The exact resolved prompt is in the cache for each successful call.
    rows = []
    for model in GENERATION_MODELS:
        for rep in range(1, REPETITIONS+1):
            for ch in chains:
                _, ids = joint_pair_identifiers(ch)
                for cond in SEQUENTIAL_CONDITIONS:
                    walk = traversal(ch, cond)
                    initial = walk[0]
                    anchor, call = original_anchor(model, rep, ch, index, anchors, cond)
                    if anchor is None:
                        continue
                    a_call = {**call, "condition": cond}
                    first = prediction_row(a_call, initial, anchor.get("data", {}),
                                                all(key in anchor.get("data", {}) for key in
                                                    ("property_name", "definition", "abstain")), anchor)
                    first.update({"pair_id": ids[initial.level-1], "is_shared_anchor": 1,
                                  "original_C2_call_id": call["call_id"], "context_status": "no_context",
                                  "parent_context_json": [], "prediction_status": "shared_anchor"})
                    rows.append(first)
                    # Walk saved calls ONLY when they resolve the same active
                    # context produced by previous output. An orphaned record
                    # from a changed context is never silently used.
                    preceding = [ctx_item(initial.level, initial, anchor, "shared_C2_no_context_anchor")]
                    for lv in walk[1:]:
                        # Resolve via same deterministic donor/oracle selection
                        ctx = sequential_context(cond, ch, lv.level, anchor,
                                                 preceding, schema, donors,
                                                 model, rep, index, anchors)
                        if (cond == "C21_seq_incorrect_parent" and
                                ctx[0]["status"] == "missing_donor_model_output"):
                            break
                        spec = extension_spec(cond, model, rep, ch, lv, ctx)
                        rec = saved.get(spec["call_id"])
                        if rec is None:
                            break
                        row = prediction_row(
                            {"call_id": spec["call_id"], "model": model, "repetition": rep,
                             "chain_id": ch.chain_id, "condition": cond,
                             "chain_levels": len(ch.levels)}, lv, rec.get("data", {}),
                            all(k in rec.get("data", {}) for k in
                                ("property_name", "definition", "abstain")), rec)
                        row.update({"pair_id": ids[lv.level-1], "is_shared_anchor": 0,
                                    "original_C2_call_id": call["call_id"],
                                    "context_status": ";".join(x["status"] for x in ctx),
                                    "parent_context_json": ctx, "prediction_status": property_status(rec.get("data"))})
                        rows.append(row)
                        preceding.append(ctx_item(lv.level, lv, rec, "own_sequential_output"))
    write_csv(new_file("seq_predictions.csv"), rows)
    with new_file("seq_prompt_response_pairs.jsonl").open("w", encoding="utf8") as f:
        for rec in saved.values():
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    return rows


def free_spec(model: str, rep: int, ch: Chain) -> dict:
    prompt = build_free_prompt(ch)
    params = model_generation_parameters(model)
    return {
        "call_id": digest([V4_VERSION, "free", model, rep, ch.chain_id, SYSTEM_FREE, prompt, params]),
        "model": model, "repetition": rep, "chain_id": ch.chain_id,
        "condition": FREE_CONDITION, "system_instructions": SYSTEM_FREE,
        "user_prompt": prompt, "request_parameters": params,
        "levels": len(ch.levels),
    }


def run_free_pairs(chains: list[Chain], budget: ApiBudget) -> None:
    prior = cached_successes("free_pair_generation_cache.jsonl")
    pending = []
    if RUN_FREE_PAIR_GENERATION:
        for model in GENERATION_MODELS:
            for rep in range(1, REPETITIONS+1):
                for ch in chains:
                    spec = free_spec(model, rep, ch)
                    if spec["call_id"] not in prior:
                        pending.append(spec)
    selected = budget.select(pending)

    def work(spec):
        result = api_response(spec["model"], spec["user_prompt"], SYSTEM_FREE,
                              FreePairs, spec["request_parameters"])
        rec = {**spec, **result, "completed_utc": datetime.now(timezone.utc).isoformat()}
        append_jsonl(new_file("free_pair_generation_cache.jsonl"), rec)
        budget.used()
        return rec

    successful = {}
    for done, (spec, rec) in enumerate(parallel_results(selected, work), 1):
        print(f"[FREE {done}/{len(selected)}] {spec['model']} {spec['chain_id']} => {rec['status']}")
        if rec["status"] == "ok":
            successful[spec["call_id"]] = rec
        else:
            print("V4 free-pair API error:", rec.get("error", ""))
    for spec in selected:
        if spec["call_id"] in successful:
            prior[spec["call_id"]] = successful[spec["call_id"]]
    with new_file("free_pair_prompt_response_pairs.jsonl").open("w", encoding="utf8") as f:
        for rec in prior.values():
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    print("V4 free-pair: cached", len(prior), "successes")


def flatten_free_pairs(chains: list[Chain]) -> tuple[list[dict],list[dict]]:
    prior = cached_successes("free_pair_generation_cache.jsonl")
    selection_rows, prediction_rows = [], []
    for model in GENERATION_MODELS:
        for rep in range(1, REPETITIONS+1):
            for ch in chains:
                spec = free_spec(model, rep, ch)
                rec = prior.get(spec["call_id"])
                if rec is None:
                    continue
                _, ids = joint_pair_identifiers(ch)
                source_to_level = defaultdict(list)
                target_to_level = defaultdict(list)
                for lv in ch.levels:
                    source_to_level[lv.source].append(lv.level)
                    target_to_level[lv.target].append(lv.level)
                proposed = rec.get("data", {}).get("relationships", [])
                matches: dict[int,list[dict]] = defaultdict(list)
                for num, prop in enumerate(proposed, 1):
                    sc, tc = prop.get("source_class", ""), prop.get("target_class", "")
                    src_lv, tgt_lv = source_to_level.get(sc, []), target_to_level.get(tc, [])
                    valid_levels = len(src_lv) == 1 and len(tgt_lv) == 1
                    level_matched = valid_levels and src_lv[0] == tgt_lv[0]
                    if level_matched:
                        matches[src_lv[0]].append(prop)
                    valid_property = property_status(prop) == "usable"
                    selection_rows.append({
                        "model": model, "repetition": rep, "chain_id": ch.chain_id,
                        "condition": FREE_CONDITION, "call_id": spec["call_id"],
                        "proposed_id": f"F{num}",
                        "matched_baseline_pair_id": ids[src_lv[0]-1] if level_matched else "",
                        "source_class": sc, "target_class": tc,
                        "source_level": src_lv[0] if len(src_lv)==1 else "",
                        "target_level": tgt_lv[0] if len(tgt_lv)==1 else "",
                        "valid_path_class_pair": int(valid_levels),
                        "corresponding_level": int(level_matched),
                        "cross_level_selection": int(valid_levels and not level_matched),
                        "invalid_or_ambiguous_class": int(not valid_levels),
                        "property_usable": int(valid_property),
                        "generated_property": prop.get("property_name", ""),
                        "generated_definition": prop.get("definition", ""),
                        "abstained": int(bool(prop.get("abstain", False))),
                        "selection_status": "level_match" if level_matched else (
                            "cross_level" if valid_levels else "invalid_or_ambiguous_class"),
                    })
                for lv in ch.levels:
                    candidates = matches.get(lv.level, [])
                    # Deterministic first matching proposal. Extra duplicate
                    # proposals are preserved and counted in proposal file.
                    selected = candidates[0] if candidates else {}
                    call = {"call_id": spec["call_id"], "model": model,
                            "repetition": rep, "chain_id": ch.chain_id,
                            "condition": FREE_CONDITION, "chain_levels": len(ch.levels)}
                    structural = (bool(candidates) and all(k in selected for k in
                                   ("property_name", "definition", "abstain")))
                    row = prediction_row(call, lv, selected, structural, rec)
                    row.update({"pair_id": ids[lv.level-1], "is_shared_anchor": 0,
                                "pair_selected": int(bool(candidates)),
                                "duplicate_matching_pairs": max(0, len(candidates)-1),
                                "prediction_status": "selected" if candidates else "not_selected",
                                "context_status": "model_selected_pair", "parent_context_json": []})
                    prediction_rows.append(row)
    write_csv(new_file("free_pair_proposals.csv"), selection_rows)
    write_csv(new_file("free_pair_expected_pair_predictions.csv"), prediction_rows)
    return prediction_rows, selection_rows


def evaluate_new_predictions(chains: list[Chain], schema: dict,
                             sequential: list[dict], free: list[dict]) -> list[dict]:
    new = sequential + free
    if not new:
        return []
    # Reuse the same evaluator and embedding cache, with a separate output file.
    return evaluate_predictions(
        new, chains, schema,
        output_filename=f"{EXTENSION_DIR_NAME}/individual_reference_evaluation_v4.csv")


def metric_value(row: dict, metric: str) -> float | None:
    return as_num(row.get(metric, ""))


def complete_predictions(evaluated: list[dict], chains: list[Chain]) -> dict:
    length = {ch.chain_id: len(ch.levels) for ch in chains}
    grouped = defaultdict(dict)
    for row in evaluated:
        if row.get("chain_id") not in length:
            continue
        c = row.get("condition")
        if c not in ALL_CONDITIONS:
            continue
        k = (row["model"], i(row["repetition"]), row["chain_id"], c)
        lv = i(row["level"])
        if lv in grouped[k]:
            raise RuntimeError(f"Duplicate level for {k} / {lv}: incorrect cache")
        grouped[k][lv] = row
    completed = {}
    for k, lv_map in grouped.items():
        if set(lv_map) == set(range(1, length[k[2]]+1)):
            completed[k] = [lv_map[j] for j in sorted(lv_map)]
    return completed


def adjacent_reference_status(parent_lv: Level, child_lv: Level, schema: dict) -> dict:
    parents = schema["parents"]
    forward = [(p, c) for p in parent_lv.gold_properties for c in child_lv.gold_properties
               if reachable_subproperty(c, p, parents)]
    reverse = [(p, c) for p in parent_lv.gold_properties for c in child_lv.gold_properties
               if reachable_subproperty(p, c, parents)]
    return {"known_forward_reference": int(bool(forward)),
            "known_reverse_reference": int(bool(reverse)),
            "reference_status": ("known_forward_and_reverse" if forward and reverse else
                                 "known_child_subproperty" if forward else
                                 "known_child_superproperty" if reverse else "no_known_link"),
            "known_forward_pairs": forward, "known_reverse_pairs": reverse}


def hierarchical_evaluation(completed: dict, chains: list[Chain], schema: dict
                           ) -> tuple[list[dict], list[dict], list[dict]]:
    by_id = {ch.chain_id: ch for ch in chains}
    edges, paths, review_candidates = [], [], []
    for (model, rep, chain_id, cond), level_rows in completed.items():
        chain = by_id[chain_id]
        fully_retrieved = all(i(r.get("embedding_evaluated", 0)) == 1 for r in level_rows)
        ref_full = has_known_property_chain(chain, schema)
        _, ids = joint_pair_identifiers(chain)
        full_exact = all(i(r.get("exact_match", 0)) == 1 for r in level_rows)
        full_hit = fully_retrieved and all(i(r.get("hit_at_1", 0)) == 1 for r in level_rows)
        # Original known_subproperty_chain_recovered definition, retained
        # without altering the original baseline chain_metrics.csv.
        top1 = [str(r.get("top1_property", "") or "") for r in level_rows]
        recovered_full = bool(full_hit and recovered_property_chain(chain_id, top1, schema))
        paths.append({"model": model, "repetition": rep,
                      "chain_id": chain_id, "condition": cond,
                      "n_levels": len(chain.levels), "n_adjacent_edges": len(chain.levels)-1,
                      "complete_prediction_group": 1,
                      "all_levels_exact": int(full_exact),
                      "all_levels_hit_at_1": int(full_hit) if fully_retrieved else "",
                      "known_gold_subproperty_chain": int(ref_full),
                      "known_subproperty_chain_recovered": int(recovered_full) if ref_full and fully_retrieved else "",
                      "complete_expected_property_hierarchy_recovery": int(recovered_full) if ref_full and fully_retrieved else "",
                      "known_reference_status": "known_full_chain" if ref_full else "not_established_in_NELL",
                      "note": "No reference chain is unknown, NOT a hierarchy violation"})
        for idx in range(1, len(level_rows)):
            parent, child = level_rows[idx-1], level_rows[idx]
            parent_lv, child_lv = chain.levels[idx-1:idx+1]
            ref = adjacent_reference_status(parent_lv, child_lv, schema)
            known = bool(ref["known_forward_reference"])
            parent_top = str(parent.get("top1_property", "") or "")
            child_top = str(child.get("top1_property", "") or "")
            parent_gold = set(parent_lv.gold_properties)
            child_gold = set(child_lv.gold_properties)
            both_gold = parent_top in parent_gold and child_top in child_gold
            retrieved_forward = bool(parent_top and child_top and
                reachable_subproperty(child_top, parent_top, schema["parents"]))
            retrieved_reverse = bool(parent_top and child_top and
                reachable_subproperty(parent_top, child_top, schema["parents"]))
            eligible = known and fully_retrieved
            # A recovery must match BOTH level gold mappings plus asserted path.
            recovered = int(both_gold and retrieved_forward) if eligible else ""
            reversed_ref = int(retrieved_reverse) if eligible else ""
            reversed_gold = int(both_gold and retrieved_reverse) if eligible else ""
            matched_top5 = ""
            if eligible:
                def parse_top5(x):
                    if isinstance(x, list):
                        return x
                    try:
                        return json.loads(str(x))
                    except (json.JSONDecodeError, ValueError, TypeError):
                        return []
                p5 = set(parse_top5(parent.get("top5_properties", []))) & parent_gold
                c5 = set(parse_top5(child.get("top5_properties", []))) & child_gold
                matched_top5 = int(any(reachable_subproperty(c, p, schema["parents"])
                                       for c in c5 for p in p5))
            identifier = digest([model, rep, chain_id, cond, child_lv.level,
                              str(parent.get("generated_property", "")),
                              str(child.get("generated_property", "")),
                              str(parent.get("generated_definition", "")),
                              str(child.get("generated_definition", ""))])
            edge = {
                "model": model, "repetition": rep, "chain_id": chain_id,
                "condition": cond, "parent_level": parent_lv.level,
                "child_level": child_lv.level,
                "parent_pair_id": ids[parent_lv.level-1],
                "child_pair_id": ids[child_lv.level-1],
                "parent_source_class": parent_lv.source, "parent_target_class": parent_lv.target,
                "child_source_class": child_lv.source, "child_target_class": child_lv.target,
                "parent_generated_property": parent.get("generated_property", ""),
                "parent_generated_definition": parent.get("generated_definition", ""),
                "child_generated_property": child.get("generated_property", ""),
                "child_generated_definition": child.get("generated_definition", ""),
                "parent_top1_reference": parent_top, "child_top1_reference": child_top,
                "known_forward_reference": ref["known_forward_reference"],
                "known_reverse_reference": ref["known_reverse_reference"],
                "reference_status": ref["reference_status"],
                "known_forward_reference_property_pairs": ref["known_forward_pairs"],
                "known_reverse_reference_property_pairs": ref["known_reverse_pairs"],
                "both_top1_in_appropriate_gold": int(both_gold) if fully_retrieved else "",
                "retrieved_top1_subproperty_link": int(retrieved_forward) if fully_retrieved else "",
                "retrieved_top1_reverse_link": int(retrieved_reverse) if fully_retrieved else "",
                "adjacent_expected_hierarchy_recovered": recovered,
                "adjacent_expected_hierarchy_recovered_at5": matched_top5,
                "reversal_when_expected_specialization": reversed_ref,
                "gold_constrained_reversal": reversed_gold,
                "semantic_review_id": identifier,
                "semantic_review_eligible": int(
                    bool(parent.get("generated_property") and parent.get("generated_definition") and
                         child.get("generated_property") and child.get("generated_definition") and
                         i(parent.get("valid_output", 0)) and i(child.get("valid_output", 0)) and
                         not i(parent.get("abstained", 0)) and not i(child.get("abstained", 0)))),
            }
            edges.append(edge)
            if edge["semantic_review_eligible"]:
                review_candidates.append(edge)
    write_csv(new_file("property_hierarchy_edges.csv"), edges)
    write_csv(new_file("property_hierarchy_chains.csv"), paths)
    return edges, paths, review_candidates


def semantic_review_export(review: list[dict]) -> list[dict]:
    """Blinded semantic data: NO NELL property labels or reference hierarchy.

    Human instructions: assess CHILD property meaning relative to PARENT
    independently of class hierarchy restrictions; strict specialization
    needs predicate entailment, not merely narrower domain/range.
    """
    seen = set()
    template = []
    for edge in review:
        review_id = edge["semantic_review_id"]
        if review_id in seen:
            continue
        seen.add(review_id)
        template.append({
            "review_id": review_id,
            "parent_source_class": edge["parent_source_class"],
            "parent_target_class": edge["parent_target_class"],
            "child_source_class": edge["child_source_class"],
            "child_target_class": edge["child_target_class"],
            "parent_property_name": edge["parent_generated_property"],
            "parent_definition": edge["parent_generated_definition"],
            "child_property_name": edge["child_generated_property"],
            "child_definition": edge["child_generated_definition"],
            "reviewer_1_label": "", "reviewer_2_label": "", "adjudicated_label": "",
            "reviewer_notes": "",
        })
    write_csv(new_file("semantic_review_template.csv"), template)
    write_csv(new_file("semantic_review_lookup.csv"), [
        {"review_id": x["semantic_review_id"], "model": x["model"],
         "repetition": x["repetition"], "chain_id": x["chain_id"],
         "condition": x["condition"], "child_level": x["child_level"]}
        for x in review])
    instructions = (
        "BLINDED SEMANTIC PROPERTY HIERARCHY REVIEW\n"
        "Do not look at reference property labels or NELL subPropertyOf statements.\n"
        "Assign each row one of: strict_specialization, equivalent, "
        "compatible_not_entailed, reverse_entailment, incompatible, "
        "insufficient_information.\n"
        "Definition: strict_specialization means the child PREDICATE MEANING "
        "logically entails the parent PREDICATE MEANING, beyond class-name "
        "narrowing; equivalent means the meanings coincide.\n"
        "Have two blinded reviewers independently assign labels, reconcile "
        "disagreements and record adjudicated_label.\n"
        "Copy semantic_review_template.csv to semantic_review_annotations.csv, "
        "enter the labels there, and rerun for aggregated human judgments.\n"
        "No annotations = no semantic correctness metric.\n"
        "Generated meaning judgments and reference-recovery metrics must "
        "be reported separately.\n"
    )
    new_file("semantic_review_instructions.txt").write_text(instructions, encoding="utf8")
    return template


def semantic_judge_prompt(row: dict) -> str:
    return ("Judge whether the meaning of the CHILD property is a strict semantic "
            "specialization of the PARENT property, independently of class restrictions.\n"
            f"Parent property: {row['parent_property_name']}\n"
            f"Parent definition: {row['parent_definition']}\n"
            f"Child property: {row['child_property_name']}\n"
            f"Child definition: {row['child_definition']}\n"
            "Choose exactly one judgment label. Do NOT infer relation entailment "
            "merely because a domain or range class is more specific.\n")


def optional_semantic_judge(template: list[dict], budget: ApiBudget) -> dict:
    if RUN_SEMANTIC_JUDGE and not SEMANTIC_JUDGE_MODEL:
        raise ValueError("Set SEMANTIC_JUDGE_MODEL before enabling the optional judge")
    prior = cached_successes("semantic_judge_cache.jsonl")
    pending = []
    if RUN_SEMANTIC_JUDGE:
        for row in template:
            prompt = semantic_judge_prompt(row)
            params = {"max_output_tokens": 500, "store": False, "reasoning": {"effort": "none"}}
            if SEMANTIC_JUDGE_TEMPERATURE is not None:
                params["temperature"] = float(SEMANTIC_JUDGE_TEMPERATURE)
            key = digest([V4_VERSION, "semantic_judge", row["review_id"],
                       SYSTEM_JUDGE, prompt, SEMANTIC_JUDGE_MODEL, params])
            if key in prior:
                continue
            pending.append((key, row, prompt, params))
    selected = budget.select(pending)

    def work(item):
        key, row, prompt, params = item
        result = api_response(SEMANTIC_JUDGE_MODEL, prompt, SYSTEM_JUDGE,
                              MeaningJudgment, params)
        rec = {"call_id": key, "review_id": row["review_id"],
               "model": SEMANTIC_JUDGE_MODEL, "system_instructions": SYSTEM_JUDGE,
               "user_prompt": prompt, "request_parameters": params,
               "completed_utc": datetime.now(timezone.utc).isoformat(), **result}
        append_jsonl(new_file("semantic_judge_cache.jsonl"), rec)
        budget.used()
        return rec

    successful = {}
    for done, (item, rec) in enumerate(parallel_results(selected, work), 1):
        print(f"[JUDGE {done}/{len(selected)}] {rec['review_id']} => {rec['status']}")
        if rec["status"] == "ok":
            successful[item[0]] = rec
    for key, row, prompt, params in selected:
        if key in successful:
            prior[key] = successful[key]
    by_review = {rec["review_id"]: rec for rec in prior.values()
                 if rec.get("review_id") is not None}
    write_csv(new_file("semantic_judge_predictions.csv"), [
        {"review_id": rev, "judge_model": rec.get("model"),
         "judgment": rec["data"].get("label", ""),
         "rationale": rec["data"].get("rationale", ""),
         "note": "optional LLM proxy; NOT a verified ontology axiom"}
        for rev, rec in by_review.items()])
    return by_review


def merge_semantic_reviews(template: list[dict], judges: dict,
                           edges: list[dict]) -> tuple[list[dict],list[dict]]:
    human_path = new_file("semantic_review_annotations.csv")
    human = {}
    if human_path.exists():
        with human_path.open(encoding="utf8", newline="") as f:
            human = {r.get("review_id"): r for r in csv.DictReader(f)}
    all_ids = {x["review_id"] for x in template}
    unknown = sorted(set(human)-all_ids)
    if unknown:
        raise ValueError(f"Manual semantic annotation has {len(unknown)} unrecognized review IDs")
    valid_labels = {"strict_specialization", "equivalent", "compatible_not_entailed",
                    "reverse_entailment", "incompatible", "insufficient_information"}
    results = []
    for row in template:
        review_id = row["review_id"]
        h = human.get(review_id, {})
        label = (h.get("adjudicated_label") or "").strip()
        if label and label not in valid_labels:
            raise ValueError(f"Invalid human judgment {label!r} for review {review_id}")
        judge = judges.get(review_id, {})
        judge_label = judge.get("data", {}).get("label", "")
        results.append({
            "review_id": review_id, "human_adjudicated_label": label,
            "human_reviewer_1_label": h.get("reviewer_1_label", ""),
            "human_reviewer_2_label": h.get("reviewer_2_label", ""),
            "llm_judge_label": judge_label,
            "human_strict_specialization": int(label == "strict_specialization") if label else "",
            "llm_judge_strict_specialization": int(judge_label == "strict_specialization") if judge_label else "",
            "judgment_status": "human_adjudicated" if label else (
                "llm_proxy_only" if judge_label else "pending_unjudged"),
        })
    write_csv(new_file("semantic_consistency_labels.csv"), results)
    lookup = {r["review_id"]: r for r in results}
    augmented = []
    for edge in edges:
        x = lookup.get(edge["semantic_review_id"], {})
        augmented.append({**edge,
                          "human_semantic_specialization": x.get("human_strict_specialization", ""),
                          "llm_semantic_specialization_proxy": x.get("llm_judge_strict_specialization", ""),
                          "semantic_judgment_status": x.get("judgment_status", "not_eligible")})
    write_csv(new_file("property_hierarchy_edges_with_semantic.csv"), augmented)
    return results, augmented


def class_compliance_summary(completed: dict, proposals: list[dict],
                             chains: list[Chain]) -> list[dict]:
    by_group = defaultdict(list)
    for row in proposals:
        by_group[(row["model"], i(row["repetition"]), row["chain_id"])].append(row)
    result = []
    by_run_cond = defaultdict(list)
    for (model, rep, chain_id, cond), level_rows in completed.items():
        ch = next(x for x in chains if x.chain_id == chain_id)
        if cond == FREE_CONDITION:
            submitted = by_group.get((model, rep, chain_id), [])
            usable = [x for x in submitted if i(x["property_usable"])]
            within_paths = sum(i(x["valid_path_class_pair"]) for x in usable)
            same_level = sum(i(x["corresponding_level"]) for x in usable)
            cross = sum(i(x["cross_level_selection"]) for x in usable)
            invalid = sum(i(x["invalid_or_ambiguous_class"]) for x in usable)
            matched_unique = {x["matched_baseline_pair_id"] for x in usable
                              if i(x["corresponding_level"])}
            all_selected_pairs = {x["matched_baseline_pair_id"] for x in submitted
                                  if i(x["corresponding_level"])}
            result_row = {
                "model": model, "repetition": rep, "condition": cond,
                "chain_id": chain_id, "n_reference_corresponding_pairs": len(ch.levels),
                "n_proposed": len(submitted), "n_usable_generated_relations":len(usable),
                "n_unusable_or_abstained":len(submitted)-len(usable),
                "n_valid_path_pairs": within_paths,
                "n_corresponding_level_proposals": same_level,
                "n_cross_level_selections": cross,
                "n_invalid_or_ambiguous_class_proposals": invalid,
                "n_unique_expected_pairs_selected": len(matched_unique),
                "n_unique_expected_pairs_named_including_abstentions":len(all_selected_pairs),
                "observed_level_compliance_given_valid_pair": (same_level/within_paths if within_paths else ""),
                "selected_reference_pair_recall": len(matched_unique)/len(ch.levels),
                "named_reference_pair_recall_including_abstentions":len(all_selected_pairs)/len(ch.levels),
                "compliance_origin": "LLM_INDEPENDENT_SELECTION",
                "off_level_interpretation": "cross-level pair permitted by prompt; not inherently invalid ontology property",
            }
        else:
            # Input pairs are predetermined. Report 1.0 only as a protocol
            # constraint, not as a learned behavior or independent result.
            result_row = {
                "model": model, "repetition": rep, "condition": cond,
                "chain_id": chain_id, "n_reference_corresponding_pairs": len(ch.levels),
                "n_proposed": len(level_rows),
                "n_usable_generated_relations":sum(i(r.get("valid_output",0)) and not i(r.get("abstained",0)) for r in level_rows),
                "n_unusable_or_abstained":sum(not (i(r.get("valid_output",0)) and not i(r.get("abstained",0))) for r in level_rows),
                "n_valid_path_pairs": len(level_rows),
                "n_corresponding_level_proposals": len(level_rows),
                "n_cross_level_selections": 0,
                "n_invalid_or_ambiguous_class_proposals": 0,
                "n_unique_expected_pairs_selected": len(ch.levels),
                "n_unique_expected_pairs_named_including_abstentions":len(ch.levels),
                "observed_level_compliance_given_valid_pair": "",
                "selected_reference_pair_recall": "",
                "named_reference_pair_recall_including_abstentions":"",
                "compliance_origin": "GUARANTEED_BY_INPUT_PAIR_DESIGN",
                "off_level_interpretation": "not an LLM class-pair-selection test",
            }
        by_run_cond[(model, rep, cond)].append(result_row)
        result.append(result_row)
    write_csv(new_file("class_hierarchy_compliance_per_chain.csv"), result)
    output = []
    for (model, rep, cond), rows in sorted(by_run_cond.items()):
        total_proposals = sum(r["n_proposed"] for r in rows)
        total_usable = sum(r["n_usable_generated_relations"] for r in rows)
        valid = sum(r["n_valid_path_pairs"] for r in rows)
        matched = sum(r["n_corresponding_level_proposals"] for r in rows)
        expected = sum(r["n_reference_corresponding_pairs"] for r in rows)
        unique_selected = sum(r["n_unique_expected_pairs_selected"] for r in rows)
        output.append({
            "model": model, "repetition": rep, "condition": cond,
            "n_complete_chains": len(rows),
            "n_reference_pairs": expected,
            "n_proposals": total_proposals, "n_usable_generated_relations":total_usable,
            "n_unusable_or_abstained_proposals":sum(r["n_unusable_or_abstained"] for r in rows),
            "n_valid_path_pairs": valid,
            "n_corresponding_level_proposals": matched,
            "n_cross_level_selections": sum(r["n_cross_level_selections"] for r in rows),
            "n_invalid_class_proposals": sum(r["n_invalid_or_ambiguous_class_proposals"] for r in rows),
            "observed_level_compliance_given_valid_pair": (matched/valid if valid and cond == FREE_CONDITION else ""),
            "observed_level_compliance_given_all_usable_relationships": (matched/total_usable if total_usable and cond == FREE_CONDITION else ""),
            "intended_correspondence_pair_recall": (unique_selected/expected if expected and cond == FREE_CONDITION else ""),
            "intended_correspondence_pair_identification_including_abstentions":(
                sum(r["n_unique_expected_pairs_named_including_abstentions"] for r in rows)/expected
                if expected and cond == FREE_CONDITION else ""),
            "input_design_compliance": 1 if cond != FREE_CONDITION else "",
            "compliance_kind": "independently_selected" if cond == FREE_CONDITION else "design_enforced_not_independently_evaluated",
        })
    write_csv(new_file("class_hierarchy_compliance.csv"), output)
    return output


def condition_summaries(completed: dict, edges: list[dict], paths: list[dict],
                        chains: list[Chain]) -> dict[str,list[dict]]:
    edge_index = defaultdict(list)
    for edge in edges:
        edge_index[(edge["model"], i(edge["repetition"]), edge["chain_id"], edge["condition"])].append(edge)
    path_index = {(p["model"], i(p["repetition"]), p["chain_id"], p["condition"]):p
                  for p in paths}
    individual, complete, property_sums, by_depth, chain_units = [], [], [], [], []
    grouped = defaultdict(list)
    for key, rows in completed.items():
        grouped[(key[0], key[1], key[3])].append((key, rows))
    for (model, rep, condition), groups in sorted(grouped.items()):
        all_levels = [r for _,rows in groups for r in rows]
        unique_pairs = defaultdict(list)
        for r in all_levels:
            unique_pairs[(r["source_uri"], r["target_uri"])].append(r)
        indiv = {"model":model, "repetition":rep, "condition":condition,
                 "n_complete_chains":len(groups), "n_level_occurrences":len(all_levels),
                 "n_unique_pairs":len(unique_pairs),
                 "valid_rate":float(np.mean([i(x.get("valid_output",0)) for x in all_levels])),
                 "abstain_rate":float(np.mean([i(x.get("abstained",0)) for x in all_levels]))}
        for m in RECOVERY_METRICS:
            present = [as_num(r.get(m)) for r in all_levels]
            arr = [x for x in present if x is not None]
            # Cosine exists only for a non-abstaining generated property;
            # its mean is deliberately CONDITIONAL on available scores.
            indiv[m] = (float(np.mean(arr)) if (arr and
                        (m == "best_gold_cosine" or len(arr) == len(all_levels))) else "")
            if m == "best_gold_cosine":
                indiv["n_best_gold_cosine_evaluated"] = len(arr)
                indiv["best_gold_cosine_mean_is_conditional"] = 1
            pair_arr = []
            for pr in unique_pairs.values():
                vals = [as_num(r.get(m)) for r in pr]
                numeric_vals = [v for v in vals if v is not None]
                if numeric_vals and (m == "best_gold_cosine" or len(numeric_vals) == len(vals)):
                    pair_arr.append(float(np.mean(numeric_vals)))
            indiv[f"unique_pair_macro_{m}"] = (
                float(np.mean(pair_arr)) if pair_arr and
                (m == "best_gold_cosine" or len(pair_arr) == len(unique_pairs)) else "")
        # Legacy compatibility: original Recall@k aliases are actually Hit@k.
        indiv["recall_at_1"] = indiv.get("hit_at_1", "")
        indiv["recall_at_5"] = indiv.get("hit_at_5", "")
        individual.append(indiv)

        chain_set = [path_index[key] for key, _ in groups]
        complete.append({
            "model":model, "repetition":rep, "condition":condition,
            "n_complete_chains":len(groups),
            "n_known_full_property_chains":sum(i(p["known_gold_subproperty_chain"]) for p in chain_set),
            "fraction_chains_all_levels_exact":float(np.mean([i(p["all_levels_exact"]) for p in chain_set])),
            "fraction_chains_all_levels_hit_at_1":mean_values([p["all_levels_hit_at_1"] for p in chain_set]),
            "known_subproperty_chain_recovery_rate":mean_values([
                p["known_subproperty_chain_recovered"] for p in chain_set
                if i(p["known_gold_subproperty_chain"]) == 1]),
            "note": "Known-property-chain recovery restricted to NELL-confirmed positive chains",
        })
        edge_group = [e for key,_ in groups for e in edge_index[key]]
        eligible = [e for e in edge_group if i(e["known_forward_reference"]) == 1]
        prop_line = {
            "model":model, "repetition":rep, "condition":condition,
            "n_complete_chains":len(groups), "n_adjacent_edges":len(edge_group),
            "n_known_forward_reference_edges":len(eligible),
            "n_no_known_forward_reference_edges":len(edge_group)-len(eligible),
            "adjacent_expected_hierarchy_recovery_rate":mean_values([
                x["adjacent_expected_hierarchy_recovered"] for x in eligible]),
            "adjacent_expected_hierarchy_recovery_at5_rate":mean_values([
                x["adjacent_expected_hierarchy_recovered_at5"] for x in eligible]),
            "expected_specialization_reversal_rate":mean_values([
                x["reversal_when_expected_specialization"] for x in eligible]),
            "gold_constrained_reversal_rate":mean_values([
                x["gold_constrained_reversal"] for x in eligible]),
            "human_semantic_specialization_rate":mean_values([
                x.get("human_semantic_specialization", "") for x in edge_group]),
            "n_human_semantic_labels":sum(x.get("human_semantic_specialization", "") != "" for x in edge_group),
            "llm_proxy_specialization_rate":mean_values([
                x.get("llm_semantic_specialization_proxy", "") for x in edge_group]),
            "n_llm_proxy_labels":sum(x.get("llm_semantic_specialization_proxy", "") != "" for x in edge_group),
            "note": "No known NELL subproperty link != violation; LLM judgment != verified entailment",
        }
        property_sums.append(prop_line)

        for key,rows in groups:
            path = path_index[key]
            es = edge_index[key]
            # The chain is the independent resampling unit (though overlapping
            # class pairs mean even chains are not fully independent).
            chain_row = {
                "model": model, "repetition":rep, "condition":condition,
                "chain_id":key[2], "n_levels":len(rows),
                "n_known_positive_adjacent_edges":sum(i(e["known_forward_reference"]) for e in es),
                "mean_lower_level_hit_at_1":mean_values([r.get("hit_at_1") for r in rows[1:]]),
                "deep_adjacent_expected_hierarchy_recovery":mean_values([
                    e["adjacent_expected_hierarchy_recovered"] for e in es
                    if i(e["known_forward_reference"]) and i(e["child_level"])>=3]),
                "mean_full_chain_hit_at_1":mean_values([r.get("hit_at_1") for r in rows]),
                "all_levels_hit_at_1":path["all_levels_hit_at_1"],
                "all_levels_exact":path["all_levels_exact"],
                "known_subproperty_chain_recovered":path["known_subproperty_chain_recovered"],
                "adjacent_expected_hierarchy_recovery":mean_values([
                    e["adjacent_expected_hierarchy_recovered"] for e in es if i(e["known_forward_reference"])]),
                "expected_specialization_reversal":mean_values([
                    e["reversal_when_expected_specialization"] for e in es if i(e["known_forward_reference"])]),
            }
            for m in RECOVERY_METRICS:
                chain_row[f"mean_lower_{m}"] = mean_values([r.get(m) for r in rows[1:]])
                chain_row[f"mean_depth3plus_{m}"] = mean_values([r.get(m) for r in rows[2:]])
                chain_row[f"mean_full_{m}"] = mean_values([r.get(m) for r in rows])
            chain_units.append(chain_row)

        depth_groups = defaultdict(list)
        for _, rows in groups:
            for r in rows:
                depth_groups[i(r["level"])].append(r)
        for d, rs in sorted(depth_groups.items()):
            des = [e for e in edge_group if i(e["child_level"])==d]
            eligible_d = [e for e in des if i(e["known_forward_reference"])]
            by_depth.append({
                "model":model, "repetition":rep, "condition":condition,
                "level":d, "n_level_occurrences":len(rs),
                "n_known_property_edges_ending_here":len(eligible_d),
                **{m:mean_values([r.get(m) for r in rs]) for m in RECOVERY_METRICS},
                "adjacent_known_property_hierarchy_recovered":mean_values([
                    e["adjacent_expected_hierarchy_recovered"] for e in eligible_d]),
                "reversal_where_positive_hierarchy_expected":mean_values([
                    e["reversal_when_expected_specialization"] for e in eligible_d]),
                "human_semantic_specialization_rate":mean_values([
                    e.get("human_semantic_specialization", "") for e in des]),
            })
    outputs = {
        "individual_semantic_recovery.csv": individual,
        "complete_chain_recovery.csv":complete,
        "property_hierarchy_recovery.csv":property_sums,
        "performance_by_depth.csv":by_depth,
        "per_chain_for_paired_inference.csv":chain_units,
    }
    for filename, recs in outputs.items():
        write_csv(new_file(filename), recs)
    return outputs


def mean_values(values) -> float | str:
    vals = [as_num(x) for x in values]
    vals = [x for x in vals if x is not None]
    return float(np.mean(vals)) if vals else ""


def bootstrap_ci(values: list[float], seed_id: Any) -> tuple[float,float]:
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(int(digest([RANDOM_SEED, seed_id]),16))
    arr = np.asarray(values, dtype=float)
    N = BOOTSTRAP_SAMPLES_V4 or BOOTSTRAP_SAMPLES
    boot = rng.choice(arr, size=(N, len(arr)), replace=True).mean(axis=1)
    return float(np.quantile(boot,0.025)), float(np.quantile(boot,0.975))


def compare_chains(chain_rows: list[dict]) -> list[dict]:
    by_key = {(r["model"], i(r["repetition"]), r["chain_id"], r["condition"]):r
              for r in chain_rows}
    group = defaultdict(set)
    for model, rep, chain_id, cond in by_key:
        group[(model,rep)].add(chain_id)
    records = []
    metrics = ["mean_lower_"+m for m in RECOVERY_METRICS] + [
        "mean_full_hit_at_1", "all_levels_hit_at_1", "all_levels_exact",
        "known_subproperty_chain_recovered", "adjacent_expected_hierarchy_recovery",
        "expected_specialization_reversal",
    ]
    for (model, rep), chain_ids in sorted(group.items()):
        for treatment, control, name in CONTRASTS_V4:
            deep_only_metrics = (["mean_depth3plus_"+m for m in RECOVERY_METRICS] +
                                 ["deep_adjacent_expected_hierarchy_recovery"])
            # C16/C17 are intentionally identical until level 3. Report
            # their substantive comparison only where the contexts differ.
            metrics_here = deep_only_metrics if name == "cumulative_vs_immediate" else metrics
            for metric in metrics_here:
                paired = []
                for cid in sorted(chain_ids):
                    a = by_key.get((model,rep,cid,treatment))
                    b = by_key.get((model,rep,cid,control))
                    if a is None or b is None:
                        continue
                    x,y = as_num(a.get(metric)),as_num(b.get(metric))
                    if x is not None and y is not None:
                        paired.append((cid,x,y))
                if not paired:
                    continue
                diffs=[x-y for _,x,y in paired]
                lo, hi=bootstrap_ci(diffs, [model,rep,treatment,control,metric])
                records.append({
                    "model":model,"repetition":rep,"contrast":name,
                    "treatment":treatment,"baseline":control,"metric":metric,
                    "n_paired_complete_chains":len(diffs),
                    "mean_paired_difference":float(np.mean(diffs)),
                    "comparison_level_scope": "level_3_and_below_only" if name == "cumulative_vs_immediate" else (
                        "all_levels" if metric in {"mean_full_hit_at_1","all_levels_hit_at_1","all_levels_exact",
                                                   "known_subproperty_chain_recovered"} else "lower_levels_or_adjacent_edges"),
                    "ci_95_lower_chain_bootstrap":lo,
                    "ci_95_upper_chain_bootstrap":hi,
                    "n_positive_difference_chains":sum(d>0 for d in diffs),
                    "n_negative_difference_chains":sum(d<0 for d in diffs),
                    "note":"Chain-resampled paired bootstrap; overlapping class-pair dependence remains; "
                           "positive hierarchy recovery only for NELL-known links",
                })
    write_csv(new_file("paired_condition_contrasts.csv"), records)
    return records


def completion_report(completed: dict, chains: list[Chain]) -> list[dict]:
    out = []
    for model in GENERATION_MODELS:
        for rep in range(1,REPETITIONS+1):
            for cond in ALL_CONDITIONS:
                present = [k[2] for k in completed if k[0] == model and k[1] == rep and k[3] == cond]
                out.append({"model": model, "repetition": rep, "condition": cond,
                            "n_complete_chains":len(present),
                            "n_expected_chains":len(chains),
                            "full_run_complete":int(len(present)==len(chains)),
                            "n_incomplete_chains":len(chains)-len(present),
                            "note":"No missing API call or incomplete chain is silently scored as zero"})
    write_csv(new_file("run_completion.csv"), out)
    return out


def aggregate_runs(summaries: dict[str,list[dict]], completion: list[dict],
                   contrasts: list[dict], compliance: list[dict]) -> None:
    full={(x["model"],i(x["repetition"]),x["condition"]) for x in completion
          if i(x["full_run_complete"])==1}
    filenames = ["individual_semantic_recovery.csv", "complete_chain_recovery.csv",
                 "property_hierarchy_recovery.csv", "performance_by_depth.csv"]
    by_metric = []
    for filename in filenames:
        rows = summaries[filename]
        for r in rows:
            if (r["model"],i(r["repetition"]),r["condition"]) not in full:
                continue
            metric_names = {
                "individual_semantic_recovery.csv": RECOVERY_METRICS + tuple(
                    "unique_pair_macro_"+m for m in RECOVERY_METRICS),
                "complete_chain_recovery.csv": (
                    "fraction_chains_all_levels_exact", "fraction_chains_all_levels_hit_at_1",
                    "known_subproperty_chain_recovery_rate"),
                "property_hierarchy_recovery.csv": (
                    "adjacent_expected_hierarchy_recovery_rate",
                    "adjacent_expected_hierarchy_recovery_at5_rate",
                    "expected_specialization_reversal_rate",
                    "human_semantic_specialization_rate", "llm_proxy_specialization_rate"),
                "performance_by_depth.csv": RECOVERY_METRICS + (
                    "adjacent_known_property_hierarchy_recovered",
                    "reversal_where_positive_hierarchy_expected", "human_semantic_specialization_rate"),
            }[filename]
            for m in metric_names:
                v = as_num(r.get(m))
                if v is not None:
                    by_metric.append({"model":r["model"],"repetition":i(r["repetition"]),
                                      "condition":r["condition"],"level":r.get("level", ""),
                                      "report":filename,"metric":m,"value":v})
    # Independently selected compliance metrics are aggregated separately.
    for r in compliance:
        if (r["model"],i(r["repetition"]),r["condition"]) not in full:
            continue
        for m in ("observed_level_compliance_given_valid_pair", "intended_correspondence_pair_recall"):
            v = as_num(r.get(m))
            if v is not None:
                by_metric.append({"model":r["model"],"repetition":i(r["repetition"]),
                                  "condition":r["condition"],"level":"",
                                  "report":"class_hierarchy_compliance.csv", "metric":m,"value":v})
    grouped=defaultdict(list)
    for r in by_metric:
        grouped[(r["model"],r["condition"],r["report"],r["level"],r["metric"])].append(r["value"])
    across_runs=[]
    for (model,cond,report,level,metric),vals in sorted(grouped.items()):
        lo,hi=bootstrap_ci(vals, ["runs",model,cond,report,level,metric])
        across_runs.append({"model":model,"condition":cond,"report":report,
                            "level":level,"metric":metric,
                            "n_fully_completed_runs":len(vals),
                            "mean":float(np.mean(vals)),
                            "sd":float(np.std(vals,ddof=1)) if len(vals)>1 else "",
                            "bootstrap_ci95_lower":lo,"bootstrap_ci95_upper":hi,
                            "note":"Run-level resampling descriptive; paired chain resampling in paired file"})
    write_csv(new_file("metrics_across_runs.csv"), across_runs)
    across_models=[]
    model_groups=defaultdict(list)
    for r in across_runs:
        model_groups[(r["condition"],r["report"],r["level"],r["metric"])].append(r)
    for (condition,report,level,metric),rows in sorted(model_groups.items()):
        vals=[r["mean"] for r in rows]
        across_models.append({
            "condition":condition,"report":report,"level":level,"metric":metric,
            "n_models_with_full_runs":len(vals),
            "models": [r["model"] for r in rows],
            "n_complete_runs_total":sum(r["n_fully_completed_runs"] for r in rows),
            "equal_model_mean":float(np.mean(vals)),
            "sd_across_model_means":float(np.std(vals,ddof=1)) if len(vals)>1 else "",
            "note":"Fixed-model descriptive average; not inference over all LLMs"})
    write_csv(new_file("metrics_across_models.csv"), across_models)

    # Across runs: average paired CHAIN differences at fixed model, as opposed
    # to misleading unpaired condition marginal means.
    contrast_groups=defaultdict(list)
    for r in contrasts:
        if ((r["model"],i(r["repetition"]),r["treatment"]) not in full or
            (r["model"],i(r["repetition"]),r["baseline"]) not in full):
            continue
        contrast_groups[(r["model"],r["contrast"],r["metric"])].append(r["mean_paired_difference"])
    contrasts_agg=[]
    for (model,contrast,metric),vals in sorted(contrast_groups.items()):
        lo,hi=bootstrap_ci(vals,["paired_runs",model,contrast,metric])
        contrasts_agg.append({"model":model,"contrast":contrast,"metric":metric,
                              "n_fully_completed_paired_runs":len(vals),
                              "mean_difference_across_runs":float(np.mean(vals)),
                              "sd_across_runs":float(np.std(vals,ddof=1)) if len(vals)>1 else "",
                              "run_bootstrap_ci95_lower":lo,"run_bootstrap_ci95_upper":hi,
                              "note":"Paired chain-bootstrap intervals per run are in paired_condition_contrasts.csv"})
    write_csv(new_file("paired_contrasts_across_runs.csv"), contrasts_agg)
    # Equal model weighting of within-model, across-run paired effects.
    models_by_contrast = defaultdict(list)
    for row in contrasts_agg:
        models_by_contrast[(row["contrast"],row["metric"])].append(row)
    model_contrasts = []
    for (contrast,metric),rows in sorted(models_by_contrast.items()):
        vals = [r["mean_difference_across_runs"] for r in rows]
        model_contrasts.append({"contrast":contrast,"metric":metric,
                                "n_models":len(vals),
                                "model_names":[r["model"] for r in rows],
                                "equal_model_mean_paired_difference":float(np.mean(vals)),
                                "sd_across_model_means":float(np.std(vals,ddof=1)) if len(vals)>1 else "",
                                "note":"Fixed-model descriptive mean, NOT a new p-value"})
    write_csv(new_file("paired_contrasts_across_models.csv"), model_contrasts)


def run_extension(original_evaluated: list[dict], chains: list[Chain], schema: dict) -> None:
    index=original_call_index(chains)
    anchors=successful_original_calls()
    donors=select_incorrect_donors(chains,schema)
    write_v4_manifest(chains,schema,donors)
    write_csv(new_file("incorrect_donor_audit.csv"),[
        {"target_chain_id":chain_id,"target_child_level":lv,**v}
        for (chain_id,lv),v in sorted(donors.items())])
    write_extension_templates(chains)
    budget=ApiBudget(MAX_NEW_API_CALLS_PER_EXECUTION)
    run_sequential(chains,schema,donors,index,anchors,budget)
    run_free_pairs(chains,budget)
    seq=flatten_sequential(chains,index,anchors,schema,donors)
    free,proposals=flatten_free_pairs(chains)
    new_eval=evaluate_new_predictions(chains,schema,seq,free)
    all_eval = original_evaluated + new_eval
    actual_rows, full_rows = assemble_report_rows(all_eval, chains)
    write_consolidated_reports(actual_rows, chains)
    write_csv(OUTPUT_DIR / "details" / "all_conditions" / "full_chain_reference_evaluation_with_anchors.csv", full_rows)
    completed=complete_predictions(full_rows,chains)
    progress=completion_report(completed,chains)
    if not completed:
        print("Preview/completion reports created; no complete prediction chains available yet")
        return
    edges,paths,review=hierarchical_evaluation(completed,chains,schema)
    template=semantic_review_export(review)
    judges=optional_semantic_judge(template,budget)
    labels,edges_with_semantic=merge_semantic_reviews(template,judges,edges)
    summaries=condition_summaries(completed,edges_with_semantic,paths,chains)
    compliance=class_compliance_summary(completed,proposals,chains)
    contrasts=compare_chains(summaries["per_chain_for_paired_inference.csv"])
    write_group_hierarchy_reports(summaries, compliance)
    compare_full_chain_outcomes(summaries["per_chain_for_paired_inference.csv"])
    aggregate_runs(summaries,progress,contrasts,compliance)
    print("V4 outputs:",outdir())
    print("Completed model/run/chain/condition groups:",len(completed))
    print("New billable calls attempted this execution:",budget.attempted)
    print("Detailed baseline/fixed reports and consolidated chain reports saved in separate folders")


# Consolidated reports across C0-C22
# Distinguish newly generated/evaluated levels from reused anchors. Fixed
# context arms have no generated result at one endpoint. A C2 endpoint may
# be added ONLY to descriptive composite-chain reports, not the primary
# per-level outcomes or paired intervention contrasts.
CONDITION_GROUPS = (
    ("01_class_context", range(0, 6)),
    ("02_fixed_property_context", range(6, 10)),
    ("03_property_hierarchy_constraints", range(10, 16)),
    ("04_sequential_generation", range(16, 20)),
    ("05_reference_and_negative_controls", range(20, 22)),
    ("06_free_class_pair_selection", range(22, 23)),
)
CONDITION_BY_NUMBER = {int(c.split("_")[0][1:]): c for c in ALL_CONDITIONS}
GROUP_BY_NUMBER = {n: g for g, ns in CONDITION_GROUPS for n in ns}
OLD_NUMBERS = {n: n for n in range(8)} | {n: n-2 for n in range(10,18)} | {n: n-4 for n in range(20,23)}
NEW_NUMBERS = {8,9,18,19}
REPORT_METRICS = RECOVERY_METRICS + ("valid_output", "abstained")


def number(condition: str) -> int:
    return int(condition.split("_")[0][1:])


def eligible_level(n: int, level: int, depth: int) -> bool:
    if n in (8,9,18,19):
        return level < depth
    if n in (6,7,10,11,12,13,14,15,16,17,20,21):
        return level > 1
    return True


def assemble_report_rows(rows: list[dict], chains: list[Chain]) -> tuple[list[dict], list[dict]]:
    """Return intervention rows and separate full-chain (composite) rows."""
    depth = {c.chain_id: len(c.levels) for c in chains}
    baseline = {(r["model"], i(r["repetition"]), r["chain_id"], i(r["level"])): r
                for r in rows if r["condition"] == CONDITION_BY_NUMBER[2]}
    actual, full = [], []
    seen = set()
    for r in rows:
        n = number(r["condition"])
        lv, d = i(r["level"]), depth[r["chain_id"]]
        key = (r["model"], i(r["repetition"]), r["chain_id"], n, lv)
        if key in seen:
            raise RuntimeError(f"Duplicate prediction: {key}")
        seen.add(key)
        a = dict(r, condition_no=f"C{n}", experiment_group=GROUP_BY_NUMBER[n],
                 is_shared_anchor=int(not eligible_level(n, lv, d)),
                 eligible_intervention_level=int(eligible_level(n, lv, d)),
                 is_composite_fixed_context_anchor=0)
        full.append(a)
        if a["eligible_intervention_level"]:
            actual.append(a)
    for (model, rep, cid, lv), r in baseline.items():
        for cond in FIXED_CONDITIONS:
            n = number(cond)
            if eligible_level(n, lv, depth[cid]):
                continue
            full.append(dict(r, condition=cond, condition_no=f"C{n}",
                             experiment_group=GROUP_BY_NUMBER[n], is_shared_anchor=1,
                             eligible_intervention_level=0, is_composite_fixed_context_anchor=1,
                             original_C2_call_id=r["call_id"], prediction_status="composite_C2_endpoint"))
    return actual, full


def strict_metric_mean(rows, metric):
    vals = [as_num(r.get(metric, "")) for r in rows]
    present = [v for v in vals if v is not None]
    # Cosine is conditional on a usable prediction. Other metrics must be
    # available for every included prediction, or the summary stays blank.
    return float(np.mean(present)) if present and (metric == "best_gold_cosine" or len(present) == len(vals)) else ""


def level_summary(rows: list[dict]) -> dict:
    pairs = defaultdict(list)
    for r in rows:
        pairs[(r["source_uri"], r["target_uri"])].append(r)
    out = {"n_observed_eligible_levels":len(rows),
           "n_chains":len({r["chain_id"] for r in rows}), "n_unique_pairs":len(pairs),
           "n_usable_predictions":sum(i(r["valid_output"]) and not i(r["abstained"]) for r in rows),
           "n_blocked_context":sum(r.get("extension_status") == "blocked_parent" for r in rows),
           "n_context_with_unavailable_marker":sum(bool(r.get("context_status")) and
               any(x not in {"usable", "name_only_missing_schema_definition", "no_context", "model_selected_pair"}
                   for x in str(r["context_status"]).split(";")) for r in rows),
           "n_context_missing_oracle_definition":sum("name_only_missing_schema_definition" in
               str(r.get("context_status", "")) for r in rows),
           "n_best_gold_cosine_evaluated":sum(as_num(r.get("best_gold_cosine")) is not None for r in rows)}
    for metric in REPORT_METRICS:
        out[metric] = strict_metric_mean(rows, metric)
        pm = [strict_metric_mean(rs, metric) for rs in pairs.values()]
        usable = [v for v in pm if v != ""]
        out["unique_pair_macro_"+metric] = (float(np.mean(usable)) if usable and
            (metric == "best_gold_cosine" or len(usable)==len(pm)) else "")
    return out


def contrast_catalog() -> list[tuple[int,int,str,str]]:
    """Treatment minus control; scope specifies non-identical eligible levels."""
    items = [
        (1,0,"flat_vocabulary","common"), (2,0,"ordered_context_total","common"),
        (2,1,"ordering_independent","common"), (3,0,"joint_flat","common"),
        (4,3,"ordering_joint","common"), (4,2,"joint_vs_independent","common"),
        (4,5,"correct_vs_corrupted_hierarchy","common"),
        (7,6,"parent_definition","common"), (9,8,"child_definition","common"),
        (8,6,"child_vs_parent_name","common"), (9,7,"child_vs_parent_definition","common"),
        (10,6,"subproperty_name","common"), (11,7,"subproperty_definition","common"),
        (12,6,"nonhierarchical_name","common"), (13,7,"nonhierarchical_definition","common"),
        (14,6,"superproperty_name","common"), (15,7,"superproperty_definition","common"),
        (11,10,"definition_subproperty","common"), (13,12,"definition_nonhierarchical","common"),
        (15,14,"definition_superproperty","common"),
        (16,7,"topdown_sequential_vs_fixed","common"), (18,9,"bottomup_sequential_vs_fixed","common"),
        (17,16,"topdown_cumulative_vs_immediate","topdown_deeper"),
        (19,18,"bottomup_cumulative_vs_immediate","bottomup_deeper"),
        (18,16,"bottomup_vs_topdown_immediate","common"),
        (19,17,"bottomup_vs_topdown_cumulative","common"),
        (19,17,"bottomup_vs_topdown_multiple_contexts","both_multiple"),
        (20,7,"oracle_vs_fixed_matched","common"), (20,16,"oracle_vs_autoregressive","common"),
        (21,7,"mismatched_vs_matched_fixed","common"), (21,16,"mismatched_vs_autoregressive","common"),
        (20,21,"oracle_vs_mismatched","common"),
        (22,4,"free_vs_predetermined_joint","common"), (22,2,"free_vs_independent","common"),
    ]
    items += [(n,2,f"C{n}_vs_class_hierarchy_only","common") for n in range(6,22)]
    return items


def scope_ok(scope: str, level: int, depth: int) -> bool:
    return (level >= 3 if scope == "topdown_deeper" else
            level <= depth-2 if scope == "bottomup_deeper" else
            3 <= level <= depth-2 if scope == "both_multiple" else True)


def registry_rows():
    rows = []
    for n in range(23):
        rows.append({"condition_no":f"C{n}", "condition":CONDITION_BY_NUMBER[n],
                     "experiment_group":GROUP_BY_NUMBER[n],
                     "original_condition_no": f"C{OLD_NUMBERS[n]}" if n in OLD_NUMBERS else "NEW",
                     "new_condition":int(n in NEW_NUMBERS),
                     "eligible_levels":"1..n-1" if n in (8,9,18,19) else
                         "2..n" if not eligible_level(n,1,2) else "1..n",
                     "generation_anchor":"C2 deepest" if n in (18,19) else
                         "C2 most general" if n in (16,17,20,21) else "",
                     "reference_property_exposed":int(n==20)})
    return rows


def consolidated_contrasts(rows: list[dict], chains: list[Chain], complete_runs: set) -> list[dict]:
    """Paired same-chain/same-level comparisons; never count a missing API call as zero.

    Compare complete eligible groups within each arm and resample chains. For fixed
    contexts, also report a matched conditional-on-usable-context sensitivity
    analysis. Cosine is conditional on available values in both arms.
    """
    depth = {ch.chain_id: len(ch.levels) for ch in chains}
    lookup = {(r["model"],i(r["repetition"]),r["chain_id"],number(r["condition"]),i(r["level"])):r for r in rows}
    out=[]
    for model in GENERATION_MODELS:
      for rep in range(1, REPETITIONS+1):
        for a,b,name,scope in contrast_catalog():
          expected_units = [(cid,lv) for cid,d in depth.items() for lv in range(1,d+1)
                            if eligible_level(a,lv,d) and eligible_level(b,lv,d) and scope_ok(scope,lv,d)]
          # Complete condition-chain groups (all its eligible levels) required.
          complete = {(cid,n) for cid,d in depth.items() for n in (a,b)
                      if all((model,rep,cid,n,lv) in lookup for lv in range(1,d+1) if eligible_level(n,lv,d))}
          paired = [(cid,lv,lookup[(model,rep,cid,a,lv)],lookup[(model,rep,cid,b,lv)])
                    for cid,lv in expected_units if (cid,a) in complete and (cid,b) in complete]
          pops = [("all_eligible_including_blocked",paired)]
          if CONDITION_BY_NUMBER[a] in FIXED_CONDITIONS or CONDITION_BY_NUMBER[b] in FIXED_CONDITIONS:
            pops.append(("conditional_usable_fixed_context",[x for x in paired if all(
                i(r.get("anchor_usable",0)) for r in x[2:] if r["condition"] in FIXED_CONDITIONS)]))
          for population,units in pops:
            for metric in REPORT_METRICS:
              by_chain=defaultdict(list); by_pair=defaultdict(list); ds=[]
              for cid,lv,x,y in units:
                xv,yv=as_num(x.get(metric)),as_num(y.get(metric))
                if xv is None or yv is None:
                    continue
                delta=xv-yv
                ds.append(delta); by_chain[cid].append(delta)
                by_pair[(x["source_uri"],x["target_uri"])].append(delta)
              chain_means=[float(np.mean(v)) for v in by_chain.values()]
              strict_available = bool(ds) and (metric=="best_gold_cosine" or len(ds)==len(units))
              lo,hi=bootstrap_ci(chain_means,["eligible",model,rep,name,population,metric]) if strict_available else ("", "")
              out.append({"model":model,"repetition":rep,"contrast":name,
                          "treatment":CONDITION_BY_NUMBER[a],"baseline":CONDITION_BY_NUMBER[b],
                          "treatment_no":f"C{a}","baseline_no":f"C{b}","population":population,
                          "level_scope":scope,"metric":metric,"expected_common_levels":len(expected_units),
                          "n_matched_levels":len(units),"n_metric_paired_levels":len(ds),
                          "n_paired_chains":len(chain_means),"n_unique_pairs":len(by_pair),
                          "complete_both_runs":int((model,rep,a) in complete_runs and (model,rep,b) in complete_runs),
                          "mean_difference_chain_macro":float(np.mean(chain_means)) if strict_available else "",
                          "mean_difference_level_micro":float(np.mean(ds)) if strict_available else "",
                          "mean_difference_unique_pair_macro":float(np.mean([np.mean(v) for v in by_pair.values()])) if strict_available else "",
                          "chain_bootstrap_ci95_lower":lo,"chain_bootstrap_ci95_upper":hi,
                          "note":"Cosine conditional on paired available values; chain overlap limits bootstrap independence. C21 vs C7 also differs in prompt and missing-context policy."})
    return out


def aggregate_eligible_reports(rows, key_names, value_name, path):
    """Descriptive run and equal-model averages; only full runs included upstream."""
    by_model=defaultdict(list)
    for r in rows:
        value=as_num(r.get(value_name))
        if value is not None:
            by_model[(r["model"],)+tuple(r[k] for k in key_names)].append(value)
    model_rows=[]; by_condition=defaultdict(list)
    for (model,*keys),values in by_model.items():
        d=dict(zip(key_names,keys)); mean=float(np.mean(values))
        model_rows.append(dict(d,model=model,n_complete_runs=len(values),mean=mean,
                          sd=float(np.std(values,ddof=1)) if len(values)>1 else ""))
        by_condition[tuple(keys)].append((model,mean))
    across=[dict(zip(key_names,keys)) | {"n_models":len(vals),"models":[m for m,_ in vals],
             "equal_model_mean":float(np.mean([v for _,v in vals]))} for keys,vals in by_condition.items()]
    write_csv(path / (value_name+"_across_runs.csv"),model_rows)
    write_csv(path / (value_name+"_across_models.csv"),across)


def write_consolidated_reports(rows: list[dict], chains: list[Chain]) -> None:
    root=OUTPUT_DIR / "experiment_summaries"
    compare_root=OUTPUT_DIR / "comparisons" / "eligible_levels"
    write_csv(root / "condition_registry.csv", registry_rows())
    by_run=defaultdict(list)
    for r in rows:
        by_run[(r["model"],i(r["repetition"]),number(r["condition"]))].append(r)
    summary,depth_summary=[],[]; full_runs=set()
    for model in GENERATION_MODELS:
      for rep in range(1, REPETITIONS+1):
        for n in range(23):
            rs=by_run.get((model,rep,n),[])
            expected=sum(eligible_level(n,lv.level,len(ch.levels)) for ch in chains for lv in ch.levels)
            done=len(rs)==expected
            if done: full_runs.add((model,rep,n))
            meta={"model":model,"repetition":rep,"condition_no":f"C{n}","condition":CONDITION_BY_NUMBER[n],
                  "experiment_group":GROUP_BY_NUMBER[n],"n_expected_eligible_levels":expected,
                  "complete_eligible_run":int(done)}
            summary.append({**meta,**level_summary(rs)})
            by_depth=defaultdict(list)
            for r in rs: by_depth[i(r["level"])].append(r)
            for lv,drows in sorted(by_depth.items()):
                expected_lv=sum(lv<=len(c.levels) and eligible_level(n,lv,len(c.levels)) for c in chains)
                depth_summary.append({**meta,"level":lv,"n_expected_at_level":expected_lv,**level_summary(drows)})
    write_csv(root / "all_conditions" / "eligible_level_summary.csv",summary)
    write_csv(root / "all_conditions" / "eligible_performance_by_depth.csv",depth_summary)
    write_csv(root / "all_conditions" / "eligible_run_completion.csv",[
        {k:r[k] for k in ("model","repetition","condition_no","condition","n_expected_eligible_levels",
                           "n_observed_eligible_levels","complete_eligible_run")} for r in summary])
    for group,ns in CONDITION_GROUPS:
        gs=[r for r in summary if r["experiment_group"]==group]
        gd=[r for r in depth_summary if r["experiment_group"]==group]
        write_csv(root / group / "condition_summary.csv",gs)
        write_csv(root / group / "performance_by_depth.csv",gd)
        for n in ns:
            path=OUTPUT_DIR / "by_condition" / CONDITION_BY_NUMBER[n]
            write_csv(path / "reference_evaluation.csv", [r for r in rows if number(r["condition"])==n])
            write_csv(path / "condition_summary.csv",[r for r in gs if r["condition_no"]==f"C{n}"])
            write_csv(path / "performance_by_depth.csv",[r for r in gd if r["condition_no"]==f"C{n}"])
    long=[{**r,"metric":m,"value":r[m]} for r in summary if r["complete_eligible_run"]
          for m in REPORT_METRICS+tuple("unique_pair_macro_"+m for m in REPORT_METRICS)]
    aggregate_eligible_reports(long,["condition_no","condition","metric"],"value",root / "all_conditions")
    contrasts=consolidated_contrasts(rows,chains,full_runs)
    write_csv(compare_root / "paired_eligible_contrasts.csv",contrasts)
    for group,ns in CONDITION_GROUPS:
        write_csv(OUTPUT_DIR / "comparisons" / group / "paired_eligible_contrasts.csv",
                  [r for r in contrasts if int(r["treatment_no"][1:]) in ns])
    aggregate_eligible_reports([r for r in contrasts if r["complete_both_runs"]],
        ["contrast","treatment","baseline","population","level_scope","metric"],
        "mean_difference_chain_macro",compare_root)


def write_group_hierarchy_reports(summaries: dict, compliance: list[dict]) -> None:
    # These are descriptive full-chain analyses; fixed arms include one C2 endpoint.
    for group,ns in CONDITION_GROUPS:
        for filename,rows in {**summaries,"class_hierarchy_compliance.csv":compliance}.items():
            write_csv(OUTPUT_DIR / "experiment_summaries" / group / ("full_chain_"+filename),
                [dict(r,chain_policy="C2-composite endpoint for fixed arms; C2 initial anchor for sequential arms")
                 for r in rows if number(r["condition"]) in ns])


def compare_full_chain_outcomes(chain_rows: list[dict]) -> None:
    """Secondary, descriptive paired full-chain outcomes, including C2 anchors.

    Use paired_eligible_contrasts.csv for the primary intervention-level effect.
    Here the entire reconstructed chain is the outcome, so different anchor
    positions and shared immediate/cumulative outputs are intentionally included.
    """
    lookup={(r["model"],i(r["repetition"]),r["chain_id"],number(r["condition"])):r for r in chain_rows}
    groups=defaultdict(set)
    for model,rep,cid,n in lookup:
        groups[model,rep].add(cid)
    records=[]
    metrics=("all_levels_exact","all_levels_hit_at_1","known_subproperty_chain_recovered",
             "adjacent_expected_hierarchy_recovery","expected_specialization_reversal")
    for (model,rep),cids in sorted(groups.items()):
        for a,b,name,scope in contrast_catalog():
            if scope == "both_multiple":
                continue  # this is a level-specific contrast, not a separate full-chain estimand
            for metric in metrics:
                ds=[]
                for cid in sorted(cids):
                    x,y=lookup.get((model,rep,cid,a)),lookup.get((model,rep,cid,b))
                    if x is None or y is None:
                        continue
                    xv,yv=as_num(x.get(metric)),as_num(y.get(metric))
                    if xv is not None and yv is not None:
                        ds.append(xv-yv)
                if not ds:
                    continue
                lo,hi=bootstrap_ci(ds,["descriptive_full_chain",model,rep,name,metric])
                records.append({"model":model,"repetition":rep,"contrast":name,
                    "treatment":CONDITION_BY_NUMBER[a],"baseline":CONDITION_BY_NUMBER[b],
                    "treatment_no":f"C{a}","baseline_no":f"C{b}","metric":metric,
                    "n_paired_complete_chains":len(ds),"mean_paired_difference":float(np.mean(ds)),
                    "chain_bootstrap_ci95_lower":lo,"chain_bootstrap_ci95_upper":hi,
                    "scope":"descriptive_full_chain_including_shared_or_composite_C2_anchors",
                    "note":"Fixed-context chains use an added C2 endpoint; sequential arms include their actual reused C2 anchor. Not a pure intervention effect."})
    write_csv(OUTPUT_DIR / "comparisons" / "all_conditions" / "paired_full_chain_contrasts.csv",records)
    for group,ns in CONDITION_GROUPS:
        write_csv(OUTPUT_DIR / "comparisons" / group / "paired_full_chain_contrasts.csv",
                  [r for r in records if int(r["treatment_no"][1:]) in ns])


def write_dataset_plan(chains: list[Chain], schema: dict) -> None:
    """Record expected evaluation units and generation calls before any API use."""
    rows = []
    for n, condition in sorted(CONDITION_BY_NUMBER.items()):
        eligible = sum(eligible_level(n, lv.level, len(ch.levels))
                       for ch in chains for lv in ch.levels)
        # Joint calls produce one output per chain; cumulative sequential arms
        # reuse the first newly generated prediction from the immediate arm.
        calls = (len(chains) if n in (3, 4, 5, 22) else
                 eligible - len(chains) if n in (17, 19) else eligible)
        rows.append({"condition": condition, "eligible_levels_per_model_run": eligible,
                     "planned_new_generation_calls_per_model_run": calls,
                     "eligible_levels_all_runs": eligible * len(GENERATION_MODELS) * REPETITIONS,
                     "planned_new_generation_calls_all_runs": calls * len(GENERATION_MODELS) * REPETITIONS})
    write_csv(OUTPUT_DIR / "audit" / "dataset_plan.csv", rows)
    print("Planned eligible evaluation records:", sum(r["eligible_levels_all_runs"] for r in rows))
    print("Planned new generation calls (all dependencies usable, empty caches):",
          sum(r["planned_new_generation_calls_all_runs"] for r in rows))


def main() -> None:
    """Load and validate the inputs once, then run all three experiment stages."""
    assert len(ALL_CONDITIONS) == 23 and set(CONDITION_BY_NUMBER) == set(range(23))
    schema = load_schema()
    chains = read_chains(schema)
    original_evaluated = run_baseline_and_fixed(chains, schema)
    run_extension(original_evaluated, chains, schema)


def cli() -> None:
    import argparse
    global ONTOLOGY_FILE, CHAINS_FILE, PROPERTY_CHAINS_FILE, OUTPUT_DIR
    global RUN_GENERATION, RUN_EMBEDDINGS, ONLY_MAXIMAL_CHAINS
    global RUN_PROPERTY_CONTEXT_GENERATION, RUN_SEQUENTIAL_GENERATION, RUN_FREE_PAIR_GENERATION
    global GENERATION_MODELS, REPETITIONS, MAX_CHAINS, MAX_API_CALLS_PER_EXECUTION
    global PROPERTY_CONTEXT_MAX_API_CALLS_PER_EXECUTION, MAX_NEW_API_CALLS_PER_EXECUTION
    global MAX_WORKERS
    p=argparse.ArgumentParser(description="NELL C0-C22 (23 conditions). Concurrent execution; use --dry-run for preview without API calls.")
    p.add_argument("--ontology", type=Path, default=ONTOLOGY_FILE, help="Original NELL OWL file.")
    p.add_argument("--chains", type=Path, default=CHAINS_FILE, help="Extracted class-chain CSV.")
    p.add_argument("--property-chains", type=Path, default=PROPERTY_CHAINS_FILE, help="Matching extracted subproperty-chain CSV.")
    p.add_argument("--maximal-only", action="store_true", default=ONLY_MAXIMAL_CHAINS, help="Select only maximal class chains (default: all chains).")
    p.add_argument("--all-chains", action="store_false", dest="maximal_only", help="Retain maximal and non-maximal paths.")
    p.add_argument("--output",type=Path,default=OUTPUT_DIR)
    p.add_argument("--models",nargs="+",help="Override configured model identifiers; verify provider access and settings.")
    p.add_argument("--repetitions",type=int)
    p.add_argument("--max-chains",type=int)
    p.add_argument("--workers", type=int, default=MAX_WORKERS,
                   help="Maximum concurrent API workers (default: 50).")
    p.add_argument("--max-calls-per-stage",type=int,help="Generation cap separately for baseline, fixed and sequential/free stages; not a global budget.")
    p.add_argument("--run-all",action="store_true",help="Enable all 23 generation conditions and embedding evaluation (billable). Optional judge stays separately configured.")
    p.add_argument("--baseline",action="store_true",help="Enable C0-C5 generation.")
    p.add_argument("--fixed",action="store_true",help="Enable C6-C15 generation.")
    p.add_argument("--sequential",action="store_true",help="Enable C16-C21 generation.")
    p.add_argument("--free",action="store_true",help="Enable C22 generation.")
    p.add_argument("--embeddings",action="store_true",help="Enable missing embedding requests.")
    p.add_argument("--dry-run",action="store_true",help="Force all billable calls off (including optional judge).")
    args=p.parse_args()
    if args.workers < 1: p.error("--workers must be positive")
    MAX_WORKERS = args.workers
    ONTOLOGY_FILE, CHAINS_FILE, PROPERTY_CHAINS_FILE, OUTPUT_DIR = (
        args.ontology, args.chains, args.property_chains, args.output)
    ONLY_MAXIMAL_CHAINS = args.maximal_only
    if args.models: GENERATION_MODELS=tuple(args.models)
    if args.repetitions is not None: REPETITIONS=args.repetitions
    if args.max_chains is not None: MAX_CHAINS=args.max_chains
    if args.max_calls_per_stage is not None:
        if args.max_calls_per_stage<0: p.error("--max-calls-per-stage must be nonnegative")
        MAX_API_CALLS_PER_EXECUTION=PROPERTY_CONTEXT_MAX_API_CALLS_PER_EXECUTION=MAX_NEW_API_CALLS_PER_EXECUTION=args.max_calls_per_stage
    RUN_GENERATION=RUN_GENERATION or args.baseline or args.run_all
    RUN_PROPERTY_CONTEXT_GENERATION=RUN_PROPERTY_CONTEXT_GENERATION or args.fixed or args.run_all
    RUN_SEQUENTIAL_GENERATION=RUN_SEQUENTIAL_GENERATION or args.sequential or args.run_all
    RUN_FREE_PAIR_GENERATION=RUN_FREE_PAIR_GENERATION or args.free or args.run_all
    RUN_EMBEDDINGS=RUN_EMBEDDINGS or args.embeddings or args.run_all
    if args.dry_run:
        global RUN_SEMANTIC_JUDGE
        RUN_GENERATION=RUN_PROPERTY_CONTEXT_GENERATION=RUN_SEQUENTIAL_GENERATION=RUN_FREE_PAIR_GENERATION=RUN_EMBEDDINGS=RUN_SEMANTIC_JUDGE=False
    main()


if __name__ == "__main__":
    cli()
