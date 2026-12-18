#!/usr/bin/env python3
"""Extract synchronized, equal-depth class paths from an ontology.

The input is an RDF/OWL schema (or a delimited file of RDF schema triples).
For each selected path of k >= 2 levels, the algorithm finds pairs
(A_i, B_i), i = 0, ..., k-1, such that:

    - A_i and B_i are distinct named classes at each level;
    - A_(i+1) and B_(i+1) are explicitly declared direct subclasses of
      A_i and B_i, respectively;
    - at every level, at least one eligible object-like property has the
      exact declared domain A_i and range B_i.

The class paths are ordered from general to specific. The algorithm also
identifies property sequences in which every successive property is a
strict, direct or transitive subproperty of the preceding property.

These are schema-level subpaths, not necessarily root-to-leaf paths. Equal
selected path lengths do not imply equal absolute depth in the ontology.
No OWL/RDFS reasoning or instance-level fact extraction is performed.
A missing subproperty path means only that the required explicit path
was not found; it is not evidence of semantic incompatibility.

Class paths are traversed directly by following subclasses on both sides
at the same time. No separate class-pair graph is stored. The six CSV
exports preserve the extraction criteria and ordering of the previous
ontology-only implementation.

Usage: put Onto-NELL.owl beside this script, install rdflib, and run it.
Python >= 3.9. See the settings below to change paths or extraction options.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict, deque
from functools import lru_cache
from pathlib import Path
from typing import Any

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

# Paths are relative to the script by default, rather than a local machine.
BASE_DIR = Path(__file__).resolve().parent
ONTOLOGY_FILE = BASE_DIR / "Onto-NELL.owl"
OUTPUT_DIR = BASE_DIR / "nell_hierarchy_results"

# Keep all qualifying subpaths, including those contained in longer paths.
ONLY_MAXIMAL_CLASS_CHAINS = False
MIN_LEVELS = 2
MAX_LEVELS = None  # No upper bound on the number of selected levels.

# Equal classes at the same aligned level are always excluded.
# True also prohibits sharing a class at any position across paths.
REQUIRE_NO_CROSS_SIDE_CLASS_REUSE = True

# Retain properties with explicit domain and range even without an
# owl:ObjectProperty declaration, unless typed as owl:DatatypeProperty.
INCLUDE_UNTYPED_OBJECT_LIKE_PROPERTIES = True

# Optional safety limit on concrete property chains. Exceeding it raises
# an error rather than silently truncating the dataset.
MAX_EXPORTED_PROPERTY_CHAINS = None


# RDF input and schema indexing
PREFIXES = {
    "rdf": str(RDF), "rdfs": str(RDFS), "owl": str(OWL),
    "xsd": str(XSD), "nell": "urn:nell:", "kgc": "urn:kgc:",
}


def label(node: Any) -> str:
    """Return the local name used in the human-readable CSV fields."""
    val = str(node)
    for sep in ("#", "/", ":"):
        if sep in val:
            val = val.rsplit(sep, 1)[-1]
    return val or str(node)


def term_from_csv(value: str):
    """Convert a term from the optional schema-triple CSV format to RDF."""
    s = value.strip()
    if not s:
        return None
    if s.startswith("<") and s.endswith(">"):
        return URIRef(s[1:-1])
    if s.startswith("_:"):
        return BNode(s[2:])
    if s.startswith('"'):
        return Literal(s.strip('"'))
    if s.startswith(("http://", "https://", "urn:")):
        return URIRef(s)
    if ":" in s:
        prefix, local = s.split(":", 1)
        if prefix.lower() in PREFIXES:
            return URIRef(PREFIXES[prefix.lower()] + local)
    if s in {"subClassOf", "subPropertyOf", "domain", "range", "comment", "label"}:
        return URIRef(str(RDFS) + s)
    if s in {"type", "first", "rest"}:
        return URIRef(str(RDF) + s)
    return URIRef("urn:nell:" + s)


def load_ontology(path: Path) -> Graph:
    """Read an RDF ontology or a delimited schema-triple file."""
    if not path.is_file():
        raise FileNotFoundError(f"Ontology not found: {path}\nEdit ONTOLOGY_FILE at top of script.")
    if path.suffix.lower() in {".csv", ".tsv", ".txt"}:
        graph = Graph()
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            sample = f.read(4096)
            f.seek(0)
            delim = "\t" if sample.count("\t") >= sample.count(",") else ","
            for line_no, row in enumerate(csv.reader(f, delimiter=delim), start=1):
                if len(row) < 3:
                    continue
                if line_no == 1 and row[0].strip().lower() in {"subject", "head", "source", "s"}:
                    continue
                s, p = term_from_csv(row[0]), term_from_csv(row[1])
                obj = Literal(row[2].strip()) if p in {RDFS.comment, RDFS.label} else term_from_csv(row[2])
                if isinstance(s, (URIRef, BNode)) and isinstance(p, URIRef) and obj is not None:
                    graph.add((s, p, obj))
        return graph
    trials = (["xml", "turtle", "n3", "nt"]
              if path.suffix.lower() in {".owl", ".rdf", ".xml"}
              else [None, "turtle", "xml", "nt"])
    errors = []
    for fmt in trials:
        try:
            graph = Graph()
            graph.parse(str(path), format=fmt)
            return graph
        except Exception as exc:
            errors.append(f"{fmt}: {exc}")
    raise ValueError("Failed to parse RDF file: " + " | ".join(errors))


def named_links(graph, predicate, exclude_self=False):
    """Index explicitly declared links between named RDF nodes."""
    links = defaultdict(set)
    for subject, obj in graph.subject_objects(predicate):
        if isinstance(subject, URIRef) and isinstance(obj, URIRef):
            if not exclude_self or subject != obj:
                links[subject].add(obj)
    return links


def read_schema(g: Graph):
    """Index class/property parents and explicit domain/range pairs."""
    class_parents = named_links(g, RDFS.subClassOf, exclude_self=True)
    property_parents = named_links(g, RDFS.subPropertyOf, exclude_self=True)
    domains = named_links(g, RDFS.domain)
    ranges = named_links(g, RDFS.range)
    object_typed = set(g.subjects(RDF.type, OWL.ObjectProperty))
    datatype_typed = set(g.subjects(RDF.type, OWL.DatatypeProperty))

    # Index EXACT declared object-property domain/range combinations.
    pair_to_props = defaultdict(set)
    property_uris = set()
    for prop in sorted(domains.keys() & ranges.keys(), key=str):
        if prop in datatype_typed:
            continue
        if prop not in object_typed and not INCLUDE_UNTYPED_OBJECT_LIKE_PROPERTIES:
            continue
        for domain in domains[prop]:
            for range_ in ranges[prop]:
                if range_ == RDFS.Literal or str(range_).startswith(str(XSD)):
                    continue
                pair_to_props[(domain, range_)].add(prop)
                property_uris.add(prop)

    return class_parents, property_parents, pair_to_props, property_uris


def check_dag(parents: dict, description: str):
    """Reject cycles before traversing a declared hierarchy."""
    status = {}  # 0 unseen, 1 active, 2 done
    def visit(node):
        if status.get(node) == 1:
            raise ValueError(f"Cycle in {description} through {label(node)}")
        if status.get(node) == 2:
            return
        status[node] = 1
        for p in parents.get(node, ()):
            visit(p)
        status[node] = 2
    for node in parents:
        visit(node)


def ancestors_shortest_paths(node, parents):
    """Find one shortest upward path to every reachable ancestor using BFS."""
    # Sorting parents makes the choice between equally short paths reproducible.
    seen = {node: (0, (node,))}
    q = deque([node])
    while q:
        curr = q.popleft()
        dist, path = seen[curr]
        for p in sorted(parents.get(curr, ()), key=str):
            if p not in seen:
                seen[p] = (dist + 1, path + (p,))
                q.append(p)
    return seen


# Direct traversal of synchronized class paths

def invert_links(parents):
    """Map each parent to its explicitly declared direct children."""
    children = defaultdict(set)
    for child, direct_parents in parents.items():
        for parent in direct_parents:
            children[parent].add(child)
    return children


def connected_pairs(pair, neighbours, pair_to_props):
    """Find connected pairs one hierarchy step away on both sides."""
    source, target = pair
    # URI order preserves the original depth-first traversal and chain IDs.
    for a in sorted(neighbours.get(source, ()), key=str):
        for b in sorted(neighbours.get(target, ()), key=str):
            if a != b and (a, b) in pair_to_props:
                yield a, b


def valid_path(path):
    """Check the optional restriction on class reuse across the two paths."""
    if not REQUIRE_NO_CROSS_SIDE_CLASS_REUSE:
        return True
    return not ({a for a, _ in path} & {b for _, b in path})


def is_maximal_path(path, parents, children, pair_to_props):
    """Check whether either end can be extended by one valid class pair."""
    # Maximality is independent of MIN_LEVELS and MAX_LEVELS, as before.
    for head in connected_pairs(path[0], parents, pair_to_props):
        if valid_path([head] + path):
            return False
    for tail in connected_pairs(path[-1], children, pair_to_props):
        if valid_path(path + [tail]):
            return False
    return True


def iter_class_paths(start_pairs, children, pair_to_props):
    """Traverse both class hierarchies simultaneously using DFS."""
    def visit(path):
        if not valid_path(path):
            # Extending a path cannot remove an existing shared class.
            return
        if len(path) >= MIN_LEVELS:
            yield path
        if MAX_LEVELS is None or len(path) < MAX_LEVELS:
            for pair in connected_pairs(path[-1], children, pair_to_props):
                yield from visit(path + [pair])

    # Start at every connected pair, not just roots, to retain nested subpaths.
    for pair in start_pairs:
        yield from visit([pair])


def iter_property_chains(property_options, ancestors):
    """Yield valid property selections, hop counts and shortest paths.

    Each step must have a positive-length subPropertyOf path. Intermediate
    properties may be skipped in the selection, but their hops are counted.
    Only one shortest path per adjacent property pair is recorded; alternate
    shortest routes are not counted as separate property selections.
    """
    def visit(selected, hops, paths):
        if len(selected) == len(property_options):
            yield selected, hops, paths
            return
        for prop in property_options[len(selected)]:
            # Follow subPropertyOf from the more specific property upward.
            link = ancestors(prop).get(selected[-1])
            if link is None or link[0] == 0:
                continue
            distance, upward_path = link
            yield from visit(
                selected + (prop,), hops + (distance,),
                paths + (tuple(reversed(upward_path)),),
            )

    for prop in property_options[0]:
        yield from visit((prop,), (), ())


# CSV serialization. Keep the original field names and order for all
# ontology-derived values, including the JSON serialization of URI lists.
def csv_out(path, rows, headers):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def json_list(values):
    return json.dumps([x if isinstance(x, (int, float, bool)) else str(x) for x in values], ensure_ascii=False)


CLASS_FIELDS = [
    "chain_id", "levels", "subclass_hops_each_side", "maximal_class_chain",
    "source_classes", "target_classes", "source_class_uris", "target_class_uris",
    "all_level_pairs_and_properties_json", "number_of_property_options_by_level",
    "has_full_subproperty_chain", "number_of_full_subproperty_chains",
    "shared_class_across_paths",
]
LEVEL_FIELDS = [
    "chain_id", "levels", "level", "source_class", "target_class",
    "source_uri", "target_uri", "properties", "property_uris",
    "property_count", "is_first_level", "is_last_level",
]
PROP_FIELDS = [
    "chain_id", "property_chain_id", "levels", "source_classes", "target_classes",
    "properties", "property_uris", "subproperty_hops_by_step",
    "total_subproperty_hops", "maximum_subproperty_hops_in_one_step",
    "all_adjacent_property_links_direct", "property_paths_general_to_specific",
]
DEPTH_FIELDS = [
    "levels", "subclass_hops_each_side", "class_chains",
    "maximal_class_chains", "class_chains_with_full_subproperty_chain",
    "class_chains_without_full_subproperty_chain", "concrete_full_subproperty_chains",
]


def main():
    """Extract the hierarchy patterns and write the six ontology-only CSVs."""
    if MIN_LEVELS < 2:
        raise ValueError("MIN_LEVELS must be >= 2")
    if MAX_LEVELS is not None and MAX_LEVELS < MIN_LEVELS:
        raise ValueError("MAX_LEVELS must be >= MIN_LEVELS")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Reading ontology:", ONTOLOGY_FILE)
    g = load_ontology(ONTOLOGY_FILE)
    class_parents, prop_parents, pair_to_props, object_props = read_schema(g)
    check_dag(class_parents, "rdfs:subClassOf")
    check_dag(prop_parents, "rdfs:subPropertyOf")
    if not class_parents or not pair_to_props:
        raise ValueError("No class hierarchy or no object properties with domain/range")

    children = invert_links(class_parents)
    start_pairs = sorted(
        (pair for pair in pair_to_props if pair[0] != pair[1]),
        key=lambda pair: (str(pair[0]), str(pair[1])),
    )

    # Cache upward searches: the same properties occur in multiple paths.
    @lru_cache(maxsize=None)
    def prop_ancestors(prop):
        return ancestors_shortest_paths(prop, prop_parents)

    class_rows, level_rows, property_rows = [], [], []
    class_counts, maximal_counts = Counter(), Counter()
    aligned_class_counts, aligned_property_counts = Counter(), Counter()
    hop_profiles = Counter()

    for path in iter_class_paths(start_pairs, children, pair_to_props):
        n = len(path)
        is_maximal = is_maximal_path(path, class_parents, children, pair_to_props)
        if ONLY_MAXIMAL_CLASS_CHAINS and not is_maximal:
            continue

        chain_id = f"CHAIN_{len(class_rows) + 1:05d}"
        source = [a for a, _ in path]
        target = [b for _, b in path]
        property_options = [sorted(pair_to_props[pair], key=str) for pair in path]

        # Keep each class path once, irrespective of how many property
        # alternatives exist. Enumerate compatible property sequences separately.
        complete_options = []
        for option in iter_property_chains(property_options, prop_ancestors):
            complete_options.append(option)
            if (MAX_EXPORTED_PROPERTY_CHAINS is not None
                    and len(property_rows) + len(complete_options) > MAX_EXPORTED_PROPERTY_CHAINS):
                raise RuntimeError("MAX_EXPORTED_PROPERTY_CHAINS exceeded. Increase setting.")

        # Count every retained class path, including those for which no
        # complete property specialization sequence exists.
        class_counts[n] += 1
        maximal_counts[n] += int(is_maximal)
        aligned_class_counts[n] += int(bool(complete_options))
        aligned_property_counts[n] += len(complete_options)
        # One class-chain record contains every available property at each level.
        pairs_json = [{"level": i+1, "source": label(a), "target": label(b),
                       "source_uri": str(a), "target_uri": str(b),
                       "properties": [label(p) for p in options],
                       "property_uris": [str(p) for p in options]}
                      for i, ((a, b), options) in enumerate(zip(path, property_options))]
        class_rows.append({
            "chain_id": chain_id,
            "levels": n,
            "subclass_hops_each_side": n-1,
            "maximal_class_chain": int(is_maximal),
            "source_classes": " > ".join(map(label, source)),
            "target_classes": " > ".join(map(label, target)),
            "source_class_uris": json_list(source),
            "target_class_uris": json_list(target),
            "all_level_pairs_and_properties_json": json.dumps(pairs_json, ensure_ascii=False),
            "number_of_property_options_by_level": json_list([len(v) for v in property_options]),
            "has_full_subproperty_chain": int(bool(complete_options)),
            "number_of_full_subproperty_chains": len(complete_options),
            "shared_class_across_paths": int(bool(set(source) & set(target))),
        })

        # A normalized level table makes individual aligned levels easy to query.
        for i, ((a, b), options) in enumerate(zip(path, property_options), 1):
            level_rows.append({
                "chain_id": chain_id, "levels": n, "level": i,
                "source_class": label(a), "target_class": label(b),
                "source_uri": str(a), "target_uri": str(b),
                "properties": " | ".join(map(label, options)),
                "property_uris": json_list(options),
                "property_count": len(options),
                "is_first_level": int(i == 1), "is_last_level": int(i == n),
            })

        # One row per compatible concrete property sequence.
        for props, hops, paths in complete_options:
            p_chain_id = f"PROPERTY_CHAIN_{len(property_rows)+1:05d}"
            hop_profiles[(n, tuple(hops))] += 1
            property_rows.append({
                "chain_id": chain_id, "property_chain_id": p_chain_id,
                "levels": n,
                "source_classes": " > ".join(map(label, source)),
                "target_classes": " > ".join(map(label, target)),
                "properties": " > ".join(map(label, props)),
                "property_uris": json_list(props),
                "subproperty_hops_by_step": json_list(hops),
                "total_subproperty_hops": sum(hops),
                "maximum_subproperty_hops_in_one_step": max(hops),
                "all_adjacent_property_links_direct": int(all(h == 1 for h in hops)),
                "property_paths_general_to_specific": json.dumps(
                    [[label(x) for x in seq] for seq in paths], ensure_ascii=False),
            })

    # Export records and aggregate statistics in stable order.
    csv_out(OUTPUT_DIR / "fully_aligned_class_chains.csv", class_rows, CLASS_FIELDS)
    csv_out(OUTPUT_DIR / "fully_aligned_level_details.csv", level_rows, LEVEL_FIELDS)
    csv_out(OUTPUT_DIR / "fully_aligned_subproperty_chains.csv", property_rows, PROP_FIELDS)
    csv_out(OUTPUT_DIR / "class_chain_depth_counts.csv", [
        {"levels": n, "subclass_hops_each_side": n-1,
         "class_chains": class_counts[n],
         "maximal_class_chains": maximal_counts[n],
         "class_chains_with_full_subproperty_chain": aligned_class_counts[n],
         "class_chains_without_full_subproperty_chain": class_counts[n]-aligned_class_counts[n],
         "concrete_full_subproperty_chains": aligned_property_counts[n]}
        for n in sorted(class_counts)], DEPTH_FIELDS)
    csv_out(OUTPUT_DIR / "subproperty_chain_hop_counts.csv", [
        {"class_levels": n, "subproperty_hops_by_step": json_list(hops),
         "number_of_concrete_property_chains": cnt}
        for (n, hops), cnt in sorted(hop_profiles.items())],
        ["class_levels", "subproperty_hops_by_step", "number_of_concrete_property_chains"])

    summary = {
        "ontology_file": str(ONTOLOGY_FILE),
        "ontology_triples": len(g),
        "explicit_subclass_axioms": sum(map(len, class_parents.values())),
        "explicit_subproperty_axioms": sum(map(len, prop_parents.values())),
        "object_like_properties_with_domain_range": len(object_props),
        "distinct_declared_domain_range_class_pairs": len(pair_to_props),
        "distinct_source_target_class_pairs": len(start_pairs),
        # Count all possible paired steps, before the path-level reuse filter.
        "connected_adjacent_level_pairs": sum(
            1 for pair in start_pairs
            for _ in connected_pairs(pair, children, pair_to_props)
        ),
        "min_levels": MIN_LEVELS,
        "max_levels_setting": MAX_LEVELS if MAX_LEVELS is not None else "unlimited",
        "only_maximal_class_chains": ONLY_MAXIMAL_CLASS_CHAINS,
        "require_no_cross_side_class_reuse": REQUIRE_NO_CROSS_SIDE_CLASS_REUSE,
        "class_chains": len(class_rows),
        "maximal_class_chains": sum(int(r["maximal_class_chain"]) for r in class_rows),
        "class_chains_with_complete_property_hierarchy": sum(
            int(r["has_full_subproperty_chain"]) for r in class_rows),
        "class_chains_without_complete_property_hierarchy": sum(
            not int(r["has_full_subproperty_chain"]) for r in class_rows),
        "concrete_complete_subproperty_chains": len(property_rows),
        "longest_equal_depth_class_chain_levels": max(class_counts, default=0),
    }
    csv_out(OUTPUT_DIR / "summary.csv", [{"metric": k, "value": v}
                                          for k, v in summary.items()],
            ["metric", "value"])

    print("\nRESULTS — equal-depth fully connected class hierarchies")
    print(f"  Class chains: {len(class_rows):,} (maximal: {summary['maximal_class_chains']:,})")
    print(f"  Chains with complete subPropertyOf specialization: "
          f"{summary['class_chains_with_complete_property_hierarchy']:,}")
    print(f"  Concrete subproperty-consistent property chains: {len(property_rows):,}")
    for n in sorted(class_counts):
        print(f"  {n} levels / {n-1} subclass hops each side: "
              f"{class_counts[n]} class chains; "
              f"{aligned_class_counts[n]} admit a full subproperty chain; "
              f"{aligned_property_counts[n]} concrete property chains")
    print("  Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
