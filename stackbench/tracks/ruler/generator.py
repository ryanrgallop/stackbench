from __future__ import annotations

import bisect
import random
import string
import uuid
from dataclasses import dataclass
from typing import Any

from stackbench.tracks.longctx.generator import estimate_bpe_tokens

# Procedural long-context generators adapted from NVIDIA RULER (Apache-2.0):
# Hsieh et al., "RULER: What's the Real Context Size of Your Long-Context Language Models?" (COLM 2024)
# https://github.com/NVIDIA/RULER

_ADJECTIVES: tuple[str, ...] = (
    "amber", "ancient", "arctic", "arid", "ashen", "astral", "autumn", "azure",
    "brisk", "bronze", "calm", "candid", "cedar", "ceramic", "cinder", "citrus",
    "clean", "clear", "coastal", "cobalt", "copper", "coral", "crisp", "crimson",
    "crystal", "dense", "distant", "drift", "dry", "dusk", "eager", "early",
    "eastern", "elder", "emerald", "even", "faint", "fern", "firm", "flint",
    "floral", "foggy", "forest", "fresh", "frost", "gentle", "gilded", "glacial",
    "glass", "golden", "granite", "gravel", "green", "harbor", "hazel", "hollow",
    "humble", "icy", "indigo", "iron", "ivory", "jade", "keen", "kind",
    "laurel", "lemon", "light", "linen", "lively", "local", "lofty", "lunar",
    "maple", "marble", "marine", "meadow", "mellow", "mild", "mineral", "mint",
    "misty", "modern", "mossy", "muted", "narrow", "native", "neat", "nickel",
    "nimble", "noble", "northern", "oaken", "ochre", "olive", "onyx", "open",
    "opal", "orange", "outer", "pale", "pastel", "pebble", "pepper", "pine",
    "plain", "placid", "polar", "polished", "prairie", "quartz", "quiet", "rapid",
    "redwood", "remote", "river", "rocky", "rose", "round", "russet", "rustic",
    "saffron", "sage", "sandy", "satin", "scarlet", "scenic", "season", "serene",
    "shaded", "sharp", "sheer", "sienna", "silent", "silver", "simple", "slate",
    "sleek", "smooth", "snowy", "soft", "solar", "solid", "sonic", "southern",
    "sparse", "spruce", "stable", "steady", "steel", "still", "stone", "stony",
    "stormy", "stout", "subtle", "summer", "sunny", "swift", "tame", "tawny",
    "teal", "tender", "terra", "thermal", "tidal", "timber", "topaz", "tranquil",
    "umber", "upland", "urban", "valley", "velvet", "verdant", "vivid", "warm",
    "western", "whisper", "wild", "willow", "windy", "winter", "wooden", "woven",
)

_NOUNS: tuple[str, ...] = (
    "acorn", "alder", "anchor", "anvil", "arch", "arrow", "aspen", "atlas",
    "badge", "badger", "basin", "beacon", "beaver", "belfry", "birch", "bison",
    "blade", "bluff", "boulder", "branch", "bridge", "brook", "bucket", "cabin",
    "cairn", "canal", "canopy", "canyon", "cape", "caravan", "castle", "cavern",
    "cedar", "chalet", "channel", "chisel", "citadel", "cliff", "clover", "cobalt",
    "comet", "compass", "condor", "copper", "cottage", "cougar", "cove", "crane",
    "crater", "creek", "crest", "crown", "current", "cypress", "dagger", "delta",
    "depot", "desert", "dolphin", "dome", "dragon", "dune", "eagle", "ember",
    "engine", "estuary", "falcon", "ferry", "field", "finch", "fjord", "flame",
    "flint", "flute", "forest", "forge", "fountain", "fox", "gale", "garden",
    "garnet", "gate", "gazelle", "geyser", "glacier", "glade", "glider", "gorge",
    "granary", "gravel", "griffin", "grove", "harbor", "hawk", "hearth", "heather",
    "helmet", "heron", "highland", "hill", "hollow", "horizon", "hound", "inlet",
    "island", "jasper", "journal", "juniper", "kestrel", "kettle", "key", "kiln",
    "knoll", "lagoon", "lancer", "lantern", "larch", "lark", "latch", "laurel",
    "ledge", "leopard", "lichen", "lighthouse", "linden", "linen", "lizard", "locket",
    "lodge", "loom", "lotus", "lynx", "magnet", "mallard", "manor", "mantle",
    "maple", "marina", "market", "marsh", "marten", "meadow", "mesa", "meteor",
    "mill", "mirror", "monarch", "moor", "mortar", "mosaic", "mound", "mountain",
    "narwhal", "needle", "nest", "nexus", "oasis", "obelisk", "ocean", "orchard",
    "oriole", "osprey", "otter", "outpost", "owl", "paddle", "palace", "panther",
    "parchment", "pass", "pasture", "pavilion", "peak", "pebble", "pelican", "pendant",
    "penguin", "perch", "petal", "phoenix", "pillar", "pine", "pinnacle", "pioneer",
    "piston", "plain", "planet", "plaza", "plover", "plum", "pocket", "pond",
    "poplar", "portal", "prairie", "prism", "prow", "puffin", "pulley", "puma",
    "quarry", "quartz", "quiver", "rabbit", "raft", "rail", "ram", "ranch",
    "rapids", "raven", "ravine", "reef", "relay", "ridge", "river", "robin",
    "rocket", "roost", "rose", "rudder", "ruin", "saddle", "sail", "salmon",
    "sandal", "sapphire", "satchel", "savanna", "scepter", "schooner", "scroll", "seal",
    "sequoia", "shadow", "shell", "shelter", "shield", "shoal", "shore", "shrine",
    "shuttle", "sierra", "signal", "silo", "skiff", "skyline", "sled", "slope",
    "smithy", "snare", "socket", "sparrow", "spire", "spring", "spruce", "spur",
    "squall", "stable", "stag", "starling", "station", "steeple", "steppe", "stirrup",
    "stone", "stork", "strait", "strand", "stream", "summit", "sundial", "swallow",
    "swan", "sycamore", "tablet", "talon", "tarn", "tavern", "temple", "terrace",
    "thicket", "thistle", "thrush", "thunder", "tide", "timber", "tinder", "token",
    "torch", "torrent", "tower", "trail", "trestle", "tributary", "trident", "trolley",
    "trout", "trowel", "tundra", "tunnel", "turret", "turtle", "tusk", "valley",
    "vault", "vessel", "viaduct", "villa", "vine", "viper", "visor", "volcano",
    "vortex", "wagon", "walnut", "warden", "watch", "water", "weaver", "weir",
    "well", "whale", "wharf", "wheel", "willow", "windmill", "wing", "wolf",
    "wren", "yarrow", "yew", "zephyr",
)

_UPPER_LETTERS = string.ascii_uppercase
_LOWER_LETTERS = string.ascii_lowercase


@dataclass(frozen=True)
class RulerSample:
    task: str
    target_tokens: int
    estimated_tokens: int
    seed: int
    context: str
    question: str
    expected: Any
    metadata: dict[str, Any]


def _rand_uuid(rng: random.Random) -> str:
    return str(uuid.UUID(int=rng.getrandbits(128), version=4))


def _rand_7digit(rng: random.Random) -> str:
    return str(rng.randint(1_000_000, 9_999_999))


def _rand_var(rng: random.Random, used: set[str], length: int = 5) -> str:
    while True:
        cand = "".join(_UPPER_LETTERS[rng.randrange(26)] for _ in range(length))
        if cand not in used:
            used.add(cand)
            return cand


def _rand_key(rng: random.Random, used: set[str], idx: int) -> str:
    n_adj = len(_ADJECTIVES)
    n_noun = len(_NOUNS)
    for _ in range(8):
        cand = f"{_ADJECTIVES[rng.randrange(n_adj)]}-{_NOUNS[rng.randrange(n_noun)]}"
        if cand not in used:
            used.add(cand)
            return cand
    while True:
        cand = f"{_ADJECTIVES[rng.randrange(n_adj)]}-{_NOUNS[rng.randrange(n_noun)]}-{idx:x}"
        idx += 1
        if cand not in used:
            used.add(cand)
            return cand


def _measure_avg_line_tokens(sample_lines: list[str]) -> float:
    if not sample_lines:
        return 20.0
    total = sum(estimate_bpe_tokens(line) + 1 for line in sample_lines)
    return max(1.0, total / float(len(sample_lines)))


def generate_niah_multikey_3(*, target_tokens: int, seed: int) -> RulerSample:
    """RULER niah_multikey_3: UUID-to-UUID retrieval buried in an all-UUID distractor haystack."""
    rng = random.Random(seed)
    target_k = _rand_uuid(rng)
    target_v = _rand_uuid(rng)
    target_line = f"One of the special magic uuids for {target_k} is: {target_v}."

    probe_lines = [
        f"One of the special magic uuids for {_rand_uuid(rng)} is: {_rand_uuid(rng)}."
        for _ in range(16)
    ]
    avg_toks = _measure_avg_line_tokens(probe_lines)
    overhead_tokens = 120
    usable = max(200, int(target_tokens) - overhead_tokens)
    total_lines = max(8, int(round(usable / avg_toks)))

    # Place needle at a seeded depth in [0.12, 0.88] to avoid trivial boundary positions.
    depth_frac = rng.uniform(0.12, 0.88)
    insert_idx = max(1, min(total_lines - 2, int(round(total_lines * depth_frac))))

    lines: list[str] = []
    for i in range(total_lines):
        if i == insert_idx:
            lines.append(target_line)
        else:
            dk = _rand_uuid(rng)
            dv = _rand_uuid(rng)
            while dk == target_k:
                dk = _rand_uuid(rng)
            lines.append(f"One of the special magic uuids for {dk} is: {dv}.")

    context = "\n".join(lines)
    est = int(round(total_lines * avg_toks)) + overhead_tokens
    question = (
        f"What is the special magic uuid for {target_k} mentioned in the provided text?\n"
        'Return strict JSON only: {"value": "<exact-uuid>"}.'
    )
    return RulerSample(
        task="niah_multikey_3",
        target_tokens=target_tokens,
        estimated_tokens=est,
        seed=seed,
        context=context,
        question=question,
        expected={"key": target_k, "value": target_v},
        metadata={
            "total_lines": total_lines,
            "needle_index": insert_idx,
            "needle_depth_frac": round(insert_idx / float(max(1, total_lines - 1)), 4),
        },
    )


def generate_niah_multivalue(*, target_tokens: int, seed: int, num_values: int = 4) -> RulerSample:
    """RULER niah_multivalue: 1 target key assigned 4 distinct 7-digit values across full depth."""
    rng = random.Random(seed)
    used_keys: set[str] = set()
    target_k = _rand_key(rng, used_keys, 0)
    target_vals: list[str] = []
    seen_vals: set[str] = set()
    while len(target_vals) < num_values:
        v = _rand_7digit(rng)
        if v not in seen_vals:
            seen_vals.add(v)
            target_vals.append(v)

    probe_lines = [
        f"One of the special magic numbers for {_ADJECTIVES[i % len(_ADJECTIVES)]}-{_NOUNS[i % len(_NOUNS)]} is: {1000000 + i}."
        for i in range(24)
    ]
    avg_toks = _measure_avg_line_tokens(probe_lines)
    overhead_tokens = 130
    usable = max(200, int(target_tokens) - overhead_tokens)
    total_lines = max(num_values * 4, int(round(usable / avg_toks)))

    # Spread the 4 values across 4 distinct quartiles with seeded jitter.
    positions: dict[int, str] = {}
    used_pos: set[int] = set()
    for q in range(num_values):
        lo = (q + 0.12) / float(num_values)
        hi = (q + 0.88) / float(num_values)
        pos = max(0, min(total_lines - 1, int(round(total_lines * rng.uniform(lo, hi)))))
        while pos in used_pos:
            pos = (pos + 1) % total_lines
        used_pos.add(pos)
        positions[pos] = target_vals[q]

    lines: list[str] = []
    n_adj = len(_ADJECTIVES)
    n_noun = len(_NOUNS)
    for i in range(total_lines):
        if i in positions:
            lines.append(f"One of the special magic numbers for {target_k} is: {positions[i]}.")
        else:
            dk = f"{_ADJECTIVES[rng.randrange(n_adj)]}-{_NOUNS[rng.randrange(n_noun)]}"
            if dk == target_k:
                dk = f"{dk}-{i:x}"
            dv = _rand_7digit(rng)
            lines.append(f"One of the special magic numbers for {dk} is: {dv}.")

    context = "\n".join(lines)
    est = int(round(total_lines * avg_toks)) + overhead_tokens
    question = (
        f"What are all {num_values} special magic numbers for {target_k} mentioned in the provided text?\n"
        'Return strict JSON only: {"values": ["<num1>", "<num2>", "<num3>", "<num4>"]}.'
    )
    return RulerSample(
        task="niah_multivalue",
        target_tokens=target_tokens,
        estimated_tokens=est,
        seed=seed,
        context=context,
        question=question,
        expected={"key": target_k, "values": target_vals},
        metadata={
            "total_lines": total_lines,
            "needle_depths": sorted(round(p / float(max(1, total_lines - 1)), 4) for p in positions),
        },
    )


def generate_niah_multiquery(*, target_tokens: int, seed: int, num_queries: int = 4) -> RulerSample:
    """RULER niah_multiquery: 4 distinct queried keys buried across full context depth."""
    rng = random.Random(seed)
    used_keys: set[str] = set()
    target_pairs: list[tuple[str, str]] = []
    seen_vals: set[str] = set()
    for q in range(num_queries):
        k = _rand_key(rng, used_keys, q)
        v = _rand_7digit(rng)
        while v in seen_vals:
            v = _rand_7digit(rng)
        seen_vals.add(v)
        target_pairs.append((k, v))
    target_key_set = {k for k, _ in target_pairs}

    probe_lines = [
        f"One of the special magic numbers for {_ADJECTIVES[i % len(_ADJECTIVES)]}-{_NOUNS[i % len(_NOUNS)]} is: {2000000 + i}."
        for i in range(24)
    ]
    avg_toks = _measure_avg_line_tokens(probe_lines)
    overhead_tokens = 150
    usable = max(200, int(target_tokens) - overhead_tokens)
    total_lines = max(num_queries * 4, int(round(usable / avg_toks)))

    positions: dict[int, tuple[str, str]] = {}
    used_pos: set[int] = set()
    for q, pair in enumerate(target_pairs):
        lo = (q + 0.12) / float(num_queries)
        hi = (q + 0.88) / float(num_queries)
        pos = max(0, min(total_lines - 1, int(round(total_lines * rng.uniform(lo, hi)))))
        while pos in used_pos:
            pos = (pos + 1) % total_lines
        used_pos.add(pos)
        positions[pos] = pair

    lines: list[str] = []
    n_adj = len(_ADJECTIVES)
    n_noun = len(_NOUNS)
    for i in range(total_lines):
        if i in positions:
            tk, tv = positions[i]
            lines.append(f"One of the special magic numbers for {tk} is: {tv}.")
        else:
            dk = f"{_ADJECTIVES[rng.randrange(n_adj)]}-{_NOUNS[rng.randrange(n_noun)]}"
            if dk in target_key_set:
                dk = f"{dk}-{i:x}"
            dv = _rand_7digit(rng)
            lines.append(f"One of the special magic numbers for {dk} is: {dv}.")

    context = "\n".join(lines)
    est = int(round(total_lines * avg_toks)) + overhead_tokens
    keys_str = ", ".join(k for k, _ in target_pairs)
    schema_hint = ", ".join(f'"{k}": "<7-digit>"' for k, _ in target_pairs)
    question = (
        f"What are the special magic numbers for the following keys mentioned in the provided text: {keys_str}?\n"
        f"Return strict JSON only mapping each key to its exact number: {{{schema_hint}}}."
    )
    return RulerSample(
        task="niah_multiquery",
        target_tokens=target_tokens,
        estimated_tokens=est,
        seed=seed,
        context=context,
        question=question,
        expected={k: v for k, v in target_pairs},
        metadata={
            "total_lines": total_lines,
            "needle_depths": {
                k: round(p / float(max(1, total_lines - 1)), 4)
                for p, (k, _) in positions.items()
            },
        },
    )


def generate_vt(
    *,
    target_tokens: int,
    seed: int,
    num_chains: int = 4,
    num_hops: int = 4,
) -> RulerSample:
    """RULER vt: multi-hop variable tracking with concurrent distractor chains across full depth."""
    rng = random.Random(seed)
    used_vars: set[str] = set()
    used_vals: set[str] = set()

    chains: list[tuple[str, list[str]]] = []
    for _ in range(num_chains):
        val = str(rng.randint(10_000, 99_999))
        while val in used_vals:
            val = str(rng.randint(10_000, 99_999))
        used_vals.add(val)
        chain_vars = [_rand_var(rng, used_vars, 5) for _ in range(num_hops + 1)]
        chains.append((val, chain_vars))

    target_val, target_vars = chains[0]

    # Build ordered assignment statements for every chain.
    chain_stmts: list[list[str]] = []
    for val, cvars in chains:
        stmts = [f"VAR {cvars[0]} = {val}."]
        for h in range(1, len(cvars)):
            stmts.append(f"VAR {cvars[h]} = {cvars[h - 1]}.")
        chain_stmts.append(stmts)

    sample_distractors = [
        f"VAR {''.join(_UPPER_LETTERS[(i + j * 7) % 26] for j in range(5))} = {10000 + i}. "
        f"VAR {''.join(_UPPER_LETTERS[(i + j * 11 + 3) % 26] for j in range(5))} = {20000 + i}."
        for i in range(16)
    ]
    # Random 5-letter uppercase variable identifiers split into ~2.5 BPE subwords each (+3 tokens per line over naive alpha estimate).
    avg_toks = _measure_avg_line_tokens(sample_distractors) + 3.0
    overhead_tokens = 150
    usable = max(240, int(target_tokens) - overhead_tokens)
    total_lines = max((num_hops + 1) * num_chains * 3, int(round(usable / avg_toks)))

    # Place each chain's hops in strictly increasing order spanning the full context.
    placed: dict[int, str] = {}
    used_pos: set[int] = set()
    for stmts in chain_stmts:
        n_s = len(stmts)
        prev_pos = -1
        for idx, stmt in enumerate(stmts):
            lo_frac = (idx + 0.08) / float(n_s)
            hi_frac = (idx + 0.92) / float(n_s)
            pos = int(round(total_lines * rng.uniform(lo_frac, hi_frac)))
            pos = max(prev_pos + 1, min(total_lines - (n_s - idx), pos))
            while pos in used_pos and pos < total_lines - 1:
                pos += 1
            used_pos.add(pos)
            placed[pos] = stmt
            prev_pos = pos

    # Pre-build a pool of non-colliding distractor variable names for fast O(N) generation at 900k.
    reserved = set(used_vars)
    lines: list[str] = []
    for i in range(total_lines):
        if i in placed:
            lines.append(placed[i])
            continue
        # Two fresh non-chain assignments per distractor line; never reuse any chain root value.
        v1 = "".join(_UPPER_LETTERS[rng.randrange(26)] for _ in range(5))
        while v1 in reserved:
            v1 = "".join(_UPPER_LETTERS[rng.randrange(26)] for _ in range(5))
        n1 = str(rng.randint(10_000, 99_999))
        while n1 in used_vals:
            n1 = str(rng.randint(10_000, 99_999))
        v2 = "".join(_UPPER_LETTERS[rng.randrange(26)] for _ in range(5))
        while v2 in reserved or v2 == v1:
            v2 = "".join(_UPPER_LETTERS[rng.randrange(26)] for _ in range(5))
        n2 = str(rng.randint(10_000, 99_999))
        while n2 in used_vals:
            n2 = str(rng.randint(10_000, 99_999))
        lines.append(f"VAR {v1} = {n1}. VAR {v2} = {n2}.")

    context = "\n".join(lines)
    est = int(round(total_lines * avg_toks)) + overhead_tokens
    question = (
        f"Memorize and track the chain(s) of variable assignment in the text above.\n"
        f"Find all {len(target_vars)} variables that are assigned the value {target_val} (directly or transitively).\n"
        'Return strict JSON only: {"variables": ["VAR1", "VAR2", ...]}.'
    )
    target_positions = sorted(
        p for p, s in placed.items() if any(f"VAR {v} =" in s for v in target_vars)
    )
    return RulerSample(
        task="vt",
        target_tokens=target_tokens,
        estimated_tokens=est,
        seed=seed,
        context=context,
        question=question,
        expected={"value": target_val, "variables": target_vars},
        metadata={
            "total_lines": total_lines,
            "num_chains": num_chains,
            "num_hops": num_hops,
            "target_depths": [round(p / float(max(1, total_lines - 1)), 4) for p in target_positions],
        },
    )


def generate_fwe(
    *,
    target_tokens: int,
    seed: int,
    alpha: float = 2.0,
    top_k: int = 3,
    vocab_size: int = 2000,
) -> RulerSample:
    """RULER fwe: Zeta/Zipfian coded-word stream requiring global frequency aggregation across full context."""
    rng = random.Random(seed)
    # Build deterministic coded-word vocabulary (5 lowercase letters) matching RULER's fwe format.
    vocab: list[str] = []
    seen: set[str] = set()
    while len(vocab) < vocab_size:
        w = "".join(_LOWER_LETTERS[rng.randrange(26)] for _ in range(5))
        if w not in seen:
            seen.add(w)
            vocab.append(w)

    # Random 5-letter coded strings are OOV for BPE tokenizers and average ~2.6 tokens each.
    toks_per_word = 2.6
    overhead_tokens = 140
    usable = max(300, int(target_tokens) - overhead_tokens)
    total_words = max(120, int(round(usable / toks_per_word)))

    # Power-law weights proportional to 1 / (rank ** alpha), exact deterministic counts with guaranteed strict gap.
    weights = [1.0 / ((r + 1) ** alpha) for r in range(vocab_size)]
    w_sum = sum(weights)

    # Sample from exact Zipf/Zeta CDF using inverse transform via bisect for speed at 900k tokens.
    cdf: list[float] = []
    acc = 0.0
    for w in weights:
        acc += w / w_sum
        cdf.append(acc)
    cdf[-1] = 1.0

    # Deterministic expected counts + mild seeded noise, guaranteeing strictly unique top_k ranks.
    counts = [0] * vocab_size

    for _ in range(total_words):
        idx = bisect.bisect_left(cdf, rng.random())
        if idx >= vocab_size:
            idx = vocab_size - 1
        counts[idx] += 1

    # Ensure strict separation between rank top_k-1 and rank top_k so grading is unambiguous.
    order = sorted(range(vocab_size), key=lambda i: (-counts[i], vocab[i]))
    min_gap = max(3, int(round(counts[order[top_k]] * 0.15)))
    if counts[order[top_k - 1]] - counts[order[top_k]] < min_gap:
        boost = min_gap - (counts[order[top_k - 1]] - counts[order[top_k]])
        for r in range(top_k):
            counts[order[r]] += boost + (top_k - r)

    # Recompute final ranking after tie-break guard.
    ranked = sorted(range(vocab_size), key=lambda i: (-counts[i], vocab[i]))
    top_words = [vocab[i] for i in ranked[:top_k]]
    top_counts = {vocab[i]: counts[i] for i in ranked[: top_k + 2]}

    # Materialize word stream and shuffle uniformly across the full context span.
    stream: list[str] = []
    for idx, c in enumerate(counts):
        if c > 0:
            stream.extend([vocab[idx]] * c)
    rng.shuffle(stream)

    # Format in readable 20-word lines so tokenizers and replay UI handle it cleanly.
    lines = [" ".join(stream[i : i + 20]) for i in range(0, len(stream), 20)]
    context = "\n".join(lines)
    est = int(round(len(stream) * toks_per_word)) + overhead_tokens
    question = (
        f"Read the coded text above and identify the {top_k} most frequently appearing coded words.\n"
        f'Return strict JSON only with the {top_k} most frequent words: {{"top_words": ["word1", "word2", "word3"]}}.'
    )
    return RulerSample(
        task="fwe",
        target_tokens=target_tokens,
        estimated_tokens=est,
        seed=seed,
        context=context,
        question=question,
        expected={"top_words": top_words, "top_counts": top_counts},
        metadata={
            "total_words": len(stream),
            "vocab_size": vocab_size,
            "alpha": alpha,
            "top_counts": top_counts,
        },
    )


def generate_ruler_sample(*, task: str, target_tokens: int, seed: int) -> RulerSample:
    if task == "niah_multikey_3":
        return generate_niah_multikey_3(target_tokens=target_tokens, seed=seed)
    if task == "niah_multivalue":
        return generate_niah_multivalue(target_tokens=target_tokens, seed=seed)
    if task == "niah_multiquery":
        return generate_niah_multiquery(target_tokens=target_tokens, seed=seed)
    if task == "vt":
        return generate_vt(target_tokens=target_tokens, seed=seed)
    if task == "fwe":
        return generate_fwe(target_tokens=target_tokens, seed=seed)
    raise ValueError(f"Unknown RULER task: {task}")
