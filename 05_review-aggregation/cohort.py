"""Seeded game selection, named groups, and reusable frozen cohort inputs."""

import hashlib
import json
from pathlib import Path
import re

import numpy as np

import sqlite_helpers


SAMPLING_ALGORITHM = "numpy.PCG64; SHA256 of JSON [seed, group name]; sorted eligible appids; v1"


def positive(value, label):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def appid_list(values, label):
    if not isinstance(values, list):
        raise ValueError(f"{label} must be a list of positive integer app IDs")
    return sorted({positive(value, label) for value in values})


def read_appids(path: Path) -> list:
    """Accept a JSON ID list or a text file with whitespace/commas and # comments."""
    text = path.read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        return appid_list(json.loads(text), str(path))
    tokens = re.split(r"[\s,]+", "\n".join(line.split("#", 1)[0] for line in text.splitlines()).strip())
    try:
        return appid_list([int(token) for token in tokens if token], str(path))
    except ValueError as exc:
        raise ValueError(f"{path}: expected positive integer app IDs: {exc}") from exc


def read_groups(path: Path) -> list:
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != {"groups"}:
        raise ValueError("Cohort config must contain only a 'groups' list")
    groups = config["groups"]
    if not isinstance(groups, list) or not groups:
        raise ValueError("Cohort config requires at least one group")
    result = []
    for group in groups:
        if not isinstance(group, dict):
            raise ValueError("Each cohort group must be an object")
        unknown = set(group) - {"name", "sample", "min_reviews", "max_reviews", "appids", "appids_file"}
        if unknown:
            raise ValueError(f"Unknown group settings: {sorted(unknown)}")
        group = dict(group)
        if "appids_file" in group:
            if not isinstance(group["appids_file"], str):
                raise ValueError("appids_file must be a path string")
            ids_path = path.parent / group.pop("appids_file")
            group["appids"] = appid_list(group.get("appids", []), "appids") + read_appids(ids_path)
        result.append(group)
    return result


def sample_groups(conn, specs: list, seed: int, include_descriptions: bool) -> dict:
    """Groups sample independently; overlaps retain labels and deduplicate in the union."""
    counts = sqlite_helpers.review_counts(conn, include_descriptions)
    groups, names = [], set()
    for spec in specs:
        name = spec.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in names:
            raise ValueError(f"Group names must be unique letters/digits/underscores/hyphens: {name!r}")
        names.add(name)
        if "sample" in spec:
            if "appids" in spec:
                raise ValueError(f"Group {name}: choose either sample or explicit app IDs")
            size = positive(spec["sample"], f"Group {name} sample")
            lower = positive(spec.get("min_reviews", 1), f"Group {name} min_reviews")
            upper = spec.get("max_reviews")
            if upper is not None:
                positive(upper, f"Group {name} max_reviews")
                if upper < lower:
                    raise ValueError(f"Group {name}: max_reviews must be >= min_reviews")
            eligible = [appid for appid, count in counts.items()
                        if count >= lower and (upper is None or count <= upper)]
            if len(eligible) < size:
                raise ValueError(f"Group {name}: requested {size} games but only {len(eligible)} eligible "
                                 f"with embedded-review count in [{lower}, {upper or 'unbounded'}]")
            # A group's draws do not change when another group is added or reordered.
            seed_hash = hashlib.sha256(json.dumps([seed, name]).encode("utf-8")).digest()
            rng = np.random.Generator(np.random.PCG64(int.from_bytes(seed_hash, "big")))
            selected = sorted(int(appid) for appid in rng.choice(eligible, size=size, replace=False))
            groups.append({
                "name": name, "mode": "sample", "sample": size,
                "min_reviews": lower, "max_reviews": upper,
                "eligible_count": len(eligible),
                "eligible_appids_sha256": hashlib.sha256(json.dumps(eligible).encode("ascii")).hexdigest(),
                "appids": selected,
            })
        else:
            if "min_reviews" in spec or "max_reviews" in spec:
                raise ValueError(f"Group {name}: review-count filters apply only to sampled groups")
            selected = appid_list(spec.get("appids", []), f"Group {name} appids")
            if not selected:
                raise ValueError(f"Group {name}: explicit app ID list is empty")
            missing = sorted(set(selected) - counts.keys())
            if missing:
                raise ValueError(f"Group {name}: games lack required embeddings: {missing}")
            groups.append({"name": name, "mode": "explicit", "appids": selected})
    return {
        "mode": "groups", "seed": seed,
        "sampling_algorithm": SAMPLING_ALGORITHM,
        "count_basis": "Rows in review_embeddings, not chunks or Steam total reviews",
        "requires_descriptions": include_descriptions,
        "groups": groups,
    }


def group_memberships(selection: dict) -> dict:
    memberships = {}
    for group in selection["groups"]:
        for appid in group["appids"]:
            memberships.setdefault(appid, []).append(group["name"])
    return memberships


def read_frozen(path: Path, include_descriptions: bool) -> dict:
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(frozen, dict) or frozen.get("format_version") != 1 or frozen.get("status") != "complete":
        raise ValueError("Expected a complete version-1 cohort.json")
    if frozen.get("include_descriptions") is not include_descriptions:
        raise ValueError("Frozen cohort must use the same --include-descriptions setting")
    games = frozen.get("games")
    selection = frozen.get("selection")
    if (not isinstance(games, list) or not games or not isinstance(selection, dict)
            or "seed" not in selection or not isinstance(frozen.get("source"), dict)):
        raise ValueError("Frozen cohort is missing games, selection, seed or source")
    groups = selection.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("Frozen cohort requires named groups")
    names = set()
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("name"), str) or group["name"] in names:
            raise ValueError("Frozen cohort requires unique named groups")
        names.add(group["name"])
        if not appid_list(group.get("appids"), "Frozen group appids"):
            raise ValueError("Frozen cohort has an empty group")
    expected = sorted(group_memberships(selection))
    actual = []
    for game in games:
        if not isinstance(game, dict):
            raise ValueError("Invalid frozen game record")
        actual.append(positive(game.get("appid"), "Frozen appid"))
        ids = game.get("review_ids")
        if not ids or appid_list(ids, "Frozen review IDs") != ids:
            raise ValueError("Frozen review IDs must be nonempty, sorted and unique")
        if not isinstance(game.get("input_embeddings_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", game["input_embeddings_sha256"]):
            raise ValueError("Frozen game requires an input embedding SHA256")
    if actual != expected:
        raise ValueError("Frozen game IDs must match the sorted unique union of groups")
    return frozen


def select(conn, args) -> tuple:
    """Return selection metadata and (when replaying) frozen game references."""
    if args.cohort:
        frozen = read_frozen(args.cohort, args.include_descriptions)
        selection = dict(frozen["selection"])
        selection["replayed_from"] = str(args.cohort.resolve())
        selection["frozen_source"] = frozen["source"]
        return selection, {game["appid"]: game for game in frozen["games"]}

    explicit = list(args.appid or [])
    if args.appid_file:
        explicit += read_appids(args.appid_file)
        if not explicit:
            raise ValueError("Explicit app ID file is empty")
    if args.cohort_config:
        specs = read_groups(args.cohort_config)
    elif args.sample:
        specs = [{"name": "sample", "sample": args.sample,
                  "min_reviews": args.min_reviews or 1, "max_reviews": args.max_reviews}]
    else:
        selected = sqlite_helpers.select_appids(conn, explicit or None, args.limit or 5)
        return {"mode": "explicit" if explicit else "first", "seed": None,
                "groups": [{"name": "anchors" if explicit else "first", "mode": "explicit", "appids": selected}]}, {}
    if explicit:
        specs.append({"name": "anchors", "appids": explicit})
    return sample_groups(conn, specs, args.seed, args.include_descriptions), {}
