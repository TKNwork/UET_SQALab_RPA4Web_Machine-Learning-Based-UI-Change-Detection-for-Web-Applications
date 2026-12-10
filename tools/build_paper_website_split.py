"""Freeze a website-disjoint split of the paper's evaluation cohorts."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlsplit


SEED = 20261210
COHORTS = {"geometry_first": (131, 270), "geometry_second": (165, 421),
           "content": (500, 122), "visibility": (500, 333)}
SHARED_SUFFIXES = {"co.uk", "com.au"}
# Separate domain names for the same site in the stored cohorts.
ALIASES = {"stackoverflow.co": "stackoverflow.com", "trailhead.com": "salesforce.com",
           "onepagelove.kit.com": "onepagelove.com", "thewirecutter.com": "wirecutter.com"}


def website(host):
    if host in ALIASES:
        return ALIASES[host]
    parts = host.split(".")
    suffix = ".".join(parts[-2:])
    domain = ".".join(parts[-3:]) if suffix in SHARED_SUFFIXES else suffix
    return ALIASES.get(domain, domain)


def build(repo, labels):
    rows = {}
    for name, lower, upper in (("dataset1", 0, 500), ("dataset2", 502, 1005)):
        for path in sorted((repo / name).glob("*/metadata.json")):
            sample_id = path.parent.name.split("_", 1)[0]
            if not sample_id.isdecimal() or not lower <= int(sample_id) <= upper:
                continue
            number = int(sample_id)
            metadata = json.loads(path.read_text(encoding="utf-8-sig"))
            if int(metadata["pair_id"]) != number or sample_id in rows:
                raise ValueError(f"Duplicate or inconsistent pair ID: {path}")
            annotation_path = labels / f"{sample_id}.json"
            annotation = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
            if int(annotation["pair_id"]) != number:
                raise ValueError(f"Inconsistent label ID: {annotation_path}")
            counts = Counter(kind for box in annotation["bboxes"] for kind in box["type"])
            members = {}
            if counts["geometry"]:
                members["geometry_first" if name == "dataset1" else "geometry_second"] = counts["geometry"]
            if number < 500:
                members.update(content=counts["content"], visibility=counts["visibility"])
            if members:
                host = urlsplit(metadata["environment"]["url"]).hostname
                if not host or "." not in host:
                    raise ValueError(f"Missing or unsupported hostname: {path}")
                rows[sample_id] = {"sample": path.parent.name, "dataset": name,
                                   "website": website(host.lower()), "cohorts": members}
    if {kind: (sum(kind in r["cohorts"] for r in rows.values()),
               sum(r["cohorts"].get(kind, 0) for r in rows.values())) for kind in COHORTS} != COHORTS:
        raise ValueError("Input does not match the four paper evaluation cohorts")
    sites = {r["website"] for r in rows.values()}
    ranked = sorted(sites, key=lambda site: sha256(f"{SEED}:{site}".encode()).hexdigest())
    dev = set(ranked[:round(0.30 * len(ranked))])
    split = {key: sorted(i for i, row in rows.items() if (row["website"] in dev) == (key == "dev"))
             for key in ("dev", "test")}
    return rows, split


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=root)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--output", type=Path, default=root / "splits")
    args = parser.parse_args()
    rows, split = build(args.repo, args.labels or args.repo / "thesis-dataset-main/groundtruth")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, ids in split.items():
        (args.output / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    manifest = {"seed": SEED, "selection": "lowest SHA256(seed:website), 30% of websites",
                "website_aliases": ALIASES, "pairs": dict(sorted(rows.items()))}
    (args.output / "pairs.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    for name, ids in split.items():
        print(name, len(ids), len({rows[i]["website"] for i in ids}),
              {kind: (sum(kind in rows[i]["cohorts"] for i in ids),
                      sum(rows[i]["cohorts"].get(kind, 0) for i in ids)) for kind in COHORTS})


if __name__ == "__main__":
    main()
