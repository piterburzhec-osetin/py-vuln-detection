"""Build repository-disjoint binary classification splits from PyVul."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def read_pairs(path):
    pairs = []
    incomplete = 0
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record["programming_language"] != "Python":
                continue
            before, after = record["code_before"], record["code_after"]
            if not before or not after or not before.strip() or not after.strip():
                incomplete += 1
                continue
            commit = record["commit"]
            repository = commit.split("/commit/", 1)[0].removeprefix("https://github.com/").lower()
            pairs.append((line_number, repository, commit, before, after))
    return pairs, incomplete


def group_pairs(pairs):
    """Keep repositories sharing any exact code text in the same split."""
    by_repository = defaultdict(list)
    neighbors = defaultdict(set)
    first_repository = {}
    for pair in pairs:
        _, repository, _, before, after = pair
        by_repository[repository].append(pair)
        for code in (before, after):
            other = first_repository.setdefault(code, repository)
            neighbors[repository].add(other)
            neighbors[other].add(repository)

    visited = set()
    groups = []
    for repository in sorted(by_repository):
        if repository in visited:
            continue
        pending = [repository]
        visited.add(repository)
        group = []
        while pending:
            current = pending.pop()
            group.extend(by_repository[current])
            unseen = neighbors[current] - visited
            pending.extend(sorted(unseen))
            visited.update(unseen)
        groups.append(group)
    return sorted(groups, key=lambda group: (-len(group), min(pair[1] for pair in group)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/function_level_dataset.out"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/pyvul"))
    args = parser.parse_args()

    pairs, incomplete = read_pairs(args.input)
    conflicts = {pair[3] for pair in pairs} & {pair[4] for pair in pairs}
    clean = [pair for pair in pairs if conflicts.isdisjoint(pair[3:])]
    # Preserve each repository's provenance when identical pairs span projects.
    unique = list({(pair[1], *pair[3:]): pair for pair in reversed(clean)}.values())
    splits = {"train": [], "validation": [], "test": []}
    targets = dict(zip(splits, (0.70, 0.15, 0.15)))
    for group in group_pairs(unique):
        split = max(splits, key=lambda name: targets[name] * len(unique) - len(splits[name]))
        splits[split].extend(group)
    if any(not pairs for pairs in splits.values()):
        raise ValueError("Too few independent repository groups to build all three splits")

    print(f"Incomplete pairs: {incomplete}")
    print(f"Pairs removed for conflicting labels: {len(pairs) - len(clean)}")
    print(f"Duplicate pairs removed within repositories: {len(clean) - len(unique)}")
    args.output.mkdir(parents=True, exist_ok=True)
    for split, selected in splits.items():
        with (args.output / f"{split}.jsonl").open("w", encoding="utf-8") as output:
            for pair_id, repository, commit, before, after in sorted(selected):
                for label, code in ((1, before), (0, after)):
                    record = dict(pair_id=pair_id, repository=repository, commit=commit,
                                  label=label, code=code)
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
        repositories = len({pair[1] for pair in selected})
        print(f"{split}: {len(selected)} pairs, {repositories} repositories")


if __name__ == "__main__":
    main()
