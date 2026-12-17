"""Private CPU audit with optional comparison to an independent field scorer."""
import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
from pathlib import Path
import re
import string
import sys

from transformers import AutoTokenizer
SHORT = "Reply with only the short answer, a name, a phrase, yes or no. No explanation."


def check_scores(output, truth):
    def normalize(text):
        plain = "".join(c for c in text.lower() if c not in string.punctuation)
        return " ".join(re.sub(r"\b(?:a|an|the)\b", " ", plain).split())
    left, right = normalize(output), normalize(truth)
    em = int(left == right)
    special = {"yes","no","noanswer"}
    if not em and (left in special or right in special):
        return 0, 0.
    u, v = Counter(left.split()), Counter(right.split())
    numerator = 2 * sum(min(count, v[word]) for word, count in u.items())
    denominator = sum(u.values()) + sum(v.values())
    return em, numerator / denominator if denominator else 0.


def main():
    a = argparse.ArgumentParser()
    a.add_argument("files", nargs="+", type=Path)
    a.add_argument("--tag", default="q15")
    a.add_argument("--model", type=Path, default=Path("../field/models/Q15"))
    a.add_argument("--out", type=Path, default=Path("results/qa"))
    a.add_argument("--field", type=Path, help="Optional directory containing hot/score.py")
    args = a.parse_args()
    if args.field:
        sys.path.insert(0, str(args.field.resolve()))
        from hot.score import scores as external
        from hot.run import SHORT as previous_instruction
        assert previous_instruction == SHORT
    root = args.out
    meta = json.loads((root / "meta.json").read_text())
    split = meta["split"]
    with (root / "rows.csv").open() as f:
        rows = list(csv.DictReader(f))
    n = 384
    assert n == meta["n"] and meta["reader"]["instruction"] == SHORT
    assert meta["reader"]["revision"] == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    assert meta["reader"]["limit"] == 12
    policies = {r["policy"] for r in rows}
    results = {(int(r["i"]), r["policy"]):r for r in rows}
    assert len(rows) == len(results) == len(policies)*n
    assert {"all10", "closed", "oracle"} <= policies
    ids = {}
    for file in args.files:
        with file.open(encoding="utf-8-sig", newline="") as f:
            for line in csv.DictReader(f):
                i, p = int(float(line["i"])), line["policy"].strip()
                if 0 <= i < n and p in policies:
                    assert (i,p) not in ids
                    ids[i,p] = sorted([int(float(line["u"])), int(float(line["v"]))])
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    private = Path("private")
    shared = set()
    def panel(suffix):
        with (private / (split+suffix+".jsonl")).open() as f:
            return list(map(json.loads, itertools.islice(f, n)))
    examples, keys = panel(""), panel("key")
    assert len(examples) == len(keys) == n
    for i in range(n):
        vault = private/"reader"/args.tag/split/f"{i:04d}.json"
        state = json.loads(vault.read_text())
        assert state["id"] == meta["request_config"]
        key = keys[i]
        ids[i,"closed"] = []
        ids[i,"oracle"] = sorted(key["gold"])
        ids[i,"all10"] = list(range(10))
        d = examples[i]
        for p in sorted(policies):
            row = results[i,p]
            order = ids[i,p]
            assert len(order) == int(row["documents"]) == len(set(order))
            assert len(set(order).intersection(key["gold"])) == int(row["hits"])
            body = [d["q"]]
            for j in order:
                title, text = d["docs"][j]
                body.append(title+" | "+text)
            body.append(body.pop(0))
            body.append(SHORT)
            prompt = [dict(role="system", content="You are a helpful assistant."),
                      dict(role="user", content="\n".join(body))]
            text_ids = tok.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
            signature = hashlib.sha256(json.dumps(text_ids, separators=(",",":")).encode()).hexdigest()
            assert row["prompt"] == signature
            ev = state["requests"][signature]
            assert ev["seq"] == text_ids and ev["env"] == meta["environment"]
            generated = ev["generated"]
            assert len(text_ids) == int(row["input"]) and len(generated) == int(row["output"])
            eos = set(meta["environment"]["eos"])
            assert not set(generated[:-1]) & eos
            assert int(generated[-1] not in eos) == int(row["capped"])
            text = tok.decode(generated, skip_special_tokens=True).strip()
            em, f1 = check_scores(text, key["a"])
            if args.field:
                ref_em, ref_f1 = external(text, key["a"])
                assert em == ref_em and abs(f1 - ref_f1) < 1e-12
            assert em == int(row["em"]) and abs(f1 - float(row["f1"])) < 1e-12
            assert int(not text) == int(row["empty"]) and int(row["ns"]) == ev["ns"]
            shared.add((i, signature))
    count = json.loads((root / "charges.json").read_text())
    assert count["unique"]["calls"] == len(shared)
    assert count["logical"]["calls"] == len(rows)
    print("PASS reader evidence, prompt identities, token lengths and answer metrics",
          n, "questions", len(rows), "logical calls", len(shared), "unique calls",
          "field scorer also checked", bool(args.field))


if __name__ == "__main__":
    main()
