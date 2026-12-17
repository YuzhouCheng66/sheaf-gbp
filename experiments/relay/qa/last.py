"""Offline, unbatched HotpotQA reader. Run from relay/. Keep private/ off the public path."""
import argparse
import csv
import hashlib
import itertools
import json
import os
import random
import re
import string
import time
from collections import Counter, defaultdict
from pathlib import Path

REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
WEIGHTS = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
FILES = ("config.json", "generation_config.json", "tokenizer.json",
         "tokenizer_config.json", "model.safetensors")
SYSTEM = "You are a helpful assistant."
SHORT = "Reply with only the short answer, a name, a phrase, yes or no. No explanation."
LIMIT = 12
N = 384
CONTROLS = ("closed", "all10", "oracle")
SEED = 197023
PRIVATE = Path("private")


def digest(value):
    body = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()


def checksum(path):
    m = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            m.update(buf)
    return m.hexdigest()


def atomic(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)


def normalize(s):
    a = s.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", a).split())


def metric(answer, reference):
    x, y = normalize(answer), normalize(reference)
    em = int(x == y)
    if not em and {x, y}.intersection({"yes", "no", "noanswer"}):
        return em, 0.
    a, b = x.split(), y.split()
    matched = sum((Counter(a) & Counter(b)).values())
    if not matched:
        return em, 0.
    p, r = matched / len(a), matched / len(b)
    return em, 2 * p * r / (p + r)


def number(s):
    # Allow numerical columns re-exported from a data frame as integral floats.
    v = float(s)
    assert v.is_integer()
    return int(v)


def pair(a, b):
    u, v = sorted((number(a), number(b)))
    assert 0 <= u < v < 10
    return u, v


def first(path):
    with path.open() as f:
        rows = [json.loads(s) for s in itertools.islice(f, N)]
    assert len(rows) == N
    return rows


def uid(q):
    return hashlib.sha256(" ".join(re.findall("[a-z0-9]+", q.lower())).encode()).hexdigest()


def schedule(args):
    data = first(PRIVATE / (args.split + ".jsonl"))
    # Only the oracle sees gold article positions. No answer is passed to generation.
    labels = first(PRIVATE / (args.split + "key.jsonl"))
    ids = [uid(r["q"]) for r in data]
    assert len(set(ids)) == N
    choices = {}
    only = set(args.policy)
    for file in args.files:
        with file.open(encoding="utf-8-sig", newline="") as f:
            rows = csv.DictReader(f)
            assert {"i", "policy", "u", "v"} <= set(rows.fieldnames or [])
            for row in rows:
                name = row["policy"].strip()
                if only and name not in only:
                    continue
                assert name and name not in CONTROLS, "Empty name or conflict with reader controls"
                i = number(row["i"])
                assert i >= 0
                if i >= N:
                    continue
                values = choices.setdefault(name, {})
                assert i not in values, ("Repeated policy and index", name, i)
                values[i] = pair(row["u"], row["v"])
    assert choices and (not only or set(choices) == only), "No matching rows or unknown policy"
    for name, chosen in choices.items():
        assert set(chosen) == set(range(N)), ("Incomplete policy", name, len(chosen))
    plans = []
    for i, row in enumerate(data):
        articles = row["docs"]
        assert len(articles) == 10 and len({a for a, b in articles}) == 10
        assert all(isinstance(a, str) and isinstance(b, str) and a and b for a, b in articles)
        key = labels[i]
        assert key.get("uid", ids[i]) == ids[i], ("Question-key mismatch", i)
        plan = {p: choices[p][i] for p in sorted(choices)}
        plan.update(closed=(), all10=tuple(range(10)), oracle=pair(*key["gold"]))
        plans.append(plan)
    return data, plans


def messages(row, items):
    evidence = [" | ".join(row["docs"][k]) for k in items]
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "\n".join([*evidence, row["q"], SHORT])}]


def tokens(tok, row, items):
    return tok.apply_chat_template(messages(row, items), tokenize=True, add_generation_prompt=True)


def cache_path(args, i):
    return PRIVATE / "reader" / args.tag / args.split / ("%04d.json" % i)


def read_cache(args, i, identity):
    path = cache_path(args, i)
    if not path.exists():
        return {"id": identity, "requests": {}}
    stored = json.loads(path.read_text())
    assert stored["id"] == identity, ("Incompatible run. Use another --tag", i)
    return stored


def decode(tok, ids):
    return tok.decode(ids, skip_special_tokens=True).strip()


def execute(args, indices, data, plans, tok, identity):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_grad_enabled(False)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, local_files_only=True,
        attn_implementation="sdpa", use_safetensors=True).to("cuda").eval()
    env = dict(torch=str(torch.__version__), transformers=transformers.__version__,
               cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
               dtype="bfloat16", attention="sdpa", batch=1)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    assert eos and None not in eos and tok.pad_token_id is not None
    env["eos"] = sorted(eos)
    print("Reader platform", env, flush=True)

    def generate(seq):
        assert 0 < len(seq) <= model.config.max_position_embeddings - LIMIT
        inputs = torch.tensor([seq], device="cuda", dtype=torch.long)
        ids = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                             use_cache=True, do_sample=False, num_beams=1, max_new_tokens=LIMIT,
                             pad_token_id=tok.pad_token_id, temperature=None, top_p=None, top_k=None)
        out = ids[0, len(seq):].cpu().tolist()
        assert 1 <= len(out) <= LIMIT and not set(out[:-1]).intersection(eos)
        assert len(out) == LIMIT or out[-1] in eos
        decode(tok, out)  # decoding is inside the timed reader
        return out

    warm = dict(q="Which article mentions music?",
                docs=[["Text %d" % j, "The musician wrote music in the city. " * (8 + j)]
                      for j in range(10)])
    for k in (0, 2, 10, 2):
        generate(tokens(tok, warm, range(k)))
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    actual = input_total = output_total = timed = 0
    for j, i in enumerate(indices):
        row = data[i]
        record = read_cache(args, i, identity)
        req = record["requests"]
        # Group equivalent document tuples before tokenizing. Keep arm order out of timing.
        tuples = sorted(set(plans[i].values()))
        random.Random(SEED + i).shuffle(tuples)
        for item_ids in tuples:
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            seq = tokens(tok, row, item_ids)
            key = digest(seq)
            if key in req:
                assert req[key]["seq"] == seq and req[key]["env"] == env
                continue
            t1 = time.perf_counter_ns()
            out = generate(seq)
            torch.cuda.synchronize()
            t2 = time.perf_counter_ns()
            req[key] = dict(seq=seq, generated=out, env=env,
                            prep_ns=t1-t0, ns=t2-t0, eos=int(out[-1] in eos))
            actual += 1
            input_total += len(seq)
            output_total += len(out)
            timed += t2 - t0
        atomic(cache_path(args, i), record)
        if j == 0 or (j+1) % 16 == 0 or j+1 == len(indices):
            print("reader", j+1, "/", len(indices), "new calls", actual, "elapsed s",
                  round((time.perf_counter_ns()-start)/1e9, 2), flush=True)
    print("New calls in this process", actual, "input", input_total, "output", output_total,
          "total service seconds", timed/1e9, flush=True)


def score(args, data, plans, tok, identity, config):
    from report import summarize, write_csv
    labels = first(PRIVATE / (args.split + "key.jsonl"))
    rows, envs = [], {}
    for i, (example, plan, key) in enumerate(zip(data, plans, labels)):
        record = read_cache(args, i, identity)
        gold = set(key["gold"])
        assert isinstance(key["a"], str) and tuple(sorted(gold)) == plan["oracle"]
        seen = {}
        for p, ids in sorted(plan.items()):
            if ids not in seen:
                s = tokens(tok, example, ids)
                h = digest(s)
                assert h in record["requests"], ("Missing response", i, p)
                result = record["requests"][h]
                assert result["seq"] == s
                out = result["generated"]
                stop = set(result["env"]["eos"])
                assert 1 <= len(out) <= LIMIT and not set(out[:-1]).intersection(stop)
                assert int(out[-1] in stop) == result["eos"]
                assert len(out) == LIMIT or result["eos"]
                answer = decode(tok, out)
                em, f1 = metric(answer, key["a"])
                envs[digest(result["env"])] = result["env"]
                seen[ids] = dict(prompt=h, em=em, f1=f1, empty=int(not answer),
                                 input=len(s), output=len(out), capped=1-result["eos"],
                                 prep_ns=result["prep_ns"], ns=result["ns"])
            rows.append(dict(i=i, policy=p, documents=len(ids), hits=len(set(ids)&gold),
                             **seen[ids]))
    assert len(envs) == 1, "Hardware or generation environment changed between requests"
    root = args.out
    root.mkdir(exist_ok=True, parents=True)
    write_csv(root / "rows.csv", rows)
    meta = dict(n=N, split=args.split, reader=config, environment=next(iter(envs.values())),
                request_config=identity, schedule=digest(plans), panel=digest(data),
                csv_files=[checksum(f) for f in args.files])
    atomic(root / "meta.json", meta)
    summarize(root)


def main():
    assert __debug__, "Run with assertions enabled"
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--policy", action="append", default=[])
    parser.add_argument("--stage", choices=["run", "plan", "score"], default="run")
    parser.add_argument("--split", choices=["test", "confirm"], default="test")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--tag", default="q15")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", type=Path, default=Path("../field/models/Q15"))
    args = parser.parse_args()
    assert 0 <= args.shard < args.parts <= N
    assert args.stage != "score" or args.parts == 1
    assert re.fullmatch(r"[A-Za-z0-9_-]+", args.tag)
    args.out = args.out or Path("results") / ("qa" if args.split == "test" else "qa-confirm")
    os.umask(0o077)
    data, plans = schedule(args)
    indices = list(range(args.shard, N, args.parts))
    print("Policy names", list(plans[0]), "questions", len(indices),
          "logical calls", len(indices)*len(plans[0]), "unique by document set",
          sum(len(set(plans[i].values())) for i in indices), flush=True)
    if args.stage == "plan":
        return
    from transformers import AutoTokenizer
    config = dict(checkpoint="Qwen2.5-1.5B-Instruct", revision=REVISION,
                  sha256={f:checksum(args.model / f) for f in FILES},
                  system=SYSTEM, instruction=SHORT, limit=LIMIT, greedy=True,
                  script=checksum(Path(__file__)))
    assert config["sha256"]["model.safetensors"] == WEIGHTS
    identity = digest(config)
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True, local_files_only=True)
    if args.stage == "run":
        execute(args, indices, data, plans, tok, identity)
    if args.parts == 1:
        score(args, data, plans, tok, identity, config)


if __name__ == "__main__":
    main()
