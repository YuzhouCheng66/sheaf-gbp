"""CPU fallback for qa/run.py. Same reader, prompts, ordering, token charges and answer metrics."""
import argparse
import os
import random
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import run


def execute(args, indices, data, plans, tok, identity):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    torch.manual_seed(run.SEED)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32, local_files_only=True,
        attn_implementation="sdpa", use_safetensors=True).to("cpu").eval()
    assert next(model.parameters()).device.type == "cpu"
    env = dict(torch=str(torch.__version__), transformers=transformers.__version__,
               cuda=None, gpu=None, device="cpu", dtype="float32", threads=torch.get_num_threads(),
               attention="sdpa", batch=1, executor=run.checksum(Path(__file__)))
    if Path("/proc/cpuinfo").is_file():
        env["processor"] = next((s.partition(":")[2].strip() for s in
                                 Path("/proc/cpuinfo").read_text().splitlines()
                                 if s.startswith("model name")), "unknown")
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    assert eos and None not in eos and tok.pad_token_id is not None
    env["eos"] = sorted(eos)
    print("Reader platform", env, flush=True)

    def generate(seq):
        assert 0 < len(seq) <= model.config.max_position_embeddings - run.LIMIT
        inputs = torch.tensor([seq], device="cpu", dtype=torch.long)
        ids = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                             use_cache=True, do_sample=False, num_beams=1, max_new_tokens=run.LIMIT,
                             pad_token_id=tok.pad_token_id, temperature=None, top_p=None, top_k=None)
        out = ids[0, len(seq):].tolist()
        assert 1 <= len(out) <= run.LIMIT and not set(out[:-1]).intersection(eos)
        assert len(out) == run.LIMIT or out[-1] in eos
        run.decode(tok, out)
        return out

    warm = dict(q="Which article mentions music?",
                docs=[["Text %d" % j, "The musician wrote music in the city. " * (8 + j)]
                      for j in range(10)])
    for k in (0, 2, 10, 2):
        generate(run.tokens(tok, warm, range(k)))
    start = time.perf_counter_ns()
    actual = input_total = output_total = timed = 0
    for j, i in enumerate(indices):
        row = data[i]
        record = run.read_cache(args, i, identity)
        req = record["requests"]
        tuples = sorted(set(plans[i].values()))
        random.Random(run.SEED + i).shuffle(tuples)
        for item_ids in tuples:
            t0 = time.perf_counter_ns()
            seq = run.tokens(tok, row, item_ids)
            key = run.digest(seq)
            if key in req:
                assert req[key]["seq"] == seq and req[key]["env"] == env
                continue
            t1 = time.perf_counter_ns()
            out = generate(seq)
            t2 = time.perf_counter_ns()
            req[key] = dict(seq=seq, generated=out, env=env,
                            prep_ns=t1-t0, ns=t2-t0, eos=int(out[-1] in eos))
            actual += 1
            input_total += len(seq)
            output_total += len(out)
            timed += t2 - t0
        run.atomic(run.cache_path(args, i), record)
        print("reader", j+1, "/", len(indices), "new calls", actual, "elapsed s",
              round((time.perf_counter_ns()-start)/1e9, 2), flush=True)
    print("New calls in this process", actual, "input", input_total, "output", output_total,
          "total service seconds", timed/1e9, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--threads", type=int, choices=(2,3,4), default=3)
    parser.add_argument("--tag", default="cpu")
    parser.add_argument("--out")
    parser.add_argument("--split", choices=("test","confirm"), default="test")
    local, remaining = parser.parse_known_args()
    assert local.tag == "cpu" or local.tag.startswith("cpu-"), "Use a separate CPU cache tag"
    threads = local.threads
    out = local.out or ("results/qa-cpu" if local.split=="test" else "results/qa-cpu-confirm")
    assert Path(out).resolve() not in {Path("results/qa").resolve(), Path("results/qa-confirm").resolve()}
    sys.argv = [sys.argv[0], *remaining, "--split", local.split, "--tag", local.tag, "--out", out]
    run.execute = execute
    run.main()
