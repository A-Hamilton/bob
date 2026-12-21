"""Everything the Colab notebook runs: load the model, run the Bob eval, write the spec into the
weights, train the LoRA and compare with Opus. The notebook calls these functions cell by cell.

Arms (all graded by the same Bob binary, same two-turn protocol Opus had):
  base_spec    the base model with Bob's full reference in its system prompt (what Opus had)
  base_short   the base model with a one-line system prompt (no reference)
  wsp          base_short, plus the reference's effect written straight into one layer's weights
  lora         LoRA fine-tuned on Bob-checked scripts, one-line system prompt
  lora_spec    the LoRA model with the full reference too
"""
import gc
import json
import os
import sys
import time

import torch

REPO = os.environ.get("BOB_REPO", "/content/bob")
sys.path.insert(0, os.path.join(REPO, "model", "eval"))
sys.path.insert(0, os.path.join(REPO, "model", "data"))

from tasks import TASKS  # noqa: E402
from grade import grade_one, feedback, extract_script, run_bob, summarize  # noqa: E402
from protocol import first_turn, repair_turn  # noqa: E402

SPEC_SYSTEM = open(os.path.join(REPO, "model", "eval", "system_prompt.txt")).read()
SHORT_SYSTEM = ("You write scripts for Bob, a 3D modeling language (files end in .pipe). Given a request, "
                "reply with one complete Bob script in a single ```pipe code block and nothing else.")
EXPECTED = json.load(open(os.path.join(REPO, "model", "eval", "expected.json")))


# ---------------------------------------------------------------- model

def pick_model():
    """Qwen3.5-9B in bf16 on a 40 GB+ GPU (A100 and up), else Qwen3-8B in 4-bit (T4, L4)."""
    props = torch.cuda.get_device_properties(0)
    mem = props.total_memory / 2 ** 30
    bf16 = torch.cuda.is_bf16_supported()
    if mem >= 35 and bf16:
        cfg = dict(model_id="Qwen/Qwen3.5-9B", quant4=False, dtype=torch.bfloat16, gen_bs=16, spec_bs=16)
    else:
        cfg = dict(model_id="Qwen/Qwen3-8B", quant4=True, dtype=torch.bfloat16 if bf16 else torch.float16,
                   gen_bs=8 if mem >= 20 else 6, spec_bs=6 if mem >= 20 else 4)
    cfg["gpu"] = f"{props.name} ({mem:.0f} GB)"
    return cfg


def load_model(cfg):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(cfg["model_id"])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(device_map="auto")
    if cfg["quant4"]:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=cfg["dtype"])
    kw["dtype"] = cfg["dtype"]
    model = None
    errors = []
    for cls_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
        try:
            import transformers
            cls = getattr(transformers, cls_name)
            try:
                model = cls.from_pretrained(cfg["model_id"], **kw)
            except TypeError:  # older transformers call it torch_dtype
                kw2 = dict(kw)
                kw2["torch_dtype"] = kw2.pop("dtype")
                model = cls.from_pretrained(cfg["model_id"], **kw2)
            break
        except (ValueError, KeyError, AttributeError) as e:
            errors.append(f"{cls_name}: {e}")
    if model is None:
        raise RuntimeError("could not load the model:\n" + "\n".join(errors))
    model.eval()
    return model, tok


def render(tok, messages, gen=True):
    kw = dict(tokenize=False, add_generation_prompt=gen)
    try:
        return tok.apply_chat_template(messages, enable_thinking=False, **kw)
    except TypeError:
        return tok.apply_chat_template(messages, **kw)


def end_of_turn(tok):
    """What the chat template puts after an assistant message (e.g. '<|im_end|>\\n')."""
    msgs = [{"role": "user", "content": "x"}]
    prefix = render(tok, msgs, gen=True)
    full = render(tok, msgs + [{"role": "assistant", "content": "QQZZQQ"}], gen=False)
    return full[full.index("QQZZQQ") + len("QQZZQQ"):] if full.startswith(prefix) else tok.eos_token


@torch.no_grad()
def generate(model, tok, convs, bs=8, max_new=1200, desc=""):
    """Greedy replies for a list of conversations, longest first so batches pad little."""
    outs = [None] * len(convs)
    texts = [render(tok, c) for c in convs]
    order = sorted(range(len(convs)), key=lambda i: -len(texts[i]))
    t0 = time.time()
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None,
                             top_k=None, pad_token_id=tok.pad_token_id)
        for j, i in enumerate(idx):
            outs[i] = tok.decode(out[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  {desc} {min(b + bs, len(order))}/{len(order)}  {time.time() - t0:.0f}s", flush=True)
    return outs


# ---------------------------------------------------------------- eval

def run_eval(model, tok, system, label, outdir, bs=8, redo=False):
    """Two turns per task, as Opus had: write, then one repair after Bob's report."""
    path = os.path.join(outdir, f"{label}.json")
    if os.path.exists(path) and not redo:
        print(f"{label}: already done, loading {path}")
        return json.load(open(path))
    conv1 = [[{"role": "system", "content": system}, {"role": "user", "content": first_turn(t["prompt"])}]
             for t in TASKS]
    r1 = generate(model, tok, conv1, bs=bs, desc=f"{label} turn 1")
    g1 = [grade_one(t, extract_script(r), EXPECTED[t["id"]]) for t, r in zip(TASKS, r1)]
    conv2 = [c + [{"role": "assistant", "content": r}, {"role": "user", "content": repair_turn(feedback(t, g))}]
             for c, r, t, g in zip(conv1, r1, TASKS, g1)]
    r2 = generate(model, tok, conv2, bs=bs, desc=f"{label} turn 2")
    g2 = [grade_one(t, extract_script(r), EXPECTED[t["id"]]) for t, r in zip(TASKS, r2)]
    res = dict(label=label, system=("spec" if system == SPEC_SYSTEM else "short"),
               pass1=sum(g["pass"] for g in g1), pass2=sum(g["pass"] for g in g2), n=len(TASKS),
               checks1=sum(g["score"] for g in g1) / len(g1), checks2=sum(g["score"] for g in g2) / len(g2),
               runs1=sum(g["ok"] for g in g1), runs2=sum(g["ok"] for g in g2),
               tasks=[dict(id=t["id"], reply1=a, reply2=b, grade1=x, grade2=y)
                      for t, a, b, x, y in zip(TASKS, r1, r2, g1, g2)])
    os.makedirs(outdir, exist_ok=True)
    json.dump(res, open(path, "w"), indent=1)
    print(f"{label}: pass {res['pass1']}/{res['n']} first try, {res['pass2']}/{res['n']} after one repair; "
          f"scripts that run {res['runs1']} then {res['runs2']}")
    return res


def opus_results():
    out = {}
    for turn in (1, 2):
        g = json.load(open(os.path.join(REPO, "model", "results", "opus", f"turn{turn}.graded.json")))
        out[f"pass{turn}"] = sum(r["pass"] for r in g)
        out[f"checks{turn}"] = sum(r["score"] for r in g) / len(g)
        out[f"runs{turn}"] = sum(r["ok"] for r in g)
    out["n"] = len(g)
    out["label"] = "opus"
    return out


def summary(results):
    rows = results + [opus_results()]
    print(f"{'arm':12s} {'first try':>10s} {'after repair':>13s} {'checks':>8s} {'runs':>6s}")
    for r in rows:
        print(f"{r['label']:12s} {r['pass1']:>4d}/{r['n']:<5d} {r['pass2']:>6d}/{r['n']:<6d} "
              f"{100 * r['checks2']:>7.1f}% {r['runs2']:>4d}")
    return rows


# ---------------------------------------------------------------- weight-space write

def decoder_layers(model):
    for path in ("model.layers", "model.language_model.layers", "model.model.layers",
                 "model.model.language_model.layers", "language_model.model.layers"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            continue
    raise RuntimeError("could not find the decoder layers")


def _down_proj(layer, hidden):
    mlp = getattr(layer, "mlp", None)
    if mlp is not None and hasattr(mlp, "down_proj"):
        return mlp.down_proj
    lin = [m for m in layer.modules() if hasattr(m, "out_features") and m.out_features == hidden]
    return lin[-1]


@torch.no_grad()
def measure_spec_shift(model, tok, pairs, n=32):
    """Mean change in each layer's output caused by having Bob's reference in the prompt,
    measured on the answer tokens of real (request, script) pairs. This is the 'task vector'
    the weight-space programming editors measured and wrote into weights."""
    eot = end_of_turn(tok)
    layers = decoder_layers(model)
    sums, count = None, 0
    for p in pairs[:n]:
        answer = "```pipe\n" + p["script"].strip() + "\n```" + eot
        acts = []
        for system in (SPEC_SYSTEM, SHORT_SYSTEM):
            prefix = render(tok, [{"role": "system", "content": system},
                                  {"role": "user", "content": first_turn(p["prompt"])}])
            pre_ids = tok(prefix, add_special_tokens=False)["input_ids"]
            ids = tok(prefix + answer, add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
            out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
            # hidden_states[i + 1] is the output of layer i; average over the answer tokens
            acts.append(torch.stack([h[0, len(pre_ids):].float().mean(0) for h in out.hidden_states[1:]]))
        d = acts[0] - acts[1]
        sums = d if sums is None else sums + d
        count += 1
        del out
        torch.cuda.empty_cache()
    shift = (sums / count).cpu()
    print(f"measured on {count} pairs; shift norm by layer:",
          " ".join(f"{v:.1f}" for v in shift.norm(dim=1).tolist()))
    assert len(shift) == len(layers)
    return shift


_saved_bias = {}


def write_shift(model, layer_idx, vec, alpha):
    """Write alpha * vec into the bias of one layer's MLP output projection (a weight edit:
    it is saved with the model and needs no prompt or hook at run time)."""
    layers = decoder_layers(model)
    hidden = vec.shape[-1]
    down = _down_proj(layers[layer_idx], hidden)
    dev = down.weight.device
    dtype = getattr(down, "compute_dtype", None) or (down.weight.dtype if down.weight.is_floating_point() else torch.float16)
    key = (id(down), layer_idx)
    if key not in _saved_bias:
        _saved_bias[key] = (down, None if down.bias is None else down.bias.detach().clone())
    base = _saved_bias[key][1]
    b = (alpha * vec).to(dev, dtype)
    if base is not None:
        b = b + base.to(dev, dtype)
    down.bias = torch.nn.Parameter(b, requires_grad=False)


def clear_shifts():
    for (_, _), (down, base) in list(_saved_bias.items()):
        down.bias = None if base is None else torch.nn.Parameter(base, requires_grad=False)
    _saved_bias.clear()


def dev_score(model, tok, dev, system, bs=8):
    """Single-turn check on held-out training pairs: the script runs, every part is closed,
    no warnings, and its overall size is within 15% of the reference script's."""
    convs = [[{"role": "system", "content": system}, {"role": "user", "content": first_turn(p["prompt"])}] for p in dev]
    replies = generate(model, tok, convs, bs=bs, max_new=900, desc="dev")
    good = 0
    for p, r in zip(dev, replies):
        res = run_bob(extract_script(r))
        ref = summarize(run_bob(p["script"]))
        if not res.get("ok") or res.get("warnings"):
            continue
        s = summarize(res)
        if s is None or not s["watertight"]:
            continue
        if all(abs(a - b) <= 0.15 * max(b, 1e-6) for a, b in zip(s["extent"], ref["extent"])):
            good += 1
    return good


def sweep_shift(model, tok, shift, dev, fractions=(0.25, 0.33, 0.5, 0.67), alphas=(1.0, 2.0), bs=8):
    n = len(decoder_layers(model))
    clear_shifts()
    base = dev_score(model, tok, dev, SHORT_SYSTEM, bs)
    print(f"no edit: {base}/{len(dev)}")
    best = (base, None, 0.0)
    for f in fractions:
        L = int(round(f * (n - 1)))
        for a in alphas:
            write_shift(model, L, shift[L], a)
            s = dev_score(model, tok, dev, SHORT_SYSTEM, bs)
            print(f"layer {L} alpha {a}: {s}/{len(dev)}")
            if s > best[0]:
                best = (s, L, a)
            clear_shifts()
    print("best:", best)
    return best


# ---------------------------------------------------------------- LoRA

def build_train_examples(tok, path, max_len=2048):
    eot = end_of_turn(tok)
    exs, skipped = [], 0
    for line in open(path):
        r = json.loads(line)
        msgs = [{"role": "system", "content": SHORT_SYSTEM}] + r["messages"]
        prefix = render(tok, msgs[:-1], gen=True)
        target = msgs[-1]["content"] + eot
        p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
        t_ids = tok(target, add_special_tokens=False)["input_ids"]
        ids = p_ids + t_ids
        if len(ids) > max_len:
            skipped += 1
            continue
        exs.append(dict(input_ids=ids, labels=[-100] * len(p_ids) + t_ids))  # learn the last reply only
    print(f"{len(exs)} training examples ({skipped} too long)")
    return exs


def train_lora(model, tok, cfg, train_path, out_dir, epochs=2, lr=2e-4, r=16, accum=8, limit=None):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments

    clear_shifts()
    exs = build_train_examples(tok, train_path)[:limit]
    exs.sort(key=lambda e: len(e["input_ids"]))  # similar lengths together; Trainer still shuffles batches
    if cfg["quant4"]:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    lcfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules="all-linear")
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    def collate(batch):
        m = max(len(b["input_ids"]) for b in batch)
        pad = tok.pad_token_id
        ids = torch.tensor([[pad] * (m - len(b["input_ids"])) + b["input_ids"] for b in batch])
        lab = torch.tensor([[-100] * (m - len(b["labels"])) + b["labels"] for b in batch])
        att = torch.tensor([[0] * (m - len(b["input_ids"])) + [1] * len(b["input_ids"]) for b in batch])
        return dict(input_ids=ids, labels=lab, attention_mask=att)

    cuda = torch.cuda.is_available()
    bf16 = cuda and cfg["dtype"] == torch.bfloat16
    fp16 = cuda and cfg["dtype"] == torch.float16
    args = TrainingArguments(
        output_dir=os.path.join(out_dir, "ckpt"), per_device_train_batch_size=1,
        gradient_accumulation_steps=accum, num_train_epochs=epochs, learning_rate=lr,
        lr_scheduler_type="cosine", warmup_steps=max(1, int(0.05 * epochs * len(exs) / accum)), logging_steps=10, save_strategy="no",
        bf16=bf16, fp16=fp16, optim="paged_adamw_8bit" if cfg["quant4"] else "adamw_torch", gradient_checkpointing=True,
        report_to="none", remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=exs, data_collator=collate)
    t0 = time.time()
    trainer.train()
    print(f"trained in {(time.time() - t0) / 60:.0f} min")
    model.save_pretrained(os.path.join(out_dir, "bob-lora"))
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    gc.collect()
    torch.cuda.empty_cache()
    return model


def load_lora(model, out_dir):
    """Pick the trained adapter back up after Colab drops the session."""
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, os.path.join(out_dir, "bob-lora"))
    model.eval()
    return model


def plot(rows, out_dir):
    import matplotlib.pyplot as plt
    labels = [r["label"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = range(len(rows))
    ax.bar([i - 0.2 for i in x], [r["pass1"] for r in rows], 0.4, label="first try")
    ax.bar([i + 0.2 for i in x], [r["pass2"] for r in rows], 0.4, label="after one repair")
    ax.set_xticks(list(x), labels)
    ax.set_ylabel(f"tasks passed (of {rows[0]['n']})")
    ax.set_title("Bob eval: small model arms vs Opus")
    ax.legend(frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "bob_eval.png"), dpi=150)
    return fig
