"""Shared helpers: loading data and models, chat formatting, answer parsing."""
import json
import math
import re


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows, path):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ------------------------------------------------------------------ model

def load_model(name, dtype="bfloat16"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    torch_dtype = getattr(torch, dtype)
    try:  # newer transformers use `dtype`, older ones `torch_dtype`
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch_dtype, device_map="auto")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch_dtype, device_map="auto")
    model.eval()
    return tok, model


def chat_prompt(tok, problem_text, enable_thinking=True):
    """Wrap a problem in the model's chat template, ending where the assistant starts writing.
    `enable_thinking` is understood by Qwen3-style templates and ignored by others."""
    messages = [{"role": "user", "content": problem_text}]
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=enable_thinking)
    return problem_text + "\n"  # base models without a chat template


def answer_now_prompt(tok, problem_text):
    """The Phase 1 prompt followed by the template's own empty thinking block and "\\boxed{", so the
    model's very next token is its answer (no reasoning). The Phase 1 prompt is a prefix of it, so
    activations up to prompt_end are the ones Phase 1 saved."""
    think = chat_prompt(tok, problem_text, enable_thinking=True)
    full = chat_prompt(tok, problem_text, enable_thinking=False) + "\\boxed{"
    if not full.startswith(think):
        raise ValueError("this chat template's no-thinking prompt does not extend its thinking prompt")
    return full


def yes_no_ids(tok):
    """Single-token ids for yes/Yes and no/No; the instant-answer score is
    logsumexp(logp[yes]) - logsumexp(logp[no])."""
    def ids(words):
        enc = [tok.encode(w, add_special_tokens=False) for w in words]
        return sorted({e[0] for e in enc if len(e) == 1})
    yes, no = ids(["yes", "Yes"]), ids(["no", "No"])
    if not yes or not no:
        raise ValueError("no single-token yes/no in this tokenizer")
    return yes, no


def char_to_token(offsets, char_idx):
    """Index of the token that contains character `char_idx` (or the last token before it)."""
    best = 0
    for i, (s, e) in enumerate(offsets):
        if s == e:  # special tokens with empty spans
            continue
        if s <= char_idx:
            best = i
        else:
            break
    return best


# ---------------------------------------------------------------- answers

def last_boxed(text):
    """Contents of the last \\boxed{...} in text, handling nested braces."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    start = j
    while j < len(text) and depth:
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
        j += 1
    return text[start:j - 1] if depth == 0 else None


def parse_number(s):
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").strip()
    m = re.search(r"\\frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", s)
    if m:
        try:
            return float(m.group(1)) / float(m.group(2))
        except ZeroDivisionError:
            return None
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None


def is_correct(pred_text, answer, answer_type):
    box = last_boxed(pred_text or "")
    if box is None:
        return None, False
    if answer_type == "bool":
        b = box.lower()
        pred = "yes" if "yes" in b else ("no" if "no" in b else None)
        return pred, pred == answer
    pred = parse_number(box)
    ok = pred is not None and math.isclose(pred, float(answer), rel_tol=1e-3, abs_tol=0.011)
    return pred, ok


def answer_strings(answer, answer_type):
    """Ways the final numeric answer might first be written in a reasoning trace."""
    if answer_type != "float":
        return []
    a = float(answer)
    outs = {f"{a:.2f}", f"{a:.1f}"}
    if abs(a - round(a)) < 1e-9:
        outs.add(str(int(round(a))))
    return sorted(outs, key=len, reverse=True)


def first_mention(text, answer, answer_type):
    """Character index of the first time the answer value appears in `text`, else None."""
    best = None
    for s in answer_strings(answer, answer_type):
        pat = r"(?<![\d.])" + re.escape(s) + r"(?![\d])(?!\.\d)"
        m = re.search(pat, text)
        if m and (best is None or m.start() < best):
            best = m.start()
    return best
