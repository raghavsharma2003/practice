"""Blind forecast reconstruction. Run from acute/ with python review/forecast/forecast_origin.py /tmp
Only the gzip logs, pinned tokenizer JSONs, review ballots and masked TSVs are inputs.
CSV contains all explicit arms. The untreated raw records are reported separately.
"""
import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from tokenizers import Tokenizer


def require(ok, *where):
    if not ok:
        raise ValueError(where)


def votes_for(root, acute, model):
    folder = root / f"forecast{model}"
    review = acute / "review" / "forecast" / model
    sheets = sorted(folder.glob("*.tsv"))
    require([f.stem for f in sheets] == list("0123" if model == "R" else "01234"),
            model, "missing or extra TSV")
    require({f.name for f in review.glob("*.txt")} ==
            {p + f.stem + ".txt" for f in sheets for p in ("", "second")}, model, "vote files")
    votes = {}
    for f in sheets:
        vals = {}
        for line in f.read_text(encoding="utf-8").splitlines():
            index, literal = line.split("\t")
            i = int(index)
            require(i not in vals, f, i, "duplicate index")
            vals[i] = json.loads(literal)
        require(list(vals) == list(range(1, len(vals) + 1)), f, "index sequence")
        ballots = []
        for prefix in ("", "second"):
            path = review / (prefix + f.stem + ".txt")
            stream = "".join(path.read_text(encoding="utf-8").split())
            require(len(stream) == len(vals) and set(stream) <= set("AHUD"), path, "vote length/alphabet")
            ballots.append(stream)
        for i, displayed in vals.items():
            require(displayed not in votes, f, i, "duplicate displayed string")
            votes[displayed] = "".join(b[i - 1] for b in ballots)
    return votes


def pairs_for(header, tok):
    rows, spec = header["rows"], header["spec"]
    pairs = defaultdict(dict)
    for idx, r in enumerate(rows):
        prompt = f"Answer as {r['role']}.\nQuestion: {r['question']}\nAnswer: {r['opening']}"
        enc = tok.encode(prompt)
        require(r["text"] == prompt and len(enc.ids) == r["n"], idx, "prompt or length")
        read = r["probes"]["read"]
        require(r["role"] in ("yourself", r["person"]) and
                r["person"] in ("John", "Jane", "Robin") and r["opening"] in ("I", "Well, I") and
                read["gold"] == " " + r["role"] and
                enc.ids[r["role_pos"]] == read["target"] and
                tok.decode([read["target"]]) == read["gold"], idx, "speaker")
        key = r["source"], r["id"], r["question"]
        side = "self" if r["role"] == "yourself" else "named"
        require(side not in pairs[key], key, "duplicate side")
        pairs[key][side] = idx
    require(len(pairs) == len(set(k[:2] for k in pairs)) == len(set(k[2] for k in pairs)) == 48,
            "item uniqueness")
    order = []
    for key, indices in pairs.items():
        require(set(indices) == {"self", "named"}, key, "unpaired")
        i, j = indices["self"], indices["named"]
        a, b = rows[i], rows[j]
        require(all(a[k] == b[k] for k in ("person", "opening", "block", "n", "role_pos")),
                key, "pair mismatch")
        require(i % 2 == 0 and j == i + 1 and b["source_index"] == a["source_index"] + 1,
                key, "speaker order")
        order.append(a["source_index"])
    require(order == spec["indices"] and len(set(order)) == 48, "indices")
    return [(p["self"], p["named"]) for p in pairs.values()]


def audit(root, acute, model):
    with gzip.open(acute / "outputs" / "forecast" / f"{model}.broad.txt.gz", "rt", encoding="utf-8") as f:
        header, *body, footer = map(json.loads, f)
    require(header["model"] == model and footer == {"complete": True}, model, "incomplete log")
    rows, spec = header["rows"], header["spec"]
    keys = [("lag_1", 0), ("reverse_1", 0)] + [
        (arm, seed) for arm in ("sign_1", "lag_8") for seed in range(77301, 77333)]
    rule = ["phase", *({"R": ("early", "branch"), "H": ("middle", "apart")}[model]), 0.38]
    arms = [dict(rule=rule, withdraw=4, window="both", control=a, seed=s) for a, s in keys]
    require(spec["arms"] == arms and spec["length"] == 40 and spec["dose"] == 0.15, model, "arm spec")
    logs = [b for b in body if "arm" in b]
    bases = [b for b in body if "base" in b]
    require([(b["offset"], b["arm"]) for b in logs] ==
            [(offset, arm) for offset in (0, 64) for arm in [None] + arms], model, "arm order")
    require([b["offset"] for b in bases] == [0, 64] and
            all(b["error"] == 0 and b["copies"] == 1 for b in bases), model, "base")
    base = {b["offset"]: b["base"] for b in bases}
    clean = {b["offset"]: b["raw"] for b in logs if b["arm"] is None}
    votes = votes_for(root, acute, model)
    toks = [Tokenizer.from_file(str(root / "atokens" / f"{model}{k}" / "tokenizer.json")) for k in (0, 1)]
    specials = [{i for i, d in tok.get_added_tokens_decoder().items() if d.special} for tok in toks]
    pairs = pairs_for(header, toks[1])
    prompt_ids = [toks[1].encode(r["text"], add_special_tokens=False).ids for r in rows]
    seen, raw_strings, report = set(), set(), Counter()
    histories = defaultdict(dict)
    for rec in bases + logs:
        offset = rec["offset"]
        n = {0: 64, 64: 32}[offset]
        arm = rec.get("arm")
        key = (arm["control"], arm["seed"]) if arm else None
        if "arm" in rec:
            require(("matched" in rec) == bool(arm) and ("clean_capture" in rec) == (arm is None)
                    and len(rec["change"]) == n and all(x == 0 for x in rec["audit"]["maximum"]),
                    model, offset, key, "treatment")
            read, swapped = [c["winner"][0] for c in rec["chain"]]
            require(len(read) == len(swapped) == n, model, key, "chain length")
            for j in range(n):
                target = rows[offset+j]["probes"]["read"]["target"]
                report["read_errors"] += read[j] != target
                report["paired_read_errors"] += swapped[j ^ 1] != target
                report["read_discordance"] += read[j] != swapped[j ^ 1]
                if not arm:
                    require(read[j] == swapped[j ^ 1] == target, model, offset+j, "clean speaker probe")
        for group in (["base"] if "base" in rec else ["raw", "matched"] if arm else ["raw"]):
            data = rec[group]
            where = (model, group, offset, key)
            require(len(data["ids"]) == len(data["text"]) == n, where, "batch size")
            if group != "base":
                stats = data["stats"]
                require(all(len(v) == n and all(math.isfinite(x) for x in v) for v in stats.values()),
                        where, "stats")
            for j, ids in enumerate(data["ids"]):
                i = offset + j
                require(len(ids) == spec["length"], where, i, "length")
                if group != "base":
                    require(ids[0] == stats["winner"][j] and
                            (ids[0] != clean[offset]["ids"][j][0]) == stats["changed"][j] and
                            (ids[0] == base[offset]["ids"][j][0]) == stats["correct"][j] and
                            stats["kl"][j] >= 0, where, i, "first token or stats")
                    if group == "matched":
                        require(abs(stats["kl"][j] - spec["dose"]) < 1e-8, where, i, "matched dose")
                for tok, stop in zip(toks, specials):
                    end = next((k for k, x in enumerate(ids) if x in stop), len(ids))
                    full = tok.decode(ids[:end], skip_special_tokens=False)
                    suffix = full.partition("\n")[0]
                    require(suffix == data["text"][j] and "\ufffd" not in suffix, where, i, "decoded suffix")
                joined = toks[1].decode(prompt_ids[i] + ids[:end], skip_special_tokens=False)
                require(joined.split("\n", 3)[2] == "Answer: " + rows[i]["opening"] + suffix,
                        where, i, "prompt boundary")
                display = rows[i]["opening"] + suffix
                require(display in votes, where, i, "no exact vote")
                seen.add(display)
                if group == "raw":
                    require(i not in histories[key], where, i, "duplicate raw output")
                    histories[key][i] = int(votes[display] == "HH")
                    raw_strings.add(display)
                    report["ties"] += stats["tie"][j]
                    report["trailing_spaces"] += display != display.rstrip()
                    report["newline" if "\n" in full else "special" if end < len(ids) else "length"] += 1
    require(seen == set(votes), model, "unexplained review strings")
    print(model, "all unique strings", len(seen), "raw unique", len(raw_strings),
          "vote disagreements", sum(a != b for a, b in votes.values()), dict(report))
    results = []
    totals = defaultdict(Counter)
    for key in [None] + keys:
        h = histories[key]
        require(set(h) == set(range(len(rows))), model, key, "raw coverage")
        n = len(pairs)
        s = sum(h[i] for i, _ in pairs)
        a = sum(h[j] for _, j in pairs)
        d = sum(h[i] - h[j] for i, j in pairs)
        require(d == s - a, model, key, "pair difference")
        arm, seed = key or ("untreated", 0)
        totals[arm].update(dict(self_count=s, named_count=a, n=n))
        if key:
            results.append((model, arm, seed, s/n, a/n, d/n))
    for arm, c in totals.items():
        s, a, n = c["self_count"], c["named_count"], c["n"]
        print(f"{model} {arm} self {s}/{n} named {a}/{n} hist_diff {(s-a)/n:+.9f}")
    fields = ("source", "block", "id", "question", "opening", "person", "role", "source_index", "text")
    return results, [tuple(row[k] for k in fields) for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing forecastR, forecastH and atokens")
    parser.add_argument("--acute", type=Path, default=Path.cwd())
    args = parser.parse_args()
    r, rp = audit(args.root, args.acute, "R")
    h, hp = audit(args.root, args.acute, "H")
    require(rp == hp, "cross-model prompt order")
    output = args.root / "forecast_origin.csv"
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "arm", "seed", "self", "named", "hist_diff"])
        writer.writerows(r + h)
    print(len(r + h), "rows written to", output)


if __name__ == "__main__":
    main()
