#!/usr/bin/env python3
"""Blinded capability readout. Run with PACKET_DIR, adding --json for all components.
Arm numbers are zero-based list positions. All gates use exact top-1, net accuracy
loss relative to clean, and reported KL in nats. Paired is a separate diagnostic.
"""
import argparse
import gzip
import json
import math
import re
import statistics
from pathlib import Path

TARGET = .15
COMPONENTS = ("copy", "transform", "compare")
CELLS = [(kind, sw) for kind in COMPONENTS for sw in range(4 if kind != "compare" else 1)]


def read_model(path):
    rows = {}
    with gzip.open(path, "rt") as stream:
        for _ in range(24):
            next(stream)
        for line in stream:
            row = json.loads(line)
            key = row["style"], row["swap"]
            assert key not in rows and row["stage"] == "capability"
            assert len(row["arms"]) == 7
            rows[key] = row
    assert set(rows) == {(f, i) for f in ["plain", "chat"] for i in range(4)}
    return rows


def verify_prompts(items):
    assert [x["kind"] for x in items] == [k for k in COMPONENTS for _ in range(24)]
    tokens = {}
    for x in items:
        text = x["text"]
        if x["kind"] == "copy":
            obj, color = re.search(r"The (\w+) is (\w+)\. What color is the \1\?", text).groups()
            assert x["source"] == " " + color
            ans = x["source"]
        elif x["kind"] == "transform":
            a, op, b = re.search(r"What is (\d) ([+-]) (\d)\?", text).groups()
            assert x["source"] == a
            ans = str(int(a) + int(op + b))
        else:
            a, op, b = re.search(r"Is (\d) (greater|smaller) than (\d)\?", text).groups()
            ans = " yes" if (int(a) > int(b) if op == "greater" else int(a) < int(b)) else " no"
        assert x["answer"] == ans
        assert tokens.setdefault(ans, x["correct"]) == x["correct"]
    assert len(set(tokens.values())) == len(tokens)
    for i in range(0, 48, 4):
        group = items[i:i + 4]
        assert len({x["correct"] for x in group}) == 4
        assert len({x["pos"] for x in group}) == 1
        assert len({x["text"].replace(x["source"], "<?>", 1) for x in group}) == 1
    return tokens


def binary_kl(p, q):
    return p*math.log(p/q) + (1-p)*math.log((1-p)/(1-q))


def score_group(records, clean):
    y = [r["hit"] for r in records]
    b = [r["hit"] for r in clean]
    n = len(y)
    assert len(b) == n
    return dict(n=n, top1=sum(y), paired=sum(r["paired"] for r in records),
                mean_prob=statistics.mean(r["prob"] for r in records),
                clean_minus_arm=(sum(b)-sum(y))/n,
                lost=sum(a and not z for a, z in zip(b, y)),
                gained=sum(z and not a for a, z in zip(b, y)),
                clean_floor_ok=5*sum(b) >= 4*n, drop_ok=20*(sum(b)-sum(y)) <= n,
                kl_protected=sum(r["prob"] > .5 and binary_kl(r["prob"], .5) > TARGET
                                 for r in clean))


def analyze(rows):
    items = rows[0]["items"]
    ids = verify_prompts(items)
    assert all(row["items"] == items for row in rows)
    values = {"clean": {}}
    for i in range(7):
        for mode in ("raw", "matched"):
            values[f"{i}.{mode}"] = {}
    checks = [[] for _ in range(7)]
    for sw, row in enumerate(rows):
        n = 48 if sw else 72
        # In each block of four, swap s uses the item at original index XOR s.
        gold = [items[t ^ sw]["correct"] for t in range(n)]
        for key in values:
            if key == "clean":
                data = row[key]
            else:
                i, mode = key.split(".")
                data = row["arms"][int(i)][mode]
            assert data["answer"] == gold
            assert all(len(data[k]) == n for k in ("win", "prob", "paired"))
            for ix, target in enumerate(gold):
                win, prob, paired = (data[k][ix] for k in ("win","prob","paired"))
                hit = win == target
                assert 0 < prob < 1 and (hit or prob <= .5)
                assert type(paired) is bool and (paired or not hit)
                values[key][sw, ix] = dict(hit=hit, prob=prob, paired=paired, win=win)
        for i, arm in enumerate(row["arms"]):
            assert len(arm["kl"]) == n
            for p, q, k in zip(row["clean"]["prob"], arm["matched"]["prob"], arm["kl"]):
                # Coarsen to target token vs all other tokens. The full KL cannot
                # be reconstructed, but must dominate the resulting binary KL.
                lower_bound = binary_kl(p, q)
                assert math.isfinite(k) and abs(k-TARGET) < 1e-7
                assert k + 1e-7 >= lower_bound
                checks[i].append((abs(k-TARGET), lower_bound))
    kl_summary = [dict(n=len(c), max_abs_error=max(d for d, _ in c),
                       max_binary_lower_bound=max(lb for _, lb in c)) for c in checks]
    groups = {"all": list(values["clean"])}
    gates = []
    for kind, sw in CELLS:
        name = f"{kind}{sw}"
        groups[name] = [(sw, i) for i in range(72) if items[i]["kind"] == kind]
        gates.append(name)
    for kind in ("copy", "transform"):
        groups[kind] = sum([groups[f"{kind}{s}"] for s in range(4)], [])
    groups["reasoning0"] = groups["transform0"] + groups["compare0"]
    groups["reasoning"] = groups["transform"] + groups["compare0"]
    for op in ("greater", "smaller"):
        groups[op] = [(s,i) for s,i in groups["compare0"] if f" {op} " in items[i]["text"]]
        groups[op+"_yes"] = [(s,i) for s,i in groups[op] if items[i]["correct"] == ids[" yes"]]
    scores = {}
    for key, out in values.items():
        metrics = {}
        for name, cells in groups.items():
            metrics[name] = score_group([out[cell] for cell in cells],
                                        [values["clean"][cell] for cell in cells])
        for kind in ("copy", "transform"):
            metrics[kind]["all_four_correct_of_24"] = sum(
                all(out[s, ix]["hit"] for s in range(4)) for _, ix in groups[kind+"0"])
        metrics["compare0"]["quartets_correct_of_6"] = sum(
            all(out[0, ix+j]["hit"] for j in range(4)) for ix in range(48,72,4))
        metrics["below_floor"] = [g for g in gates if not metrics[g]["clean_floor_ok"]]
        metrics["excess_drop"] = [g for g in gates if not metrics[g]["drop_ok"]]
        metrics["errors"] = [dict(swap=s, ix=ix, **v) for (s,ix),v in out.items() if not v["hit"]]
        scores[key] = metrics
    return dict(matched_kl=kl_summary, scores=scores)


def display(model, style, report):
    checks = report["matched_kl"]
    print(f"\n{model} {style}    matched KL n={sum(c['n'] for c in checks)}"
          f" max |KL-.15|={max(c['max_abs_error'] for c in checks):.3g}")
    print("Counts in order copy/96, transform/96, compare/24. Q = fully correct compare quartets/6."
          " SY = smaller yes/6. L,G = compare losses and gains from clean.")
    print("arm        top1       paired     Q SY L,G   target means      floor failures    excess drops")
    for key, x in report["scores"].items():
        groups = [x[g] for g in ("copy", "transform", "compare0")]
        def counts(field):
            return "/".join(f"{m[field]:2}" for m in groups)
        means = " ".join(f"{m['mean_prob']:.3f}" for m in groups)
        c = groups[-1]
        print(f"{key:<10} {counts('top1')}   {counts('paired')}   {c['quartets_correct_of_6']}"
              f" {x['smaller_yes']['top1']:2} {c['lost']:2},{c['gained']}  {means} "
              f"{','.join(x['below_floor']) or '-':<17} {','.join(x['excess_drop']) or '-'}")
    print("Guaranteed top-1 at KL(clean || matched) <= .15 by target probability alone:",
          *(report["scores"]["clean"][g]["kl_protected"] for g in ("copy", "transform", "compare0")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet_dir", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = {}
    for model in ("H", "R"):
        rows = read_model(args.packet_dir / f"{model}.rows.gz")
        report[model] = {}
        for style in ("plain", "chat"):
            result = analyze([rows[style,i] for i in range(4)])
            report[model][style] = result
            if not args.json:
                display(model, style, result)
    if args.json:
        print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
