"""Screen public metadata for the three options. Only cache outside the checkout."""
import argparse
import hashlib
import html
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

CATEGORIES = (
    "cs.CL cs.AI cs.LG cs.HC cs.SE cs.MA cs.RO cs.CY cs.IR cs.NE stat.ML "
    "cs.DC cs.CR cs.GT cs.SI cs.CV cs.DB cs.LO econ.TH q-bio.NC"
).split()
QUERIES = Path(__file__).with_name("queries.txt").read_text().splitlines()

# A match only puts an article on a candidate list.
PATTERNS = {
    "review": (
        r"introspect|metacogni|self[ -](?:assess|predict|monitor|know|awar|evaluat|regulat)"
        r"|own (?:ability|capabil|failure|weak|error)|estimat.{0,15}capabil|expert drift|delegat"
        r"|deferral|defer (?:under|to)|learn.{0,6}to defer|selective predict|(?:fail|outcome"
        r"|risk).{0,30}(?:probe|predict|rout)|(?:LLM|agent|model|reason).{0,35}(?:confidence"
        r"|calibrat|abstain|abstention|know when|know their|impair)|peer check"
        r"|value.of.information"
    ),
    "receipt": (
        r"retry|idempoten|transaction|partial execution|state.valid|state.verif"
        r"|agent.{0,24}(?:recover|commit|interrupt|fault|replan)|tool.{0,25}(?:fail|error"
        r"|recover|fault|timeout)|action.{0,15}(?:verif|ownership|attribution)|belief revi|stale"
        r"|revoc|revok|handoff|latent (?:action|plan|commit)|(?:KV|prefix|suffix).{0,15}(?:shar"
        r"|cache|reus|patch)|(?:abandon|cancel|persist|premature).{0,25}(?:plan|goal|intent"
        r"|commit)|sense of agency|update failure"
    ),
    "echo": (
        r"double.count|launder|source.{0,21}(?:depend|correlat|monitor|trust|provenance|reliab"
        r"|confus|credib|echo)|evidence.{0,27}(?:echo|depend|integrat|aggregat|fusion|duplicat"
        r"|provenance|redundan|correlat)|information.{0,16}(?:cascade|acqui|cost|purchas)"
        r"|value.of.information|information.seek|self.prefer|echo(?:es|spec| chamber)"
        r"|correlated (?:signal|error|failure|evidence)|false consensus|consensus.{0,15}bias"
        r"|opinion (?:pool|aggregat)|trust appropriat|agency matching|repeated evidence"
        r"|advice.taking|ask.{0,10}decide|efference|reafferen|corollary discharge|private signal"
        r"|self.recogn|cop(?:y|ies).{0,26}source|return.*(evidence|signal)|hidden (?:action"
        r"|signal)|privileged access|action ownership|unspoken|source (?:track|attribution)"
        r"|self.attribution"
    ),
}


def get(url, path, pause):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=55) as response:
            data = response.read()
        path.write_bytes(data)
        time.sleep(pause)
    return path.read_text()


def month(root, category, number):
    papers = {}
    offset, total = 0, None
    while total is None or offset < total:
        url = f"https://arxiv.org/list/{category}/2026-{number}?skip={offset}&show=2000"
        page = get(url, root / "months" / f"{category}-{number}-{offset}", 3.1)
        total = int(re.search(r"Total of ([\d,]+) entries", page)[1].replace(",", ""))
        pairs = re.findall(
            r'href\s*=\s*"/abs/(\d+\.\d+)".*?Title:</span>\s*(.*?)\s*</div>', page, re.S
        )
        for paper_id, title in pairs:
            papers[paper_id] = html.unescape(" ".join(title.split()))
        offset += 2000
    if len(papers) != total:
        raise ValueError((category, number, len(papers), total))
    return papers


def index(root):
    out = {}
    for query in QUERIES:
        path = root / "hf" / (query.replace(" ", "_") + ".json")
        if not path.exists():
            params = urllib.parse.urlencode({"q": query, "limit": 100})
            url = "https://huggingface.co/api/papers/search?" + params
            rows = json.loads(get(url, path.with_suffix(".raw"), 1.5))
            data = {
                r["paper"]["id"]: [r["paper"][k] for k in ("title", "summary", "publishedAt")]
                for r in rows
            }
            path.write_text(json.dumps(data))
        for paper_id, values in json.loads(path.read_text()).items():
            out[paper_id] = " ".join(values[:2])
    return out


def report(root):
    titles = {}
    for category in CATEGORIES:
        tables = [month(root, category, m) for m in ("10", "11", "12")]
        print(category, *map(len, tables), sep="\t")
        for table in tables:
            titles.update(table)

    for source, data in [("arxiv", titles), ("hf", index(root))]:
        print(source, len(data), sep="\t")
        for topic, regex in PATTERNS.items():
            hits = sorted((k for k, v in data.items() if re.search(regex, v, re.I)), reverse=True)
            payload = "".join(k + "\n" for k in hits).encode()
            print(source, topic, len(hits), hashlib.sha256(payload).hexdigest(), sep="\t")
            (root / f"{source}-{topic}.ids").write_bytes(payload)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("cache", type=Path)
    root = arg.parse_args().cache.resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[5]):
        raise ValueError("Use an external cache directory")
    report(root)
