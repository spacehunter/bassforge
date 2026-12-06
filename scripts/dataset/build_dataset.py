"""Build the Bassforge training set from the fetched sources (CPU only).

Usage: python -I scripts/dataset/build_dataset.py [--workers 8] [--repo-data data]
Needs: fetch_fsl10k.py, the WaivOps downloads (see docs/training-plan.md) and render_synth.py first.

Writes (outside git)  $BASSFORGE_DATA/clips/<category>/*.wav, manifest_train.jsonl, rejects.csv
Writes (in git)       data/manifest.csv (every source, kept or rejected, with licence + sha256),
                      data/CREDITS.md (CC-BY attributions), data/dataset_stats.json
"""
import argparse
import csv
import datetime as dt
import json
import os
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bassforge.dataset import DATA, curate, sources  # noqa: E402

OUT = DATA / "clips"


def work(item):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        return curate.process(item, OUT)
    except Exception as e:  # never let one file kill the build
        return {**item, "sha256": curate.sha256(item["path"])}, [], f"error:{type(e).__name__}:{e}"[:120]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--repo-data", default=str(Path(__file__).resolve().parents[2] / "data"))
    a = ap.parse_args()
    repo = Path(a.repo_data)
    repo.mkdir(parents=True, exist_ok=True)

    items = sources.fsl10k() + sources.edm_hse() + sources.syn_se1() + sources.synth()
    # Joe's ear grades: a source graded "bad" is left out. Round-1 synth grades were feedback on
    # generator v1 (since rebuilt and re-rendered), so they don't exclude the new clip with that id.
    bad = set()
    gpath = repo / "grades.csv"
    if gpath.exists():
        bad = {r["source_id"] for r in csv.DictReader(open(gpath))
               if r["grade"] == "bad" and not (r["source_id"].startswith("syn_") and r["round"] == "1")}
    graded_out = [i for i in items if i["source_id"] in bad]
    items = [i for i in items if i["source_id"] not in bad]
    print(Counter(i["source"] for i in items), flush=True)
    if OUT.exists():
        for p in OUT.rglob("*.wav"):
            p.unlink()
    recs, segs, rejects = [], [], Counter()
    with Pool(a.workers) as pool:
        for n, (rec, written, why) in enumerate(pool.imap_unordered(work, items, chunksize=4)):
            rec["status"] = "kept" if written else f"rejected:{why}"
            rec["segments"] = len(written)
            rec["caption_example"] = written[0]["caption"] if written else ""
            recs.append(rec)
            segs += written
            if why:
                rejects[why.split(":")[0] if why.startswith("error") else why] += 1
            if n % 200 == 0:
                print(f"{n}/{len(items)} kept_segments={len(segs)}", flush=True)

    for i in graded_out:
        recs.append({**i, "sha256": curate.sha256(i["path"]), "status": "rejected:graded_bad_by_ear",
                     "segments": 0, "caption_example": ""})
        rejects["graded_bad_by_ear"] += 1
    recs.sort(key=lambda r: (r["source"], r["source_id"]))
    segs.sort(key=lambda s: (s["category"], s["id"]))
    with open(DATA / "manifest_train.jsonl", "w") as f:
        for s in segs:
            f.write(json.dumps(s) + "\n")

    cols = ["source_id", "status", "category", "source", "source_url", "author", "licence", "licence_url",
            "via", "date_fetched", "sha256", "duration_s", "orig_sample_rate", "original_bpm", "train_bpm",
            "key", "segments", "caption_example"]
    with open(repo / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in recs:
            fetched = dt.date.fromtimestamp(Path(r["path"]).stat().st_mtime).isoformat()
            if r["source"] == "bassforge_synth":
                fetched = dt.date.today().isoformat()
            w.writerow([r["source_id"], r["status"], r.get("category") or r.get("text_cat"), r["source"], r["url"],
                        r["author"], r["licence"], r["licence_url"], r["via"], fetched, r.get("sha256", ""),
                        r.get("orig_seconds", ""), r.get("orig_sr", ""), r.get("bpm") or "", r.get("out_bpm", ""),
                        r.get("key") or "", r["segments"], r["caption_example"]])

    kept = [r for r in recs if r["status"] == "kept"]
    by = [r for r in kept if r["licence"].startswith("CC-BY")]
    authors = defaultdict(list)
    for r in by:
        authors[(r["author"], r["licence"], r["via"])].append(r["url"])
    with open(repo / "CREDITS.md", "w") as f:
        f.write("# Training-data credits (CC-BY)\n\nThe Bassforge LoRA was trained on these CC-BY works "
                "(plus CC0 works and Bassforge's own procedural clips, listed in `manifest.csv`). "
                "No audio from them ships in this repo.\n\n")
        for (author, lic, via), urls in sorted(authors.items(), key=lambda kv: kv[0][0].lower()):
            if "zenodo" in via and len(urls) > 5:
                f.write(f"- **{author}**, {len(urls)} clips from {via}, {lic}\n")
            else:
                f.write(f"- **{author}** ({lic}): " + ", ".join(urls) + "\n")
        f.write("\nLoops were selected from the Freesound Loop Dataset, A. Ramires et al., "
                "https://zenodo.org/records/3967852 (CC-BY 4.0).\n")

    stats = {"built": dt.datetime.now().isoformat(timespec="seconds"), "sources_total": len(recs),
             "sources_kept": len(kept), "segments": len(segs),
             "hours": round(sum(s["seconds"] for s in segs) / 3600, 3), "rejects": dict(rejects.most_common()),
             "per_category": {}, "per_licence_sources": dict(Counter(r["licence"] for r in kept)),
             "per_source": dict(Counter(r["source"] for r in kept))}
    for cat in sorted({s["category"] for s in segs}):
        cs = [s for s in segs if s["category"] == cat]
        srcs = {s["source_id"] for s in cs}
        stats["per_category"][cat] = {
            "segments": len(cs), "sources": len(srcs), "minutes": round(sum(s["seconds"] for s in cs) / 60, 1),
            "at_122_bpm": sum(1 for s in cs if s["bpm"] and abs(s["bpm"] - 122) < 0.5),
            "with_key": sum(1 for s in cs if s["key"]),
            "licences": dict(Counter(r["licence"] for r in kept if r["source_id"] in srcs)),
            "synthetic_share": round(sum(1 for s in cs if s["source_id"].startswith("syn_")) / len(cs), 2),
        }
    json.dump(stats, open(repo / "dataset_stats.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
