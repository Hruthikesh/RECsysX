"""Refresh the standalone demo with predictions from local trained artifacts."""
import argparse
import json
from pathlib import Path

from recsysx.config import load_config
from recsysx.data import RecData
from recsysx.pipeline import RecommendationPipeline


def snapshot(data, pipe, users):
    profiles = []
    for u in users:
        if u not in data.eval_users("test"):
            raise ValueError(f"{u} is not a test user")
        candidates, _ = pipe.index.search(pipe.U[[u]], pipe.n_candidates, data.history, [u])
        ranked = pipe.recommend(u, k=pipe.n_candidates, diversify=False).items
        final = pipe.recommend(u, k=10).items
        retrieved = [int(i) for i in candidates[0] if i >= 0]
        if len(final) != 10 or set(retrieved) != set(ranked) or not set(final) <= set(ranked):
            raise ValueError("Inconsistent candidate pool or insufficient unseen items")
        movies = []
        for i in dict.fromkeys(retrieved[:10] + ranked[:10] + final):
            item = data.items.iloc[i]
            movies.append(dict(title=item.title, genres=item.genres, hit=bool(data.targets[u, i]),
                               ranks=[retrieved.index(i)+1, ranked.index(i)+1,
                                      final.index(i)+1 if i in final else None]))
        profiles.append(dict(user=u, group=data.group[u], positives=int(data.targets[u].nnz),
                             history=int(data.history[u].nnz), movies=movies))
    return profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", nargs="+", type=int, default=[1896, 663, 3])
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    cfg = load_config(overrides=args.set)
    data = RecData.load(cfg)
    pipe = RecommendationPipeline.from_artifacts(cfg, data)
    if (pipe.retriever_key, pipe.n_candidates, pipe.mmr_lambda) != ("hybrid", 200, 0.9):
        parser.error("Demo captions require hybrid retrieval, N=200 and MMR lambda=0.9")
    profiles = snapshot(data, pipe, args.users)
    path = Path(__file__).resolve().parents[1] / "demo.html"
    start, rest = path.read_text(encoding="utf-8").split("/* DATA */")
    _, end = rest.split("/* END */")
    payload = json.dumps(profiles, indent=2).replace("<", "\\u003c")
    path.write_text(start + "/* DATA */" + payload + "/* END */" + end, encoding="utf-8")


if __name__ == "__main__":
    main()
