"""Check the static replay against the published examples without loading checkpoints."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_demo_replay():
    html = (ROOT / "demo.html").read_text(encoding="utf-8")
    profiles = json.loads(html.split("/* DATA */")[1].split("/* END */")[0])
    examples = (ROOT / "results/tables/recommendation_examples.md").read_text(encoding="utf-8")
    assert {p["group"] for p in profiles} == {"warm", "sparse", "cold"}
    for profile in profiles:
        case = examples.split(f"user_idx {profile['user']} (")[1].split("## ")[0]
        for stage in range(3):
            top = sorted((m for m in profile["movies"] if (m["ranks"][stage] or 999) <= 10),
                         key=lambda m: m["ranks"][stage])
            assert [m["ranks"][stage] for m in top] == list(range(1, 11))
            if stage == 2:
                final = case.split("**Final pipeline**")[1]
                for rank, movie in enumerate(top, 1):
                    line = f"{rank}. {movie['title']} — {movie['genres']}"
                    assert line + (" **(hit)**" if movie["hit"] else "") in final.splitlines()
