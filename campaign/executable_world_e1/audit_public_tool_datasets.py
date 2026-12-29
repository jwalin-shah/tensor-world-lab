#!/usr/bin/env python3
"""Part 1: Live Provenance, License, Split & Sample Audit of Public Entity/Intent/Schema/Tool Datasets."""
import json
import time
from pathlib import Path
from huggingface_hub import HfApi

OUT_PATH = Path("/Users/jwalinshah/projects/tensor-world-lab/campaign/executable_world_e1/public_tool_datasets_audit.json")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

CANDIDATES = [
    ("Few-NERD", "DFKI-SLT/few-nerd", "supervised"),
    ("CrossNER", "DFKI-SLT/cross_ner", None),
    ("BANKING77", "mteb/banking77", None),
    ("CLINC150", "clinc/clinc_oos", "plus"),
    ("Schema-Guided Dialogue (SGD)", "google-research-datasets/schema_guided_dialogue", None),
    ("ToolACE", "Team-ACE/ToolACE", None),
    ("BFCL", "gorilla-llm/Berkeley-Function-Calling-Leaderboard", None),
    ("API-Bank", "liminghao1630/API-Bank", None),
    ("xLAM-Function-Calling-60k", "Salesforce/xlam-function-calling-60k", None),
    ("Glaive-Function-Calling-v2", "glaiveai/glaive-function-calling-v2", None),
]


def main():
    api = HfApi()
    rows = []
    for label, repo, cfg in CANDIDATES:
        rec = {"name": label, "repo": repo, "config": cfg, "accessible": False, "gated": None, "license": "unknown", "sha": "unknown"}
        try:
            info = api.dataset_info(repo)
            rec["accessible"] = True
            rec["gated"] = bool(getattr(info, "gated", False))
            rec["sha"] = info.sha or "unknown"
            card = getattr(info, "card_data", None)
            if card and getattr(card, "license", None):
                rec["license"] = str(card.license)
            rec["downloads"] = getattr(info, "downloads", 0)
        except Exception as e:
            rec["error"] = str(e)[:120]
        rows.append(rec)
        print(f"  {label:30s} | ok={str(rec['accessible']):5s} gated={str(rec['gated']):5s} | lic={rec['license']:18s} | {repo}", flush=True)
    OUT_PATH.write_text(json.dumps({"audited_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "datasets": rows}, indent=2))
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
