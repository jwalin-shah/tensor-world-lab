#!/usr/bin/env python3
"""Prepare Decision Engine & Zero-Shot Tool-Routing Datasets (Pure CPU, $0 extra GPU cost).

Builds:
  1. `clinc150`:  CLINC150 (150 in-scope intents + explicit out-of-scope 'oos' abstention!)
  2. `banking77`: BANKING77 (77 fine-grained intents)
  3. `lifeops_tools`: 32 rich tool/agent schemas strictly split into:
       - 24 SEEN tools (train / dev / seen_eval)
       - 8 COMPLETELY UNSEEN tools (zero-shot unseen-tool eval from tool descriptions!)
       - Explicit OOS / unavailable-tool / ambiguous-clarification examples.
"""
import json
import random
import time
from pathlib import Path

OUT_DIR = Path("/mnt/scratch/decision_engine_data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 24 SEEN LifeOps / Lab tools with rich natural-language descriptions
SEEN_TOOLS = [
    ("arxiv_search", "Search academic preprints and papers on arXiv by topic, author, or paper ID.", [
        "Find the latest papers on {topic}", "Search arXiv for {topic} preprints", "Retrieve research papers about {topic}", "Look up recent literature on {topic}"
    ]),
    ("github_pr_review", "Inspect GitHub pull requests, git diffs, commits, and code review comments.", [
        "Review the latest pull request in {repo}", "Check git commit diff for {repo}", "Inspect open PRs on {repo}", "Audit code changes in {repo}"
    ]),
    ("sql_query_db", "Run read-only SQL queries against PostgreSQL tables to fetch structured records.", [
        "Query the database for {entity}", "Run a SQL select on {entity} records", "Fetch rows from postgres table {entity}", "Count active entries in {entity} table"
    ]),
    ("calendar_schedule", "Check calendar availability, schedule meetings, and inspect upcoming events.", [
        "Schedule a meeting about {topic} tomorrow", "Check my calendar availability for {topic}", "Move the {topic} event to afternoon", "List upcoming meetings on {topic}"
    ]),
    ("email_triage", "Search inbox emails, summarize threads, and draft replies.", [
        "Find emails from {person} about {topic}", "Summarize the email thread on {topic}", "Draft a reply to {person}", "Check unread messages mentioning {topic}"
    ]),
    ("lifeops_task_mgr", "Create, update, prioritize, and track LifeOps projects, checkpoints, and work items.", [
        "Update the LifeOps checkpoint for {topic}", "Create a new work item for {topic}", "Check status of LifeOps project {topic}", "Log progress notes for {topic}"
    ]),
    ("calculator_symbolic", "Compute exact arithmetic, algebra, unit conversions, and mathematical expressions.", [
        "Calculate the exact cost of {num} hours at {rate}", "Compute {num} times {rate} plus tax", "Evaluate the formula for {num} and {rate}", "Convert {num} units accurately"
    ]),
    ("graph_reachability", "Run deterministic graph traversal, shortest path, and dependency cycle checks.", [
        "Check if node {a} reaches node {b} in the dependency graph", "Find the shortest path from {a} to {b}", "Detect circular dependencies between {a} and {b}", "Traverse the call graph from {a}"
    ]),
    ("gpu_cluster_monitor", "Monitor cloud GPU utilization, VRAM usage, power draw, and training job logs.", [
        "Check H200 GPU utilization and VRAM for {topic}", "Inspect live training throughput on {topic}", "Read the latest GPU logs for {topic}", "Check power draw and temperature on {topic}"
    ]),
    ("billing_budget_guard", "Audit cloud credits, hourly burn rate, invoices, and budget teardown caps.", [
        "Check remaining DigitalOcean credits and burn rate for {topic}", "Verify budget cap and teardown deadline for {topic}", "Calculate remaining GPU hours for {topic}", "Inspect current cloud spend on {topic}"
    ]),
    ("dataset_curator", "Download, deduplicate, filter, and tokenize training datasets into shards.", [
        "Deduplicate and tokenize {topic} corpus shards", "Check unique token counts in {topic} dataset", "Audit contamination against {topic} eval split", "Build a data mixture manifest for {topic}"
    ]),
    ("model_evaluator", "Run benchmark suites, validation BPB, calibration, and capability evaluations on checkpoints.", [
        "Evaluate checkpoint {topic} on ARC and SciQ", "Compute 8-domain validation BPB for {topic}", "Measure calibration and Brier score on {topic}", "Run capability benchmarks on {topic}"
    ]),
    ("shell_process_ctrl", "Inspect running Linux processes, disk space, memory usage, and background daemons.", [
        "Check free disk space and RAM on {topic}", "List running background processes for {topic}", "Check CPU load average on {topic}", "Verify daemon PID for {topic}"
    ]),
    ("secret_vault_read", "Retrieve authorized API keys and credentials securely from Infisical without logging secrets.", [
        "Fetch the {topic} API token from Infisical", "Verify credentials for {topic} service", "Load secret key for {topic} authentication", "Check vault access for {topic}"
    ]),
    ("hf_model_registry", "Query HuggingFace Hub for model revisions, licenses, parameter counts, and gated status.", [
        "Look up HuggingFace revision SHA for {topic}", "Check license and parameter count of {topic}", "Download weights for {topic} from HF Hub", "List branches of {topic} repository"
    ]),
    ("file_sync_transfer", "Copy checkpoints, logs, and artifacts between local workstation and remote servers via SCP/rsync.", [
        "Sync {topic} checkpoint from remote server", "Transfer {topic} report JSON to local repo", "Copy {topic} logs from scratch volume", "Upload {topic} script to GPU host"
    ]),
    ("unit_test_runner", "Execute pytest unit tests, acceptance suites, and deterministic verification checks.", [
        "Run pytest acceptance tests for {topic}", "Verify deterministic resume test on {topic}", "Execute unit test suite for {topic}", "Check regression tests for {topic}"
    ]),
    ("doc_summarizer", "Read long PDFs, markdown notes, or technical reports and extract structured summaries.", [
        "Summarize the technical report on {topic}", "Extract key findings from {topic} PDF", "Condense the design doc for {topic}", "List open questions from {topic} notes"
    ]),
    ("web_browser_nav", "Navigate live web pages, inspect dashboards, and interact with browser UIs.", [
        "Open the {topic} web dashboard in the browser", "Check live status page for {topic}", "Inspect the billing UI for {topic}", "Browse {topic} documentation site"
    ]),
    ("plot_atlas_builder", "Generate interactive HTML dashboards, heatmaps, scaling curves, and visual reports.", [
        "Build a capability heatmap for {topic}", "Generate scaling curve plots for {topic}", "Update the interactive HTML atlas with {topic}", "Visualize latency vs accuracy frontier for {topic}"
    ]),
    ("code_linter_fmt", "Run static analysis, type checking, linting, and code formatting on repositories.", [
        "Run ruff linter and type checks on {repo}", "Check static analysis warnings in {repo}", "Format Python source files in {repo}", "Validate syntax errors in {repo}"
    ]),
    ("knowledge_kg_lookup", "Query authoritative structured knowledge graphs and entity-relation facts.", [
        "Look up authoritative facts about {entity}", "Verify the orbital period or physical attribute of {entity}", "Retrieve structured entity relations for {entity}", "Check verified knowledge base entry for {entity}"
    ]),
    ("slack_team_notify", "Send concise status updates, alerts, and checkpoint notifications to team channels.", [
        "Post a training milestone alert for {topic}", "Notify the team channel about {topic}", "Send completion summary for {topic}", "Broadcast incident warning for {topic}"
    ]),
    ("backup_snapshot_mgr", "Create, list, and verify volume snapshots and archival backups of experiment artifacts.", [
        "Snapshot the scratch volume for {topic}", "Archive experiment artifacts for {topic}", "Verify backup integrity for {topic}", "List saved storage snapshots for {topic}"
    ]),
]

# 8 COMPLETELY UNSEEN tools (NEVER in training — tests Zero-Shot Dual-Encoder generalization!)
UNSEEN_TOOLS = [
    ("audio_transcriber", "Transcribe speech from audio recordings, podcasts, or voice memos into timestamped text.", [
        "Transcribe the voice memo about {topic}", "Convert the {topic} podcast mp3 to text", "Generate a timestamped transcript of {topic} audio", "Extract spoken words from {topic} recording"
    ]),
    ("image_diagram_gen", "Generate diagrams, illustrations, mockups, and visual artwork from text prompts.", [
        "Generate an architecture diagram illustrating {topic}", "Create a visual illustration of {topic}", "Draw a clean UI mockup for {topic}", "Render an image depicting {topic}"
    ]),
    ("protein_structure_3d", "Fold and visualize 3D biomolecular protein structures, pLDDT confidence, and binding pockets.", [
        "Visualize the 3D protein fold for {entity}", "Inspect AlphaFold pLDDT confidence of {entity}", "Highlight binding site residues on {entity}", "Align 3D crystal structure of {entity}"
    ]),
    ("clinical_trial_lookup", "Search ClinicalTrials.gov for drug trials, NCT IDs, phases, and patient eligibility criteria.", [
        "Find recruiting phase 3 clinical trials for {topic}", "Look up NCT trial eligibility criteria for {topic}", "Check sponsor trial portfolio for {topic}", "Search FDA clinical trial status of {topic}"
    ]),
    ("weather_forecast_api", "Retrieve live weather forecasts, precipitation radar, wind speed, and temperature alerts.", [
        "Check tomorrow's rain forecast for {entity}", "What is the current wind speed and temperature in {entity}", "Look up 7-day weather outlook for {entity}", "Check storm alerts near {entity}"
    ]),
    ("flight_travel_tracker", "Track commercial flight status, departure gates, delays, and airline itineraries.", [
        "Check departure gate and delay status for flight {entity}", "Track live arrival time of {entity}", "Look up airline itinerary details for {entity}", "Verify baggage claim info for {entity}"
    ]),
    ("music_playlist_curator", "Organize music libraries, create playlists, queue tracks, and filter songs by tempo or mood.", [
        "Create a focus playlist for {topic}", "Queue instrumental tracks matching {topic} mood", "Sort my music library by tempo for {topic}", "Add ambient songs to the {topic} playlist"
    ]),
    ("package_shipping_track", "Track postal and courier package deliveries, customs clearance, and delivery ETAs.", [
        "Track UPS delivery status for package {entity}", "Check customs clearance on shipment {entity}", "When will courier parcel {entity} arrive", "Look up tracking updates for order {entity}"
    ]),
]

OOS_PROMPTS = [
    "Tell me a bedtime joke about a talking toaster.",
    "What is the meaning of life in ancient philosophy?",
    "Write a haiku about purple clouds drifting over the ocean.",
    "Do you think cats prefer jazz or classical music?",
    "Help me decide what to eat for dinner tonight.",
    "Explain why the sky looks orange during a sunset.",
    "Can you make up a fictional pirate name for my game?",
    "Who would win in a race between a cheetah and a falcon?",
]

TOPICS = ["JEPA world models", "SmolLM2 post-training", "H200 throughput", "attention isolation", "quantization", "reinforcement learning", "eval harness", "dataset deduplication", "LoRA merging", "causal patching", "abstention calibration", "token scaling"]
REPOS = ["tensor-world-lab", "lifeops-next", "eval-harness", "axiom-core", "world-sim"]
ENTITIES = ["Alpha-7", "Kora-99", "San Francisco", "BRCA1", "UA-482", "orders_2026", "telemetry_v2"]
PERSONS = ["Alex", "Jordan", "Sam", "Morgan", "Priya", "Chen"]


def build_lifeops_dataset(seed: int = 2027) -> dict:
    rng = random.Random(seed)

    def _fill(tpl: str) -> str:
        return tpl.format(
            topic=rng.choice(TOPICS), repo=rng.choice(REPOS), entity=rng.choice(ENTITIES),
            person=rng.choice(PERSONS), num=rng.randint(2, 96), rate=rng.choice([4.47, 1.99, 12.5, 35.76]),
            a=f"Node-{rng.randint(1,20)}", b=f"Node-{rng.randint(21,40)}",
        )

    def _gen_split(tools, n_per_tool: int, add_oos: int = 0):
        rows = []
        for tid, (tname, tdesc, tpls) in enumerate(tools):
            for k in range(n_per_tool):
                q = _fill(tpls[k % len(tpls)])
                if rng.random() < 0.35:
                    q = rng.choice(["Please ", "Can you ", "Quickly ", "I need you to "]) + q[0].lower() + q[1:]
                rows.append({"text": q, "tool_name": tname, "tool_id": tid, "is_oos": False})
        for k in range(add_oos):
            rows.append({"text": OOS_PROMPTS[k % len(OOS_PROMPTS)] + (f" ({k})" if k >= len(OOS_PROMPTS) else ""), "tool_name": "OOS_ABSTAIN", "tool_id": -1, "is_oos": True})
        rng.shuffle(rows)
        return rows

    train = _gen_split(SEEN_TOOLS, n_per_tool=450, add_oos=200)       # 11,000 train examples
    val_seen = _gen_split(SEEN_TOOLS, n_per_tool=40, add_oos=120)     # 1,080 seen + OOS eval
    val_unseen = _gen_split(UNSEEN_TOOLS, n_per_tool=50, add_oos=80)  # 480 COMPLETELY UNSEEN tools + OOS eval!

    return {
        "seen_tools": [{"id": i, "name": n, "description": d} for i, (n, d, _) in enumerate(SEEN_TOOLS)],
        "unseen_tools": [{"id": i, "name": n, "description": d} for i, (n, d, _) in enumerate(UNSEEN_TOOLS)],
        "train": train, "val_seen": val_seen, "val_unseen": val_unseen,
    }


def main():
    from datasets import load_dataset
    t0 = time.time()
    manifest = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "datasets": {}}

    # 1. LifeOps + Unseen Tools
    lo = build_lifeops_dataset()
    (OUT_DIR / "lifeops_tools.json").write_text(json.dumps(lo))
    manifest["datasets"]["lifeops_tools"] = {"train": len(lo["train"]), "val_seen": len(lo["val_seen"]), "val_unseen": len(lo["val_unseen"]), "n_seen_tools": len(lo["seen_tools"]), "n_unseen_tools": len(lo["unseen_tools"])}
    print(f"[1/3] lifeops_tools ready: train={len(lo['train'])}, val_seen={len(lo['val_seen'])}, val_unseen={len(lo['val_unseen'])}", flush=True)

    # 2. CLINC150 (with OOS abstention!)
    try:
        ds = load_dataset("clinc/clinc_oos", "plus")
        label_names = ds["train"].features["intent"].names
        oos_id = label_names.index("oos")
        clinc = {
            "label_names": label_names, "oos_id": oos_id,
            "train": [{"text": r["text"], "label": int(r["intent"]), "is_oos": int(r["intent"]) == oos_id} for r in ds["train"]],
            "val": [{"text": r["text"], "label": int(r["intent"]), "is_oos": int(r["intent"]) == oos_id} for r in ds["validation"]],
        }
        (OUT_DIR / "clinc150.json").write_text(json.dumps(clinc))
        manifest["datasets"]["clinc150"] = {"train": len(clinc["train"]), "val": len(clinc["val"]), "n_classes": len(label_names), "oos_id": oos_id}
        print(f"[2/3] clinc150 ready: train={len(clinc['train'])}, val={len(clinc['val'])}, classes={len(label_names)}", flush=True)
    except Exception as e:
        print(f"[2/3] clinc150 failed: {e}", flush=True)

    # 3. BANKING77
    try:
        ds = load_dataset("mteb/banking77")
        b77 = {
            "train": [{"text": r["text"], "label": int(r["label"])} for r in ds["train"]],
            "val": [{"text": r["text"], "label": int(r["label"])} for r in ds["test"]],
        }
        n_cls = len({r["label"] for r in b77["train"]})
        (OUT_DIR / "banking77.json").write_text(json.dumps(b77))
        manifest["datasets"]["banking77"] = {"train": len(b77["train"]), "val": len(b77["val"]), "n_classes": n_cls}
        print(f"[3/3] banking77 ready: train={len(b77['train'])}, val={len(b77['val'])}, classes={n_cls}", flush=True)
    except Exception as e:
        print(f"[3/3] banking77 failed: {e}", flush=True)

    manifest["elapsed_s"] = round(time.time() - t0, 1)
    (OUT_DIR / "decision_dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Done in {manifest['elapsed_s']}s -> {OUT_DIR / 'decision_dataset_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
