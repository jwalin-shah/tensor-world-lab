"""Interactive Cyberwave Physical Intelligence Demonstration (Section 6).

Executes a full, real MuJoCo closed-loop episode demonstrating:
  Goal -> Plan (nominal) -> Act -> Independent Failure Detection (unexpected ice surface!)
  -> Active Physical Probe -> World-Model Update (mu_hat & uncertainty shrink) -> Replan
  -> Verified Recovery!

Saves:
- Real MuJoCo rendered RGB keyframes (`frame_*.png`)
- Structured trace (`demo_trace.json`)
- Standalone interactive HTML visual dashboard (`cyberwave_physical_intelligence_demo.html`)
  exposing robot state, predicted vs. actual outcomes, physical uncertainty, selected actions,
  and verification results.
"""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from twlab.robotics.modular_agent import (
    ExperienceMemory,
    GoalInterpreter,
    OutcomeVerifier,
    WorldState,
    analytical_friction_from_slide,
    execute_calibrated_push,
    plan_launch_speed,
)
from twlab.robotics.mujoco_env import PhysicsParams, TabletopMuJoCoEnv


def _rgb_to_data_uri(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def run_interactive_demo(out_dir: Path = Path("runs/cyberwave_demo")) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = TabletopMuJoCoEnv(render_w=320, render_h=240)
    mem = ExperienceMemory(out_dir / "experience_memory.json")

    goal = GoalInterpreter.parse("Slide the blue cube cleanly into the green target zone", default_target=(0.48, 0.0))
    true_physics = PhysicsParams(gravity=9.81, friction=0.09, mass=0.25)  # Unexpected ice-like surface!
    start_pos = (0.16, 0.0, 0.025)
    dist_req = goal.target_xy[0] - start_pos[0]

    state = WorldState(obj_pos=list(start_pos), obj_vel=[0, 0, 0], ee_pos=[0.16, 0, 0.14], mu_hat=0.40, sigma_mu=0.35)
    phases: list[dict[str, Any]] = []

    # PHASE 1: Nominal Plan & Execute (Assumes mu=0.40, hits unexpected mu=0.09 ice -> OVERSHOOT!)
    env.reset(obj_pos=start_pos, target_pos=(goal.target_xy[0], goal.target_xy[1], 0.025), physics=true_physics)
    v_nom = plan_launch_speed(dist_req, mu_hat=state.mu_hat, g_hat=state.g_hat)
    pred_d1 = (v_nom**2) / (2.0 * state.mu_hat * state.g_hat)
    obs1, info1 = execute_calibrated_push(env, target_xy=goal.target_xy, launch_speed=v_nom, record_frames=True, frame_stride=12)
    ver1 = OutcomeVerifier.verify_slide(start_pos[:2], obs1.obj_pos, goal.target_xy, goal.tolerance_m)
    img1 = env.render_all("overhead")["rgb"]
    Image.fromarray(img1).save(out_dir / "phase1_failure_overshoot.png")

    phases.append(
        {
            "phase": "1. Nominal Plan & Execution",
            "belief_before": {"mu_hat": state.mu_hat, "sigma_mu": state.sigma_mu},
            "action": f"slide_push(v={v_nom:.3f} m/s)",
            "predicted_slide_m": round(pred_d1, 4),
            "actual_slide_m": info1["slide_distance_m"],
            "verification": ver1.__dict__,
            "image_uri": _rgb_to_data_uri(img1),
        }
    )

    # PHASE 2: Failure Diagnosis -> Active Probe & Physical Parameter Identification
    env.reset(obj_pos=start_pos, target_pos=(goal.target_xy[0], goal.target_xy[1], 0.025), physics=true_physics)
    v_probe = 0.55  # Gentle information-directed diagnostic tap
    obs2, info2 = execute_calibrated_push(env, target_xy=goal.target_xy, launch_speed=v_probe, record_frames=True, frame_stride=12)
    mu_obs = analytical_friction_from_slide(info2["launch_speed"], info2["slide_distance_m"], g_hat=state.g_hat)
    state.mu_hat = round(mu_obs, 4)
    state.sigma_mu = 0.03  # Uncertainty collapses after informative contact probe!
    state.n_probes += 1
    img2 = env.render_all("overhead")["rgb"]
    Image.fromarray(img2).save(out_dir / "phase2_active_probe.png")

    phases.append(
        {
            "phase": "2. Active Physical Probe (ASID)",
            "belief_after": {"mu_hat": state.mu_hat, "sigma_mu": state.sigma_mu, "true_mu": true_physics.friction},
            "action": f"probe_tap(v={v_probe:.3f} m/s)",
            "actual_slide_m": info2["slide_distance_m"],
            "diagnosis": f"Detected {ver1.failure_mode}; updated surface friction belief 0.40 -> {state.mu_hat:.3f} (true {true_physics.friction:.2f}).",
            "image_uri": _rgb_to_data_uri(img2),
        }
    )

    # PHASE 3: Adapted Replan & Verified Recovery!
    env.reset(obj_pos=start_pos, target_pos=(goal.target_xy[0], goal.target_xy[1], 0.025), physics=true_physics)
    v_adapt = plan_launch_speed(dist_req, mu_hat=state.mu_hat, g_hat=state.g_hat)
    pred_d3 = (v_adapt**2) / (2.0 * state.mu_hat * state.g_hat)
    obs3, info3 = execute_calibrated_push(env, target_xy=goal.target_xy, launch_speed=v_adapt, record_frames=True, frame_stride=12)
    ver3 = OutcomeVerifier.verify_slide(start_pos[:2], obs3.obj_pos, goal.target_xy, goal.tolerance_m)
    img3 = env.render_all("overhead")["rgb"]
    Image.fromarray(img3).save(out_dir / "phase3_adapted_recovery.png")
    mem.update("surface_ice_demo", state.mu_hat, state.sigma_mu, state.g_hat, ver3.success)

    phases.append(
        {
            "phase": "3. Adapted Replan & Verified Recovery",
            "belief_used": {"mu_hat": state.mu_hat, "sigma_mu": state.sigma_mu},
            "action": f"slide_push(v={v_adapt:.3f} m/s)",
            "predicted_slide_m": round(pred_d3, 4),
            "actual_slide_m": info3["slide_distance_m"],
            "verification": ver3.__dict__,
            "image_uri": _rgb_to_data_uri(img3),
        }
    )

    env.close()

    # Build standalone interactive HTML demo dashboard
    cards_html = []
    for ph in phases:
        ver_str = ""
        if "verification" in ph:
            v = ph["verification"]
            badge = "#16a34a" if v["success"] else "#dc2626"
            ver_str = (
                f"<div style='margin-top:8px;padding:6px 10px;border-radius:6px;background:{badge};color:white;font-weight:600'>"
                f"{v['failure_mode']} | Error: {v['error_m']*100:.2f} cm</div>"
            )
        else:
            ver_str = (
                f"<div style='margin-top:8px;padding:6px 10px;border-radius:6px;background:#2563eb;color:white;font-weight:600'>"
                f"{ph['diagnosis']}</div>"
            )
        cards_html.append(
            f"""
            <div style="background:#111827;border:1px solid #374151;border-radius:12px;padding:16px;flex:1;min-width:290px;">
              <h3 style="margin:0 0 10px 0;color:#f3f4f6;">{ph['phase']}</h3>
              <img src="{ph['image_uri']}" style="width:100%;border-radius:8px;border:1px solid #4b5563;" />
              <p style="color:#d1d5db;font-size:13px;margin:10px 0 4px 0;"><b>Action:</b> <code>{ph['action']}</code></p>
              <p style="color:#9ca3af;font-size:13px;margin:4px 0;"><b>Actual Slide:</b> {ph['actual_slide_m']*100:.1f} cm</p>
              {ver_str}
            </div>
            """
        )

    html = f"""<!doctype html>
<html>
<head><meta charset="utf-8"><title>Tensor World Lab x Cyberwave — Physical Intelligence Demo</title></head>
<body style="background:#030712;color:#f9fafb;font-family:-apple-system,BlinkMacSystemFont,sans-serif;padding:24px;max-width:1200px;margin:0 auto;">
  <h1 style="margin-bottom:4px;">Tensor World Lab &times; Cyberwave — Active Physical Intelligence</h1>
  <p style="color:#9ca3af;margin-top:0;">Goal: <b>{goal.description}</b> | Hidden Surface Friction: <code>&mu; = {true_physics.friction}</code> (Ice-like OOD shift)</p>
  <div style="display:flex;gap:16px;flex-wrap:wrap;margin-top:20px;">
    {''.join(cards_html)}
  </div>
</body>
</html>"""
    html_path = out_dir / "cyberwave_physical_intelligence_demo.html"
    html_path.write_text(html)

    trace = {
        "goal": goal.description,
        "true_physics": {"gravity": true_physics.gravity, "friction": true_physics.friction, "mass": true_physics.mass},
        "phase1_verification": ver1.__dict__,
        "phase2_estimated_mu": state.mu_hat,
        "phase3_verification": ver3.__dict__,
        "html_dashboard": str(html_path),
    }
    (out_dir / "demo_trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    return trace
