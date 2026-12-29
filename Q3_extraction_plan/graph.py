"""
HorusEye Q3 - closed-loop agent (LangGraph).

Chains the perception nodes (nodes.py) into a human-in-the-loop graph:

    perceive  (runs classify + locate + assess ONCE)
       |
    recommend (grounded recommendation from current state + responder feedback)
       |
    veto      (safeguard: certify only calibrated confidence; suspend countdown)
       |
    human_review  (show report; responder confirms 'ok' or types a correction)
       |-- ok        --> END
       |-- correction--> back to recommend   (perception is NOT re-run)

Design: a human correction overrides HorusEye's state / decision -- the
responder has the final word. Perception runs once; only the recommendation
is regenerated with the responder's correction as authoritative context.
Free-text correction here; structured role/count override is the next step.

Run:
    pip install langgraph        # one-time, in the venv
    python graph.py ../emerg.jpg
"""

import sys
from typing import TypedDict, List

from langgraph.graph import StateGraph, START, END

import nodes
import veto


class LoopState(TypedDict):
    image_path: str
    scene: dict
    victims: list
    counts: dict
    plan: dict
    veto: dict             # safeguard decisions (perception + temporal)
    feedback: List[str]   # accumulated responder corrections (authoritative)
    done: bool


def perceive_node(state: LoopState):
    """Run the perception chain once."""
    client = nodes.get_client()
    img = state["image_path"]
    scene = nodes.classify_scene(img, client)
    loc = nodes.locate_victims(img, client)
    victims = nodes.assess_posture(img, loc["victims"], client) if loc["count"] else []
    return {"scene": scene, "victims": victims, "counts": loc["counts"]}


def recommend_node(state: LoopState):
    """(Re)generate the recommendation from current state + responder feedback."""
    client = nodes.get_client()
    plan = nodes.recommend_plan(
        state["image_path"], state["scene"]["label"], state["victims"],
        client=client, feedback=state.get("feedback", []),
    )
    return {"plan": plan}


def veto_node(state: LoopState):
    """Deterministic safeguard: certify ONLY calibrated confidence; suspend the
    countdown. Gemini confidences are self-reported -> not calibrated, so they
    cannot certify (see veto.py / the over-confidence finding)."""
    victims = state.get("victims", [])
    perception = [
        {"posture": v.get("posture"),
         **veto.perception_veto(v.get("posture_confidence", 0.0), calibrated=False)}
        for v in victims
    ]
    scene = state.get("scene", {})
    scene_veto = veto.perception_veto(scene.get("confidence", 0.0), calibrated=False)
    temporal = veto.temporal_veto(window_module_available=False)
    return {"veto": {"scene": scene_veto, "perception": perception, "temporal": temporal}}


def _print_report(state: LoopState):
    s, c, plan = state["scene"], state["counts"], state["plan"]
    print("=" * 60)
    print(f"HorusEye situation report  |  {state['image_path']}")
    print("=" * 60)
    print(f"Emergency type : {s['label']}  (conf {s['confidence']})")
    print(f"People on scene: {c['victim']} victim(s), {c['responder']} responder(s), "
          f"{c['bystander']} bystander(s)")
    for i, v in enumerate(state["victims"], 1):
        print(f"  victim {i}: posture={v['posture']} (conf {v['posture_confidence']})")
    print("-" * 60)
    print(f"Recommendation : {plan['recommendation']}")
    print(f"Priority       : {plan['priority']}")
    print(f"Uncertainty    : {plan['uncertainty']}")
    vt = state.get("veto")
    if vt:
        print("-" * 60)
        print("VETO (safeguard):")
        print(f"  scene      : {vt['scene']['status']} -- {vt['scene']['reason']}")
        for i, pv in enumerate(vt.get("perception", []), 1):
            print(f"  victim {i}   : {pv['status']} -- {pv['reason']}")
        print(f"  time-window: {vt['temporal']['status']} -- {vt['temporal']['reason']}")
    if state.get("feedback"):
        print(f"Responder notes: {state['feedback']}")


def human_review_node(state: LoopState):
    """Show the report, ask the responder. 'ok' ends; anything else is a correction."""
    _print_report(state)
    print("-" * 60)
    ans = input("Responder -- type 'ok' to accept, or a correction/instruction: ").strip()
    if ans.lower() in ("ok", "o", "oui", "yes", "y", ""):
        return {"done": True}
    return {"feedback": state.get("feedback", []) + [ans], "done": False}


def route_after_review(state: LoopState):
    return END if state["done"] else "recommend"


def build_graph():
    g = StateGraph(LoopState)
    g.add_node("perceive", perceive_node)
    g.add_node("recommend", recommend_node)
    g.add_node("veto", veto_node)
    g.add_node("human_review", human_review_node)
    g.add_edge(START, "perceive")
    g.add_edge("perceive", "recommend")
    g.add_edge("recommend", "veto")
    g.add_edge("veto", "human_review")
    g.add_conditional_edges("human_review", route_after_review,
                            {"recommend": "recommend", END: END})
    return g.compile()


if __name__ == "__main__":
    image_path = sys.argv[1] if len(sys.argv) > 1 else "../emergency.png"
    app = build_graph()
    final = app.invoke(
        {"image_path": image_path, "feedback": [], "done": False},
        config={"recursion_limit": 50},
    )
    print("=" * 60)
    print("Loop closed. Responder accepted the following plan:")
    print(f"  {final['plan']['recommendation']}")
    print(f"  Priority: {final['plan']['priority']}")
