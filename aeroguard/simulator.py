"""Interactive Cockpit Emergency Scenario Simulator for live online demos."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from modules.fusion import FusionEngine
from modules.incident_recorder import IncidentRecorder


@dataclass(frozen=True)
class ScenarioSpec:
    id: str
    title: str
    subtitle: str
    camera_condition: str
    visual_results: List[dict]
    audio_result: Optional[dict]
    face_results: List[dict]
    object_results: List[dict]
    expected_level: str


SCENARIOS: Dict[str, ScenarioSpec] = {
    "normal_cruise": ScenarioSpec(
        id="normal_cruise",
        title="Normal Cruise Flight",
        subtitle="Verified pilot seated upright, calm cockpit acoustics, clear lens.",
        camera_condition="NORMAL",
        visual_results=[{
            "id": 1,
            "posture": {"posture": "SEATED_UPRIGHT", "possible_fall": False, "possible_incapacitation": False},
            "hands": [{"hand": "Right", "raised": False, "waving": False, "help_signal": False, "signal_for_help": False}],
        }],
        audio_result={"distress_detected": False, "confidence": 0.05, "best_class": "Speech"},
        face_results=[{"person_id": 1, "is_known": True, "status": "known", "identity": "Capt. Rivera", "role": "pilot", "confidence": 0.89}],
        object_results=[],
        expected_level="NORMAL",
    ),
    "pilot_incap": ScenarioSpec(
        id="pilot_incap",
        title="Pilot Incapacitation + Distress Call",
        subtitle="Seated upper-body slump sustained >3 s combined with 'help' / groan audio.",
        camera_condition="NORMAL",
        visual_results=[{
            "id": 1,
            "posture": {"posture": "POSSIBLE_INCAPACITATION", "possible_fall": False, "possible_incapacitation": True},
            "hands": [],
        }],
        audio_result={"distress_detected": True, "screaming_detected": False, "confidence": 0.72, "temporal_confirmation": True, "matched_keywords": ["help"], "distress_type": "help_keyword"},
        face_results=[{"person_id": 1, "is_known": True, "status": "known", "identity": "Capt. Rivera", "role": "pilot", "confidence": 0.86}],
        object_results=[],
        expected_level="ADVISORY",
    ),
    "signal_for_help": ScenarioSpec(
        id="signal_for_help",
        title="Silent Signal for Help (Covert Distress)",
        subtitle="Pilot performs universal tucked-thumb Signal for Help without speaking.",
        camera_condition="NORMAL",
        visual_results=[{
            "id": 1,
            "posture": {"posture": "SEATED_UPRIGHT", "possible_fall": False},
            "hands": [{"hand": "Left", "raised": False, "waving": False, "help_signal": False, "signal_for_help": True}],
        }],
        audio_result={"distress_detected": False, "confidence": 0.08, "best_class": "Aircraft engine"},
        face_results=[{"person_id": 1, "is_known": True, "status": "known", "identity": "Capt. Rivera", "role": "pilot", "confidence": 0.84}],
        object_results=[],
        expected_level="CONFIRM",
    ),
    "intruder_blade_distress": ScenarioSpec(
        id="intruder_blade_distress",
        title="Intrusion + Sharp Object + Scream",
        subtitle="Unrecognized occupant holding a confirmed blade with screaming detected.",
        camera_condition="NORMAL",
        visual_results=[{
            "id": 2,
            "posture": {"posture": "STANDING", "possible_fall": False},
            "hands": [{"hand": "Right", "raised": True, "waving": False, "help_signal": False}],
        }],
        audio_result={"distress_detected": True, "screaming_detected": True, "confidence": 0.88, "temporal_confirmation": True, "person_id": None, "distress_type": "screaming"},
        face_results=[{"person_id": 2, "is_known": False, "status": "unknown", "identity": "UNKNOWN", "role": "unauthorized", "confidence": 0.91}],
        object_results=[{"label": "knife", "confidence": 0.71, "temporal_confirmation": True, "person_id": "Person_2"}],
        expected_level="CRITICAL",
    ),
    "multi_person_fusion": ScenarioSpec(
        id="multi_person_fusion",
        title="Multi-Person Scene: Unattributed Audio Fusion",
        subtitle="Two occupants visible; unattributed 'mayday' audio fuses with P2's sharp object.",
        camera_condition="NORMAL",
        visual_results=[
            {"id": 1, "posture": {"posture": "SEATED_UPRIGHT"}, "hands": []},
            {"id": 2, "posture": {"posture": "STANDING"}, "hands": [{"hand": "Left", "raised": True, "waving": True}]},
        ],
        audio_result={"distress_detected": True, "help_keyword_detected": True, "confidence": 0.82, "temporal_confirmation": True, "person_id": None, "matched_keywords": ["mayday"], "distress_type": "help_keyword"},
        face_results=[
            {"person_id": 1, "is_known": True, "status": "known", "identity": "Capt. Rivera", "role": "pilot", "confidence": 0.88},
        ],
        object_results=[{"label": "scissors", "confidence": 0.64, "temporal_confirmation": True, "person_id": "Person_2"}],
        expected_level="CRITICAL",
    ),
    "blurred_camera": ScenarioSpec(
        id="blurred_camera",
        title="Degraded Sensor: Blurred Camera Lens",
        subtitle="Visual weights automatically discount to 0.75x reliability while audio stays 1.0x.",
        camera_condition="BLURRED",
        visual_results=[{
            "id": 1,
            "posture": {"posture": "SEATED_UPRIGHT"},
            "hands": [{"hand": "Right", "help_signal": True}],
        }],
        audio_result={"distress_detected": True, "confidence": 0.76, "temporal_confirmation": True, "person_id": 1},
        face_results=[],
        object_results=[],
        expected_level="ADVISORY",
    ),
    "obstructed_camera": ScenarioSpec(
        id="obstructed_camera",
        title="Camera Tampering: Obstructed Lens",
        subtitle="Visual/object/face cues suppressed; audio distress remains active.",
        camera_condition="OBSTRUCTED",
        visual_results=[{"id": 1, "posture": {"possible_fall": True}, "hands": []}],
        audio_result={"distress_detected": True, "confidence": 0.68, "temporal_confirmation": True},
        face_results=[],
        object_results=[{"label": "knife", "confidence": 0.80, "temporal_confirmation": True, "person_id": "Person_1"}],
        expected_level="CONFIRM",
    ),
}


def run_scenario(
    scenario_id: str,
    recorder: Optional[IncidentRecorder] = None,
) -> Dict[str, object]:
    spec = SCENARIOS[scenario_id]
    fe = FusionEngine(cooldown_seconds=0.0)
    result = fe.update(
        visual_results=spec.visual_results,
        audio_result=spec.audio_result,
        face_results=spec.face_results,
        object_results=spec.object_results,
        camera_condition=spec.camera_condition,
    )
    if recorder is not None:
        for alert in result.get("alerts", []):
            recorder.record_event(
                level=alert["level"],
                message=f"[SIM: {spec.title}] {alert['message']}",
                source="simulator",
                person_id=alert.get("person_id"),
                risk_score=alert.get("risk_score"),
                signals=alert.get("signals"),
            )
    return {
        "scenario": spec,
        "result": result,
    }

