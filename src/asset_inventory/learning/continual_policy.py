"""Bind continual-learning readiness and model gates to verified evidence."""

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from math import isfinite
from typing import Literal

from pydantic import Field, PrivateAttr, model_validator

from asset_inventory.config import CLASS_NAMES
from asset_inventory.learning.evaluation_evidence import stable_enough
from asset_inventory.server.api.schemas import Contract

AutonomyMode = Literal["FULLY_AUTONOMOUS","SUPERVISED_AUTONOMY","OBSERVATION_ONLY","PAUSED","EMERGENCY_STOP"]
AcquisitionSource = Literal["wikimedia","openverse","openimages-v7","coco","lvis","objects365","dataset-discovery"]


class LearningPolicy(Contract):
    enabled: bool = False
    paused: bool = False
    auto_promote: bool = False
    operation_mode: AutonomyMode | None = None
    user_learning: bool = True
    collect_outside_sessions: bool = False
    camera_learning: bool = True
    automatic_labeling: bool = True
    dataset_building: bool = True
    automatic_training: bool = True
    experiments_enabled: bool = True
    evaluation_enabled: bool = True
    publication_enabled: bool = True
    external_discovery: bool = True
    external_download: bool = True
    source_image_limit: int = Field(default=4,ge=1,le=20)
    source_cache_mib: int = Field(default=384,ge=16,le=2048)
    daily_user_samples: int = Field(default=20,ge=1,le=20)
    min_free_disk_mib: int = Field(default=2048,ge=1024,le=1048576)
    min_ram_mib: int = Field(default=3072,ge=1024,le=1048576)
    daily_gpu_hours: float | None = Field(default=None,gt=0,le=24)
    cpu_idle_below: int | None = Field(default=None,ge=5,le=100)
    schedule_start_minute: int | None = Field(default=None,ge=0,lt=1440)
    schedule_end_minute: int | None = Field(default=None,ge=0,lt=1440)
    schedule_utc_offset_minutes: int = Field(default=420,ge=-720,le=840)
    mode: Literal["fast","balanced","max_quality"] = "balanced"
    minimum_new: int | None = Field(default=None, ge=100, le=1800)
    minimum_groups: int = Field(default=3, ge=2, le=30)
    benchmark_objects: int = Field(default=25, ge=10, le=200)
    benchmark_groups: int = Field(default=3, ge=2, le=30)
    hours: float = Field(default=72, ge=1, le=168)
    replay_budget: int = Field(default=2000, ge=100, le=40000)
    weekly_rounds: int = Field(default=3, ge=1, le=14)
    pseudo_fraction: float = Field(default=.05, ge=0, le=.15)
    acquisition_enabled: bool = False
    acquisition_sources: list[AcquisitionSource] = Field(
        default_factory=lambda:["wikimedia","openverse","openimages-v7","coco","lvis","objects365","dataset-discovery"],max_length=7)
    acquisition_budget_mib: int = Field(default=32,ge=8,le=128)
    vram_mib: int = Field(default=3072, ge=2048, le=49152)
    retries: int = Field(default=1, ge=0, le=3)
    min_gain: float = Field(default=.005, ge=.001, le=.1)
    max_ap_drop: float = Field(default=.005, ge=0, le=.025)
    max_map_drop: float = Field(default=.002, ge=0, le=.02)
    max_recall_drop: float = Field(default=.005, ge=0, le=.025)
    max_precision_drop: float = Field(default=.01, ge=0, le=.025)
    max_latency_ratio: float = Field(default=1.25, ge=1, le=2)
    _precision_gate_enabled: bool = PrivateAttr(default=True)

    @model_validator(mode="after")
    def complete_schedule(self):
        if (self.schedule_start_minute is None)!=(self.schedule_end_minute is None):
            raise ValueError("Provide both schedule boundaries or omit both")
        return self

    @property
    def autonomy_mode(self) -> AutonomyMode:
        if self.operation_mode:
            return self.operation_mode
        if self.paused:
            return "PAUSED"
        if not self.enabled:
            return "OBSERVATION_ONLY"
        return "FULLY_AUTONOMOUS" if self.auto_promote else "SUPERVISED_AUTONOMY"

    def in_schedule(self, now: datetime | None = None) -> bool:
        start,end=self.schedule_start_minute,self.schedule_end_minute
        if start is None and end is None:
            return True
        if start is None or end is None:
            return False
        local=(now or datetime.now(timezone.utc)).astimezone(timezone(timedelta(minutes=self.schedule_utc_offset_minutes)))
        minute=local.hour*60+local.minute
        return start<=minute<end if start<end else minute>=start or minute<end

    def permits(self, action: str, *, approved=False, now: datetime | None = None) -> bool:
        mode=self.autonomy_mode
        if mode in ("PAUSED","EMERGENCY_STOP"):
            return False
        if action in ("collect","camera"):
            return self.user_learning and (action!="camera" or self.camera_learning)
        if not self.in_schedule(now):
            return False
        has_scheduler=self.enabled or self.operation_mode=="OBSERVATION_ONLY"
        if action in ("discover","download","external_use"):
            return self.acquisition_enabled and bool(self.acquisition_sources) and (
                action=="external_use" or has_scheduler and self.external_discovery and
                (action=="discover" or self.external_download))
        if action=="label":
            return has_scheduler and self.automatic_labeling
        can_train=mode!="OBSERVATION_ONLY"
        if action=="build":
            return can_train and self.dataset_building
        if action=="experiment":
            return can_train and self.experiments_enabled and self.automatic_training and self.evaluation_enabled
        if action in ("train","evaluate"):
            return can_train and self.experiments_enabled and self.automatic_training and self.evaluation_enabled
        if action=="publish":
            return (can_train and self.automatic_training and self.evaluation_enabled and self.publication_enabled and
                    (mode=="FULLY_AUTONOMOUS" and self.auto_promote or mode=="SUPERVISED_AUTONOMY" and approved))
        return False

    def with_mode(self, mode: AutonomyMode) -> "LearningPolicy":
        stopped=mode in ("PAUSED","EMERGENCY_STOP")
        return self.model_copy(update={"operation_mode":mode,"enabled":not stopped,"paused":stopped,
                                       "auto_promote":self.auto_promote if mode!="EMERGENCY_STOP" else False})

    @property
    def new_target(self) -> int:
        return self.minimum_new or {"fast":100,"balanced":300,"max_quality":500}[self.mode]

    @classmethod
    def frozen(cls, data: dict) -> "LearningPolicy":
        """Interpret persisted rounds under the quality gate saved when they started."""
        policy=cls.model_validate(data)
        policy._precision_gate_enabled="max_precision_drop" in data
        return policy


def benchmark_coverage(records: list[dict], objects: int, groups: int) -> dict:
    """Count objects and independent source groups using confirmed boxes per image."""
    counts = Counter()
    sources = defaultdict(set)
    for row in records:
        for name,count in row["ground_truth"].items():
            counts[name] += count
            sources[name].add(row["independent_source_group"])
    return {name: {"objects":counts[name], "groups":len(sources[name]),
                   "sufficient":counts[name]>=objects and len(sources[name])>=groups}
            for name in CLASS_NAMES.values()}


AP = "metrics/mAP50(B)"
AP_STRICT = "metrics/mAP50-95(B)"
RECALL = "metrics/recall(B)"
PRECISION = "metrics/precision(B)"


def round_feedback(jobs: list[dict], model_id: str | None) -> dict:
    """Choose one bounded change using validation and regression decisions only."""
    evidence = []
    for job in jobs:
        gate = job.get("selection_gate") or {}
        roles = gate.get("benchmarks", {})
        if (job.get("experimental") or not job.get("validation_report") or not model_id
                or model_id not in (job.get("evaluation_sha"), job.get("candidate_sha"))
                or not {"regression", "real_validation"} <= roles.keys()):
            continue
        evidence.append((job, gate))
        if len(evidence) == 2:
            break
    result = {"hypothesis": "verified_camera_with_replay", "reason": "initial_or_insufficient_paired_evidence",
              "evidence_rounds": [], "replay": None, "focus_classes": [], "lr_factor": 1.,
              "require_new_sources": False}
    if not evidence:
        return result
    latest, gate = evidence[0]
    result["evidence_rounds"] = [latest["id"]]
    regression = gate["benchmarks"]["regression"]
    caution = set(reason.split(":")[-1] for reason in gate["reasons"]
                  if reason.startswith(("regression:class_ap:", "regression:class_recall:")))
    if caution or any(reason.startswith(("regression:global_ap", "regression:recall")) for reason in gate["reasons"]):
        serious = min((regression["mAP50_gain"], *regression.get("per_class_ap50_gain", {}).values(),
                       *regression.get("per_class_recall_gain", {}).values())) <= -.05
        return {**result, "hypothesis": "preserve_historical_classes", "reason": "observed_historical_regression",
                "replay": "targeted" if caution else "domain", "focus_classes": sorted(caution),
                "require_new_sources": serious}
    stagnant = [job["id"] for job, decision in evidence
                if decision["benchmarks"]["real_validation"]["mAP50_gain"] < job.get("policy", {}).get("min_gain", .005)]
    if len(stagnant) == 2:
        used_lr_trial = any(job.get("parent_sha")==model_id and job.get("fit_attempt")
                            and (job.get("adaptive") or {}).get("hypothesis")=="reduce_learning_rate" for job in jobs)
        if used_lr_trial:
            return {**result,"reason":"bounded_lr_trial_already_used", "evidence_rounds":stagnant,
                    "require_new_sources":True}
        return {**result, "hypothesis": "reduce_learning_rate", "reason": "two_rounds_below_validation_gain",
                "evidence_rounds": stagnant, "lr_factor": .75, "require_new_sources": True}
    return {**result, "reason": "keep_parameters_after_validation_review"}


def diagnose(evaluation: dict | None, feedback: dict) -> dict:
    """Choose a bounded method from validation evidence and completed comparisons."""
    per_class=(evaluation or {}).get("per_class") or {}
    rows=[{"name":label,**{key:metrics.get(key) for key in ("map50","recall","precision")}}
          for label,metrics in per_class.items() if label in CLASS_NAMES.values() and
          isinstance(metrics.get("map50"),(int,float)) and isfinite(metrics["map50"])]
    weak=sorted(rows,key=lambda row:(row["map50"],row["name"]))[:3]
    if feedback.get("replay") or feedback.get("lr_factor",1.)!=1.:
        choice=feedback.get("replay")
        why=feedback["reason"]
    elif weak and max(row["map50"] for row in rows)-weak[0]["map50"]>=.15:
        choice="targeted"
        why="validation_class_gap"
    else:
        choice=None
        why="uniform_replay_until_evidence"
    return {"strategy":choice,"reason":why,"weak_classes":weak,
            "scope":(evaluation or {}).get("scope"),"evidence_rounds":feedback.get("evidence_rounds",[])}


def _number(value: float, limit: float = 1.) -> float:
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not isfinite(value) or not 0<=value<=limit:
        raise ValueError("Invalid evaluation value")
    return float(value)


def evaluate_gate(pairs: dict, baseline: str, candidate: str, policy: LearningPolicy, *, confirmation=False,
                  require_stability=False) -> dict:
    """Require comparable paired reports and preserve each measured class."""
    failures = []
    deltas = {}
    required = ("final_holdout",) if confirmation else ("regression","real_validation")
    for name in required:
        try:
            before, after = pairs[name]["baseline"], pairs[name]["candidate"]
            signature = ("data_sha256","split_fingerprint","split","imgsz","batch","images","evaluation_settings")
            if any(before[key]!=after[key] or not before[key] for key in signature):
                raise ValueError("Incomparable benchmark")
            if before["weights_sha256"]!=baseline or after["weights_sha256"]!=candidate or candidate==baseline:
                raise ValueError("Report identifies a different checkpoint")
            truth = before["ground_truth"]
            if truth!=after["ground_truth"] or set(truth)!=set(CLASS_NAMES.values()):
                raise ValueError("Ground truth does not match")
            if name!="regression" and any(row["objects"]<policy.benchmark_objects or row["groups"]<policy.benchmark_groups
                                           for row in truth.values()):
                raise ValueError("Too few boxes or independent sources for a class")
            for report in (before,after):
                if set(report["per_class"])!=set(CLASS_NAMES.values()) or any(row["objects"]<1 for row in truth.values()):
                    raise ValueError("Missing per-class results")
                matrix = report["confusion_matrix"]
                if len(matrix)!=11 or any(len(row)!=11 or any(type(n) is not int or n<0 for n in row) for row in matrix):
                    raise ValueError("Invalid confusion matrix")
                if any(sum(matrix[prediction][cid] for prediction in range(11))!=truth[cls]["objects"]
                       for cid,cls in CLASS_NAMES.items()):
                    raise ValueError("Confusion matrix ground truth does not match")
                _number(report["metrics"][PRECISION])
                for cls,stats in report["per_class"].items():
                    for metric in ("map50","map50_95","recall","precision"):
                        _number(stats[metric])
                    if stats["instances"]!=truth[cls]["objects"]:
                        raise ValueError("Class instance count does not match")
            delta = {key:_number(after["metrics"][key])-_number(before["metrics"][key]) for key in (AP, AP_STRICT, RECALL, PRECISION)}
            class_delta = {cls:after["per_class"][cls]["map50"]-before["per_class"][cls]["map50"] for cls in truth}
            recall_delta = {cls:after["per_class"][cls]["recall"]-before["per_class"][cls]["recall"] for cls in truth}
            old_latency = _number(before["speed_ms"]["inference"],float("inf"))
            new_latency = _number(after["speed_ms"]["inference"],float("inf"))
            if not old_latency or not new_latency:
                raise ValueError("Missing inference latency")
            if new_latency>max(old_latency*policy.max_latency_ratio,old_latency+1):
                failures.append(name+":latency_regression")
            minimum = policy.min_gain if name=="real_validation" else 0. if confirmation else -policy.max_map_drop
            if delta[AP]+1e-12<minimum or delta[AP_STRICT]<-policy.max_map_drop-1e-12:
                failures.append(name+":global_ap")
            if delta[RECALL]<-policy.max_recall_drop-1e-12:
                failures.append(name+":recall")
            if policy._precision_gate_enabled and delta[PRECISION]<-policy.max_precision_drop-1e-12:
                failures.append(name+":precision")
            stability=pairs[name].get("comparison",{}).get("source_stability")
            if require_stability and name!="regression" and not stable_enough(
                stability or {}, -policy.max_map_drop if confirmation else 0.
            ):
                failures.append(name+":source_level_uncertainty")
            failures.extend(name+":class_ap:"+cls for cls,value in class_delta.items() if value<-policy.max_ap_drop-1e-12)
            failures.extend(name+":class_recall:"+cls for cls,value in recall_delta.items() if value<-policy.max_recall_drop-1e-12)
            if confirmation:
                failures.extend(name+":lost_98_target:"+cls for cls in truth if
                                before["per_class"][cls]["map50"]>=.98>after["per_class"][cls]["map50"])
            minimum_class = min(after["per_class"][cls]["map50"] for cls in truth)
            deltas[name] = {"mAP50_gain":delta[AP],"mAP50_95_gain":delta[AP_STRICT],"recall_gain":delta[RECALL],"precision_gain":delta[PRECISION],
                            "per_class_ap50_gain":class_delta,"per_class_recall_gain":recall_delta,
                            "minimum_candidate_ap50":minimum_class,"inference_ratio":new_latency/old_latency,
                            "all_classes_at_least_98":confirmation and minimum_class>=.98}
        except (KeyError,TypeError,ValueError,ZeroDivisionError) as error:
            failures.append(name+":invalid_evidence:"+str(error))
    return {"passed":not failures,"reasons":failures,"benchmarks":deltas,
            "research_target_met":not failures and confirmation and deltas["final_holdout"]["all_classes_at_least_98"]}
