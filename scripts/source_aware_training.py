"""Training-only partial-label loss and portable student extraction for standard YOLO."""
from __future__ import annotations

from pathlib import Path
import math
import hashlib
import weakref
import re
from copy import copy

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.torch_utils import unwrap_model
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.build import get_split_fraction

from asset_inventory.config import CLASS_NAMES
from scripts.train_per_class import output_keys


class WorkspaceCachedDataset(YOLODataset):
    """Keep label caches beside the run even when derivative images are read from another drive."""
    def __init__(self,*args,cache_root: Path,**kwargs):
        self.workspace_cache=cache_root
        super().__init__(*args,**kwargs)

    def _load_or_scan_cache(self,cache_path: Path,cache_hash: str):
        self.workspace_cache.mkdir(parents=True,exist_ok=True)
        destination=self.workspace_cache/(hashlib.sha256(cache_hash.encode()).hexdigest()+".cache")
        return super()._load_or_scan_cache(destination,cache_hash)


def annotation_coverage(row: dict) -> list[bool]:
    """Learn annotated positives; do not invent negatives for unsupported source classes."""
    explicit=row.get("negative_annotation_coverage")
    if explicit is not None:
        if len(explicit)!=10 or any(not isinstance(value,bool) for value in explicit):
            raise ValueError("Invalid explicit negative annotation coverage")
        return list(explicit)
    known={int(box[0]) for box in row["boxes"]}
    kind=row.get("source_kind","")
    filename=Path(row.get("source_image",row["image"])).name.lower()
    if "objects365" in kind:
        # Crops may have withheld truncated secondary boxes: absence is unknown.
        if "crop" not in kind:
            known.update((0,1,2,4,5,6,7,8))
    elif filename.startswith("coco_"):
        # COCO's dining-table category does not exhaust all project table types.
        known.update((0,4,5))
    elif filename.startswith("ewaste_"):
        known.update((2,3,4,5,6,7,8))
    return [cid in known for cid in CLASS_NAMES]


def reviewed_negative_coverage(row: dict) -> list[bool]:
    """Allow negative corrections only for explicitly reviewed, complete class scopes."""
    classes = row.get("reviewed_exhaustive_classes", [])
    result = [False]*10
    if not classes:
        return result
    evidence = row.get("exhaustive_visual_review", {})
    if (not isinstance(classes, list) or len(set(classes)) != len(classes)
            or any(type(cid) is not int or cid not in (0, 1, 3, 9) for cid in classes)
            or evidence.get("reviewer") != "assistant_full_scene_review_not_human_certification"
            or any(not re.fullmatch(r"[0-9a-f]{64}", str(evidence.get(key, "")))
                   for key in ("decision_sha256", "source_manifest_sha256"))):
        raise ValueError("Invalid exhaustive-negative review evidence")
    known = annotation_coverage(row)
    for cid in classes:
        if not known[cid]:
            raise ValueError("A reviewed negative cannot override unknown annotation coverage")
        result[cid] = True
    return result


class PartialLabelBCE(nn.Module):
    """Ignore unknown negative class targets while retaining every assigned positive."""
    def __init__(self) -> None:
        super().__init__()
        self.known: torch.Tensor | None=None
        self.teacher_provider=None
        self.replay_weight=0.
        self.protected_replay_classes: tuple[int,...]=()
        self.reviewed_negative: torch.Tensor | None=None
        self.exclusive_positive_anchors = False

    def forward(self, scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss=F.binary_cross_entropy_with_logits(scores,targets,reduction="none")
        if self.known is None:
            return loss
        mask=self.known.to(device=scores.device,dtype=torch.bool).unsqueeze(1)
        reviewed = getattr(self, "reviewed_negative", None)
        if reviewed is not None:
            if reviewed.dtype != torch.bool or reviewed.shape != self.known.shape:
                raise ValueError("Invalid reviewed-negative batch shape or dtype")
            reviewed = reviewed.to(device=scores.device).unsqueeze(1)
            if (reviewed & ~mask).any():
                raise ValueError("Reviewed negative targets must have known annotation coverage")
        foreground=(targets>0).any(dim=-1,keepdim=True)
        exclusive=getattr(self,"exclusive_positive_anchors",False)
        supervised=loss*(mask | (foreground if exclusive else targets>0)).to(loss.dtype)
        if self.replay_weight and self.teacher_provider is not None:
            teacher=self.teacher_provider().detach().to(device=scores.device,dtype=scores.dtype)
            if teacher.shape!=scores.shape:raise ValueError("Teacher/student anchor scores differ")
            probabilities=teacher.sigmoid()
            cross=F.binary_cross_entropy_with_logits(scores,probabilities,reduction="none")
            entropy=F.binary_cross_entropy_with_logits(teacher,probabilities,reduction="none")
            # Soft consistency is a regularizer, never a generated annotation.
            unknown=(~mask) & (targets<=0)
            if self.protected_replay_classes:
                if any(isinstance(cid,bool) or not isinstance(cid,int) or not 0<=cid<scores.shape[-1] for cid in self.protected_replay_classes):
                    raise ValueError("Invalid protected score-replay class")
                protected=torch.zeros_like(mask)
                protected[:,:,list(self.protected_replay_classes)]=True
                # Preserve rare-class decisions on all negative anchors; real assigned positives always win.
                unknown=unknown | (protected & (targets<=0))
            if reviewed is not None:
                # A verified absence must be learnable even if the old teacher hallucinates an object.
                unknown = unknown & ~reviewed
            if exclusive:
                # An assigned object has one of the ten mutually exclusive classes.
                # Unknown background stays unknown, but a teacher's wrong alternative
                # class must not override a real positive annotation at this anchor.
                unknown = unknown & ~foreground
            supervised=supervised+self.replay_weight*(cross-entropy).clamp_min(0)*unknown.to(loss.dtype)
        return supervised


class PartialLabelLoss(v8DetectionLoss):
    """Apply source coverage only when a training batch supplies it."""
    def __init__(self,model: nn.Module) -> None:
        super().__init__(model)
        self.bce=PartialLabelBCE()

    def __call__(self,preds,batch):
        self.bce.known=batch.get("annotation_coverage")
        self.bce.reviewed_negative=batch.get("reviewed_negative_coverage")
        try:
            return super().__call__(preds,batch)
        finally:
            self.bce.known=None
            self.bce.reviewed_negative=None


class SourceAwareTrainer(DetectionTrainer):
    """Fine-tune shared features with source masks, stable BN and worst-class selection."""
    coverage: dict[str,list[bool]]={}
    epoch_observer=None
    score_replay_weight=0.
    protected_replay_classes: tuple[int,...]=()
    reviewed_coverage: dict[str,list[bool]]={}
    exclusive_positive_anchors = False

    def build_dataset(self,img_path,mode="train",batch=None):
        stride=max(int(unwrap_model(self.model).stride.max()),32)
        return WorkspaceCachedDataset(img_path=img_path,imgsz=self.args.imgsz,batch_size=batch,
                   augment=mode=="train",hyp=copy(self.args),rect=self.args.rect or mode=="val",
                   cache=None,single_cls=False,stride=stride,pad=0. if mode=="train" else .5,
                   prefix=mode+": ",task="detect",classes=self.args.classes,data=self.data,
                   fraction=get_split_fraction(self.args.fraction,mode),cache_root=self.save_dir/"label_cache")

    def _setup_train(self):
        if any(getattr(self.args,key,0) for key in ("mosaic","mixup","cutmix")):
            raise ValueError("Cross-image augmentations require union-aware annotation masks")
        super()._setup_train()
        model=unwrap_model(self.model)
        student=getattr(model,"student_model",model)
        student.criterion=PartialLabelLoss(student)
        student.criterion.bce.exclusive_positive_anchors=self.exclusive_positive_anchors
        if self.score_replay_weight:
            if not hasattr(model,"_teacher_feats"):
                raise ValueError("Score replay requires a frozen training teacher")
            reference=weakref.ref(model)
            def teacher_scores():
                wrapped=reference()
                head=wrapped._teacher_feats[wrapped.feats_idx[-1]]
                return wrapped.decouple_outputs(head,branch="one2many")["scores"].permute(0,2,1).contiguous()
            student.criterion.bce.teacher_provider=teacher_scores
            student.criterion.bce.replay_weight=self.score_replay_weight
            student.criterion.bce.protected_replay_classes=self.protected_replay_classes
        elif self.protected_replay_classes:
            raise ValueError("Protected score replay requires a frozen training teacher")

    def _model_train(self):
        super()._model_train()
        # Preserve running statistics across real scenes and padded object crops.
        for module in self.model.modules():
            if isinstance(module,nn.modules.batchnorm._BatchNorm):
                module.eval()

    def preprocess_batch(self,batch: dict) -> dict:
        batch=super().preprocess_batch(batch)
        filenames=[Path(name).stem for name in batch["im_file"]]
        missing=[name for name in filenames if name not in self.coverage]
        if missing:
            raise ValueError("Training image has no annotation provenance: "+str(missing[:3]))
        batch["annotation_coverage"]=torch.tensor([self.coverage[name] for name in filenames],device=self.device,dtype=torch.bool)
        if self.reviewed_coverage:
            reviewed=[self.reviewed_coverage.get(name, [False]*10) for name in filenames]
            if any(any(row) for row in reviewed):
                batch["reviewed_negative_coverage"]=torch.tensor(reviewed,device=self.device,dtype=torch.bool)
        return batch

    def validate(self):
        previous=self.best_fitness
        metrics,_=super().validate()
        if metrics is None:
            return None,None
        box=self.validator.metrics.box
        scores={CLASS_NAMES[int(cid)]:float(value) for cid,value in zip(box.ap_class_index,box.ap50)}
        if set(scores)!=set(CLASS_NAMES.values()) or not all(math.isfinite(v) for v in scores.values()):
            raise ValueError("Validation must measure all ten classes")
        floor=min(scores.values())
        fitness=.5*floor+.5*sum(scores.values())/len(scores)
        self.best_fitness=max(previous if previous is not None else -1,fitness)
        metrics["goal/min_AP50"]=floor
        if self.epoch_observer is not None:
            self.epoch_observer(self.epoch+1,scores,fitness)
        # Reaching a validation goal triggers review, never a test certification.
        if floor>=.98:
            self.stop=True
        return metrics,fitness


def protected_trainer(cid: int):
    """Train a single class row with partial-label coverage and otherwise frozen parameters."""
    class ProtectedTrainer(SourceAwareTrainer):
        score_replay_weight=0.
        protected_replay_classes: tuple[int,...]=()
        reviewed_coverage: dict[str,list[bool]]={}
        exclusive_positive_anchors = False
        def build_dataset(self,img_path,mode="train",batch=None):
            stride=max(int(unwrap_model(self.model).stride.max()),32)
            return WorkspaceCachedDataset(img_path=img_path,imgsz=self.args.imgsz,batch_size=batch,
                       augment=mode=="train",hyp=copy(self.args),rect=self.args.rect or mode=="val",
                       cache=None,single_cls=False,stride=stride,pad=0. if mode=="train" else .5,
                       prefix=mode+": ",task="detect",classes=self.args.classes,data=self.data,
                       fraction=get_split_fraction(self.args.fraction,mode),cache_root=self.save_dir/"label_cache")

        def _setup_train(self):
            super()._setup_train()
            keys=set(output_keys(self.model));self.class_parameters=[]
            for key,parameter in self.model.named_parameters():
                parameter.requires_grad_(key in keys)
                if key in keys:self.class_parameters.append(parameter)
            if len(self.class_parameters)!=6 or any(g.get("weight_decay",0)!=0 for g in self.optimizer.param_groups):
                raise ValueError("Protected row training requires six output tensors and zero weight decay")

        def optimizer_step(self):
            protected=[index for index in CLASS_NAMES if index!=cid]
            for parameter in self.class_parameters:
                if parameter.grad is not None:parameter.grad[protected]=0
            super().optimizer_step()

        def validate(self):
            previous=self.best_fitness
            metrics,_=DetectionTrainer.validate(self)
            box=self.validator.metrics.box;indices=list(map(int,box.ap_class_index))
            if cid not in indices:raise ValueError("Target class absent from validation")
            _,_,ap50,ap95=box.class_result(indices.index(cid));fitness=float(ap50)+1e-7*float(ap95)
            if not math.isfinite(fitness):raise ValueError("Invalid target AP50")
            self.best_fitness=max(previous if previous is not None else -1,fitness)
            metrics["target/AP50"]=float(ap50)
            if self.epoch_observer is not None:
                self.epoch_observer(self.epoch+1,{CLASS_NAMES[int(c)]:float(v) for c,v in zip(box.ap_class_index,box.ap50)},fitness)
            if ap50>=.98:self.stop=True
            return metrics,fitness
    return ProtectedTrainer


def export_student(source: Path,destination: Path) -> str:
    """Strip teacher, feature hooks and loss; verify an ordinary ten-class checkpoint."""
    from ultralytics import YOLO
    from ultralytics.nn.distill_model import DistillationModel
    from scripts.data.common import sha256
    loaded=YOLO(str(source))
    if isinstance(loaded.model,DistillationModel):
        loaded.model._remove_feature_hooks()
        loaded.model=loaded.model.student_model
    if loaded.names!=CLASS_NAMES:
        raise ValueError("Class names changed")
    loaded.model.criterion=None
    loaded.model.class_weights=None
    expected={key:value.detach().cpu().half().clone() if value.is_floating_point() else value.detach().cpu().clone()
              for key,value in loaded.model.state_dict().items()}
    args=dict(loaded.ckpt.get("train_args",{}));args.pop("distill_model",None)
    loaded.ckpt={"train_args":args,"optimizer":None,"epoch":-1,"best_fitness":None,"updates":None}
    loaded.save(destination)
    restored=YOLO(str(destination))
    if isinstance(restored.model,DistillationModel) or getattr(restored.model,"criterion",None) is not None:
        raise RuntimeError("Training-only components survived export")
    actual=restored.model.state_dict()
    if actual.keys()!=expected.keys() or any(not torch.equal(value,actual[key].cpu().to(value.dtype)) for key,value in expected.items()):
        raise RuntimeError("Export changed student parameters")
    return sha256(destination)
