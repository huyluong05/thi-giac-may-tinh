"""Add a stride-four detector inside one ordinary YOLO while protecting the learned branches."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
import yaml
from ultralytics import YOLO

from asset_inventory.config import CLASS_NAMES
from scripts.source_aware_training import SourceAwareTrainer,PartialLabelLoss
from scripts.data.common import sha256
from scripts.data.workflow import write_json,read_json


def parent_key(key: str,old_head: int,new_head: int) -> str:
    """Move the parent's three predictors to P3/P4/P5 slots without changing tensors."""
    prefix=f"model.{old_head}."
    if not key.startswith(prefix):return key
    suffix=key[len(prefix):]
    pieces=suffix.split(".")
    if pieces[0] in ("cv2","cv3"):
        pieces[1]=str(int(pieces[1])+1)
    return f"model.{new_head}."+".".join(pieces)


def build_p2(parent: Path,output: Path,warm_start: bool=False) -> dict:
    """Create a portable four-scale YOLO and verify its original-scale predictions."""
    torch.set_num_threads(2)
    existing=output/"initialization_proof.json"
    if existing.exists():
        proof=read_json(existing)
        if proof["parent_sha256"]!=sha256(parent) or proof.get("warm_start_new_branch",False)!=warm_start or sha256(Path(proof["checkpoint"]))!=proof["sha256"]:
            raise ValueError("Initialization changed; use a new owned run")
        return proof
    original=YOLO(str(parent));source=original.model.float().eval()
    if source.names!=CLASS_NAMES or source.model[-1].nl!=3:
        raise ValueError("Expected the approved three-scale ten-class YOLO11s")
    old_head=len(source.model)-1;configuration=deepcopy(source.yaml)
    configuration["head"].pop()
    configuration["head"].extend([
        [16,1,"nn.Upsample",[None,2,"nearest"]],
        [[-1,2],1,"Concat",[1]],
        [-1,2,"C3k2",[256,False]],
        [[25,16,19,22],1,"Detect",["nc"]],
    ])
    configuration.pop("yaml_file",None)
    output.mkdir(parents=True,exist_ok=True)
    config_path=output/"yolo11s_p2.yaml"
    config_path.write_text(yaml.safe_dump(configuration,sort_keys=False),encoding="utf-8")
    child=YOLO(str(config_path),task="detect",verbose=False);target=child.model.float().eval()
    new_head=len(target.model)-1
    if old_head!=23 or new_head!=26 or target.model[-1].stride.tolist()!=[4.,8.,16.,32.]:
        raise ValueError("Unsupported architecture; do not transfer by guessed indices")
    state=target.state_dict();mapping={key:parent_key(key,old_head,new_head) for key in source.state_dict()}
    for key,value in source.state_dict().items():
        destination=mapping[key]
        if destination not in state or state[destination].shape!=value.shape:
            raise ValueError("Parent tensor cannot be preserved: "+key)
        state[destination]=value.clone()
    target.load_state_dict(state);target.names=dict(CLASS_NAMES)
    if warm_start:
        with torch.no_grad():
            old_neck=source.model[16].state_dict();new_neck=target.model[25].state_dict()
            for key,value in new_neck.items():
                old=old_neck[key]
                if old.shape==value.shape:value.copy_(old)
                elif key=="cv1.conv.weight":
                    # Preserve the two input streams, combining pairs of parent channels.
                    value.copy_(old.reshape(128,2,128,2,1,1).sum(dim=3).reshape_as(value))
                else:raise ValueError("Unexpected new-neck tensor shape")
            for branch in ("cv2","cv3"):
                getattr(target.model[-1],branch)[0].load_state_dict(getattr(source.model[-1],branch)[0].state_dict())
            target.model[-1].cv3[0][-1].bias.sub_(3.)
    errors=[]
    with torch.inference_mode():
        for edge in (320,640):
            generator=torch.Generator().manual_seed(20261107+edge)
            image=torch.rand((1,3,edge,edge),generator=generator)
            old=source(image)[0];new=target(image)[0]
            offset=(edge//4)**2
            error=float((old-new[:,:,offset:]).abs().max())
            if not torch.allclose(old,new[:,:,offset:],rtol=1e-6,atol=1e-5):
                raise ValueError("Original branch predictions changed")
            errors.append({"input_edge":edge,"maximum_absolute_error":error})
    parameters=sum(p.numel() for p in target.parameters());parent_parameters=sum(p.numel() for p in source.parameters())
    if parameters>int(parent_parameters*1.35):raise ValueError("P2 parameter budget exceeded")
    target.criterion=None;target.class_weights=None
    child.ckpt={"train_args":{"task":"detect","model":str(config_path)},"epoch":-1,"optimizer":None,"updates":None}
    checkpoint=output/"initial_p2.pt";child.save(checkpoint)
    restored=YOLO(str(checkpoint)).model
    for key,value in source.state_dict().items():
        if not torch.equal(value.half(),restored.state_dict()[mapping[key]].half()):
            raise ValueError("Serialized P2 model did not retain parent tensors")
    proof={"parent_sha256":sha256(parent),"checkpoint":str(checkpoint),"sha256":sha256(checkpoint),
           "parent_parameters":parent_parameters,"parameters":parameters,"strides":[4,8,16,32],
           "parent_head":old_head,"child_head":new_head,"transferred_tensors":len(mapping),
           "prediction_checks":errors,"single_model":True,"runtime_custom_modules":False,
           "parent_state_mapping":mapping,"trained":False,"target_met":False}
    proof["warm_start_new_branch"]=warm_start
    write_json(output/"initialization_proof.json",proof)
    return proof


class P2OnlyLoss(PartialLabelLoss):
    """Assign training targets to the new P2 branch while the learned predictors stay frozen."""
    def __init__(self,model):
        super().__init__(model)
        self.stride=self.stride[:1]
        self.assigner.stride=self.stride.tolist()
        self.bce.replay_weight=.5

    def __call__(self,preds,batch):
        parsed=self.parse_output(preds)
        features=parsed["feats"][:1];count=features[0].shape[-2]*features[0].shape[-1]
        selected={"feats":features,"boxes":parsed["boxes"][...,:count],"scores":parsed["scores"][...,:count]}
        height,width=features[0].shape[-2]*4,features[0].shape[-1]*4
        native=batch["bboxes"][:,2:]*batch["bboxes"].new_tensor([width,height])
        maximum=2*float(self.stride[0])*(self.reg_max-2)
        keep=(native.max(dim=1).values<=maximum)&(native.min(dim=1).values>=2)
        filtered={**batch,**{key:batch[key][keep] for key in ("batch_idx","cls","bboxes")}}
        p3=parsed["feats"][1];p3_count=p3.shape[-2]*p3.shape[-1]
        teacher=parsed["scores"][...,count:count+p3_count].detach().reshape(
            parsed["scores"].shape[0],self.nc,p3.shape[-2],p3.shape[-1])
        teacher=F.interpolate(teacher,size=features[0].shape[-2:],mode="bilinear",align_corners=False)
        teacher=teacher.flatten(2).permute(0,2,1).contiguous()
        self.bce.teacher_provider=lambda:teacher
        try:
            return super().__call__(selected,filtered)
        finally:
            self.bce.teacher_provider=None


def new_parameter(key: str) -> bool:
    """Identify only the added neck and the new high-resolution predictor."""
    return key.startswith(("model.25.","model.26.cv2.0.","model.26.cv3.0."))


class P2Trainer(SourceAwareTrainer):
    """Train the additional scale, with exact old-tensor restoration after EMA updates."""
    score_replay_weight=0.
    protected_replay_classes: tuple[int,...]=()

    def _setup_train(self):
        super()._setup_train()
        if self.model.model[-1].nl!=4:raise ValueError("P2 trainer requires four detection scales")
        for key,parameter in self.model.named_parameters():parameter.requires_grad_(new_parameter(key))
        self.protected={key:value.detach().clone() for key,value in self.model.state_dict().items() if not new_parameter(key)}
        self.model.criterion=P2OnlyLoss(self.model)

    def _model_train(self):
        super()._model_train()
        for key,module in self.model.named_modules():
            if new_parameter(key+".") and isinstance(module,nn.modules.batchnorm._BatchNorm):module.train()

    def optimizer_step(self):
        super().optimizer_step()
        with torch.no_grad():
            for model in (self.model,self.ema.ema):
                state=model.state_dict()
                for key,value in self.protected.items():state[key].copy_(value)
