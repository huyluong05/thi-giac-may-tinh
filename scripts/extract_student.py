"""Save a portable, ordinary YOLO checkpoint without a training-only teacher."""
import argparse
import json

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source, output = project_path(args.weights), project_path(args.output)
    if output.exists():
        raise FileExistsError(output)
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.distill_model import DistillationModel
    loaded = YOLO(str(source))
    wrapped = isinstance(loaded.model, DistillationModel)
    if wrapped:
        loaded.model._remove_feature_hooks()
        loaded.model = loaded.model.student_model
    if loaded.names != CLASS_NAMES:
        raise ValueError("Unexpected class mapping")
    expected = {key: value.detach().cpu().half().clone() if value.is_floating_point() else value.detach().cpu().clone()
                for key, value in loaded.model.state_dict().items()}
    train_args = dict(loaded.ckpt.get("train_args", {}))
    train_args.pop("distill_model", None)
    loaded.ckpt = {"train_args": train_args, "epoch": -1, "optimizer": None, "updates": None,
                   "best_fitness": None}
    output.parent.mkdir(parents=True, exist_ok=True)
    loaded.save(output)
    restored = YOLO(str(output))
    if isinstance(restored.model, DistillationModel):
        raise RuntimeError("Training wrapper survived extraction")
    actual = restored.model.state_dict()
    if actual.keys() != expected.keys() or any(not torch.equal(expected[key], value.detach().cpu().to(expected[key].dtype))
                                             for key, value in actual.items()):
        raise RuntimeError("Student parameters changed beyond checkpoint FP16 serialization")
    report = {"source": str(source), "source_sha256": sha256(source), "was_distillation_wrapper": wrapped,
              "output": str(output), "output_sha256": sha256(output), "student_parameters_preserved": True,
              "teacher_required_for_inference": False}
    output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
