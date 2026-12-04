"""Check partial-label gradients, protected holdouts and measurable release guards."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from asset_inventory.config import CLASS_NAMES
from scripts.source_aware_training import annotation_coverage,PartialLabelBCE,WorkspaceCachedDataset,SourceAwareTrainer,protected_trainer
from ultralytics.data.dataset import YOLODataset
from scripts.continue_training import select_rows,candidate_gate
from scripts.data.expansion_context import context_labels


class SourceAwareTests(unittest.TestCase):
    def test_rare_score_replay_preserves_known_negative_decisions_without_overriding_positives(self):
        loss=PartialLabelBCE();loss.known=torch.ones((1,10),dtype=torch.bool)
        teacher=torch.full((1,2,10),2.,requires_grad=True)
        loss.teacher_provider=lambda:teacher;loss.replay_weight=1.;loss.protected_replay_classes=(2,6)
        logits=torch.zeros((1,2,10),requires_grad=True)
        targets=torch.zeros_like(logits);targets[0,1,2]=1.
        loss(logits,targets).sum().backward()
        self.assertAlmostEqual(float(logits.grad[0,0,0]),.5)
        self.assertLess(float(logits.grad[0,0,2]),.5)
        self.assertLess(float(logits.grad[0,0,6]),.5)
        self.assertAlmostEqual(float(logits.grad[0,1,2]),-.5)
        self.assertIsNone(teacher.grad)

    def test_protected_unknown_replay_is_not_counted_twice_and_invalid_class_fails(self):
        loss=PartialLabelBCE();loss.known=torch.zeros((1,10),dtype=torch.bool)
        loss.teacher_provider=lambda:torch.full((1,1,10),-2.);loss.replay_weight=1.
        logits=torch.zeros((1,1,10));targets=torch.zeros_like(logits)
        original=loss(logits,targets)
        loss.protected_replay_classes=(2,6)
        self.assertTrue(torch.equal(original,loss(logits,targets)))
        loss.protected_replay_classes=(10,)
        with self.assertRaisesRegex(ValueError,"Invalid protected"):
            loss(logits,targets)

    def test_soft_score_replay_preserves_unknown_predictions_without_overriding_ground_truth(self):
        loss=PartialLabelBCE();loss.known=torch.tensor([[False,False]])
        loss.replay_weight=1.;loss.teacher_provider=lambda:torch.full((1,1,2),-3.)
        logits=torch.zeros((1,1,2),requires_grad=True)
        targets=torch.tensor([[[0.,1.]]]);loss(logits,targets).sum().backward()
        self.assertGreater(logits.grad[0,0,0],0)
        self.assertLess(logits.grad[0,0,1],0)

    def test_matching_teacher_has_zero_unknown_replay_gradient(self):
        loss=PartialLabelBCE();loss.known=torch.tensor([[False]])
        teacher=torch.full((1,1,1),-2.);loss.replay_weight=1.;loss.teacher_provider=lambda:teacher
        logits=teacher.clone().requires_grad_();loss(logits,torch.zeros_like(logits)).sum().backward()
        self.assertAlmostEqual(float(logits.grad.abs().sum()),0.,places=6)

    def test_external_derivative_labels_are_cached_only_in_the_owned_run(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset=WorkspaceCachedDataset.__new__(WorkspaceCachedDataset)
            dataset.workspace_cache=Path(directory)/"cache"
            with patch.object(YOLODataset,"_load_or_scan_cache",return_value=({},False)) as loader:
                dataset._load_or_scan_cache(Path("C:/immutable-source/labels/train.cache"),"digest")
            self.assertEqual(loader.call_args.args[0].parent,dataset.workspace_cache)

    def test_protected_training_zeros_other_class_rows_before_optimizer_step(self):
        trainer_type=protected_trainer(2);trainer=trainer_type.__new__(trainer_type)
        parameter=torch.nn.Parameter(torch.ones((10,3)));parameter.grad=torch.ones_like(parameter)
        trainer.class_parameters=[parameter]
        with patch.object(SourceAwareTrainer,"optimizer_step",return_value=None):trainer.optimizer_step()
        self.assertTrue((parameter.grad[2]==1).all())
        self.assertTrue((parameter.grad[[i for i in range(10) if i!=2]]==0).all())

    def test_context_clips_boxes_and_ignores_absence_of_discarded_partial_objects(self):
        annotations=[{"category":"Computer Box","bbox":[20,20,40,40]},
                     {"category":"Keyboard","bbox":[90,0,60,20]}]
        labels,known=context_labels(annotations,(0,0,100,100))
        self.assertEqual(len(labels),1)
        self.assertEqual(labels[0],(2,.4,.4,.4,.4))
        self.assertFalse(known[4]);self.assertFalse(known[3]);self.assertFalse(known[9])
        row={"image":"copy.jpg","boxes":labels,"negative_annotation_coverage":known}
        self.assertEqual(annotation_coverage(row),known)

    def test_context_does_not_label_an_integrated_laptop_keyboard_as_a_separate_keyboard(self):
        annotations=[{"category":"Laptop","bbox":[10,10,70,70]},
                     {"category":"Keyboard","bbox":[20,40,40,20]},
                     {"category":"Printer","bbox":[80,30,20,50]}]
        labels,known=context_labels(annotations,(0,0,100,100))
        self.assertEqual({row[0] for row in labels},{6})
        self.assertFalse(known[4])

    def test_unknown_negative_has_no_gradient_and_known_negative_is_learned(self):
        loss=PartialLabelBCE();loss.known=torch.tensor([[True,False]])
        logits=torch.zeros((1,2,2),requires_grad=True);targets=torch.zeros_like(logits)
        loss(logits,targets).sum().backward()
        self.assertTrue((logits.grad[:,:,0]>0).all())
        self.assertTrue((logits.grad[:,:,1]==0).all())

    def test_assigned_positive_is_learned_even_if_source_does_not_support_class(self):
        loss=PartialLabelBCE();loss.known=torch.tensor([[False,False]])
        logits=torch.zeros((1,1,2),requires_grad=True);targets=torch.tensor([[[0.,.8]]])
        loss(logits,targets).sum().backward()
        self.assertEqual(logits.grad[0,0,0],0)
        self.assertLess(logits.grad[0,0,1],0)
        loss.known=None
        self.assertGreater(float(loss(logits,torch.zeros_like(logits)).sum().detach()),0)

    def test_unsupported_source_categories_and_truncated_crop_absences_stay_unknown(self):
        row={"source_image":"coco_123.jpg","image":"copy.jpg","boxes":[[1,.5,.5,.2,.2]]}
        mask=annotation_coverage(row)
        self.assertTrue(mask[1]);self.assertTrue(mask[5]);self.assertFalse(mask[2]);self.assertFalse(mask[3])
        crop={**row,"source_kind":"objects365_high_resolution_crop","boxes":[[2,.5,.5,.2,.2]]}
        mask=annotation_coverage(crop)
        self.assertTrue(mask[2]);self.assertFalse(mask[4]);self.assertFalse(mask[3])

    def test_crop_is_admitted_for_train_but_no_heldout_family_or_photo_export_is_counted_twice(self):
        def row(key,split="train",group=None):
            return {"id":key,"source_key":"photo:"+key,"group_id":group or key,"split":split,
                    "image":key+".jpg","source_kind":"objects365_high_resolution_crop","boxes":[[2,.5,.5,.2,.2]]}
        rows=[row("train"),row("val","val"),row("bad",group="held"),{**row("alias"),"source_key":"photo:train"}]
        with tempfile.TemporaryDirectory() as directory,patch("scripts.continue_training.project_path",return_value=Path(directory)/"absent.csv"):
            chosen=select_rows(rows,{"held"},10)
        self.assertEqual(len(chosen),1)
        self.assertEqual(chosen[0]["split"],"train")

    def benchmark(self):
        return {"data_sha256":"d","split_fingerprint":"f","split":"val","imgsz":640,"batch":4,
                "metrics":{"metrics/mAP50(B)":.6,"metrics/mAP50-95(B)":.4,"metrics/precision(B)":.7},
                "per_class":{name:{"map50":.6} for name in CLASS_NAMES.values()}}

    def test_release_requires_worst_class_gain_and_prevents_precision_collapse(self):
        before=self.benchmark();after=deepcopy(before)
        for values in after["per_class"].values():values["map50"]+=.02
        after["metrics"]["metrics/mAP50(B)"]+=.02
        self.assertTrue(candidate_gate(before,after,True)["passed"])
        after["metrics"]["metrics/precision(B)"]-=.02
        self.assertFalse(candidate_gate(before,after,True)["passed"])
        after=deepcopy(before);after["metrics"]["metrics/mAP50(B)"]+=.02
        self.assertFalse(candidate_gate(before,after,True)["passed"])

    def test_test_or_changed_membership_cannot_select_a_model(self):
        for key,value in (("split","test"),("batch",8),("split_fingerprint","changed")):
            changed=self.benchmark();changed[key]=value
            with self.assertRaises(ValueError):candidate_gate(self.benchmark(),changed,True)
        changed=self.benchmark();changed["per_class"]["chair"]["map50"]=float("nan")
        with self.assertRaises(ValueError):candidate_gate(self.benchmark(),changed,True)


if __name__=="__main__":
    unittest.main()
