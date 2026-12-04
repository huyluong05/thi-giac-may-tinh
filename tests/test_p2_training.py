"""Verify scale isolation: new small-object gradients cannot change existing predictions."""
from types import SimpleNamespace
import unittest

import torch
from ultralytics.nn.tasks import DetectionModel

from scripts.p2_training import P2OnlyLoss,new_parameter,parent_key


class P2TrainingTests(unittest.TestCase):
    def test_parent_head_mapping_and_new_parameter_boundary(self):
        self.assertEqual(parent_key("model.23.cv3.2.2.bias",23,26),"model.26.cv3.3.2.bias")
        self.assertEqual(parent_key("model.4.cv1.conv.weight",23,26),"model.4.cv1.conv.weight")
        self.assertTrue(new_parameter("model.26.cv3.0.2.bias"))
        self.assertFalse(new_parameter("model.26.cv3.1.2.bias"))

    def test_p2_only_loss_gives_gradients_only_to_new_prediction_anchors(self):
        # Minimal model carrying the same loss metadata, without requiring a checkpoint fixture.
        head=SimpleNamespace(stride=torch.tensor([4.,8.,16.,32.]),nc=10,reg_max=16)
        model=torch.nn.Linear(1,1);model.model=[head];model.args=SimpleNamespace(box=7.5,cls=.5,dfl=1.5)
        criterion=P2OnlyLoss(model)
        box=torch.zeros((1,64,85),requires_grad=True)
        scores=torch.full((1,10,85),-3.,requires_grad=True)
        predictions={"boxes":box,"scores":scores,"feats":[torch.zeros(1,4,8,8),torch.zeros(1,4,4,4),torch.zeros(1,4,2,2),torch.zeros(1,4,1,1)]}
        batch={"batch_idx":torch.tensor([0.]),"cls":torch.tensor([[0.]]),"bboxes":torch.tensor([[.5,.5,.4,.4]]),"annotation_coverage":torch.ones((1,10),dtype=torch.bool)}
        loss,_=criterion(predictions,batch)
        loss.sum().backward()
        self.assertTrue(torch.isfinite(loss).all())
        self.assertGreater(float(scores.grad[...,:64].abs().sum()),0.)
        self.assertEqual(float(scores.grad[...,64:].abs().sum()),0.)
        self.assertEqual(float(box.grad[...,64:].abs().sum()),0.)

    def test_large_objects_are_not_assigned_to_the_small_object_branch(self):
        head=SimpleNamespace(stride=torch.tensor([4.,8.,16.,32.]),nc=10,reg_max=16)
        model=torch.nn.Linear(1,1);model.model=[head];model.args=SimpleNamespace(box=7.5,cls=.5,dfl=1.5)
        criterion=P2OnlyLoss(model)
        boxes=torch.zeros(1,64,5440,requires_grad=True);scores=torch.full((1,10,5440),-3.,requires_grad=True)
        predictions={"boxes":boxes,"scores":scores,"feats":[torch.zeros(1,4,64,64),torch.zeros(1,4,32,32),torch.zeros(1,4,16,16),torch.zeros(1,4,8,8)]}
        batch={"batch_idx":torch.tensor([0.]),"cls":torch.tensor([[0.]]),"bboxes":torch.tensor([[.5,.5,.8,.8]]),"annotation_coverage":torch.ones(1,10,dtype=torch.bool)}
        loss,_=criterion(predictions,batch);loss.sum().backward()
        self.assertTrue(torch.all(scores.grad[0,0,:4096]>0))
        self.assertEqual(float(boxes.grad.abs().sum()),0.)
        self.assertEqual(len(batch["bboxes"]),1)

    def test_unknown_background_is_regularized_against_frozen_parent_scores(self):
        head=SimpleNamespace(stride=torch.tensor([4.,8.,16.,32.]),nc=10,reg_max=16)
        model=torch.nn.Linear(1,1);model.model=[head];model.args=SimpleNamespace(box=7.5,cls=.5,dfl=1.5)
        criterion=P2OnlyLoss(model)
        boxes=torch.zeros(1,64,85,requires_grad=True)
        values=torch.cat((torch.zeros(1,10,64),torch.full((1,10,21),-6.)),dim=-1).requires_grad_()
        predictions={"boxes":boxes,"scores":values,"feats":[torch.zeros(1,4,8,8),torch.zeros(1,4,4,4),torch.zeros(1,4,2,2),torch.zeros(1,4,1,1)]}
        batch={"batch_idx":torch.empty(0),"cls":torch.empty(0,1),"bboxes":torch.empty(0,4),"annotation_coverage":torch.zeros(1,10,dtype=torch.bool)}
        loss,_=criterion(predictions,batch);loss.sum().backward()
        self.assertGreater(float(values.grad[...,:64].sum()),0.)
        self.assertEqual(float(values.grad[...,64:].abs().sum()),0.)
        self.assertIsNone(criterion.bce.teacher_provider)


if __name__=="__main__":unittest.main()
