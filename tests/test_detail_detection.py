"""Regression checks for partial frame objects, tiled coordinates and faithful box rendering."""
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from ultralytics.engine.results import Results

from asset_inventory.config import CLASS_NAMES
from asset_inventory.vision.boxes import clip_boxes, detail_windows, small_object_windows, restore_tile, suppress_duplicates, merge_views, ViewConsensus
from asset_inventory.vision.cropper import read_image_safe
from asset_inventory.vision.detector import AssetDetector


class DetailDetectionTests(unittest.TestCase):
    def test_weak_extra_object_needs_two_views_without_averaging_its_box(self):
        tracker=ViewConsensus(.5)
        first=np.array([[10,10,30,30,.4,0]],np.float32)
        tracker.add(first)
        self.assertEqual(len(tracker.confirmed()),0)
        second=np.array([[11,10,31,30,.5,0]],np.float32)
        tracker.add(second)
        np.testing.assert_allclose(tracker.confirmed(),second)

    def test_same_view_duplicates_cannot_supply_confirmation_and_classes_are_separate(self):
        tracker=ViewConsensus(.5)
        tracker.add(np.array([[10,10,30,30,.4,0],[10,10,30,30,.5,0],[10,10,30,30,.8,1]],np.float32))
        actual=tracker.confirmed()
        self.assertEqual(len(actual),1)
        self.assertEqual(actual[0,5],1)
        self.assertEqual(tracker.votes.tolist(),[1,1])

    def test_native_tiles_cover_large_images_with_overlap_and_a_bounded_budget(self):
        for width,height in ((1920,950),(6000,4000),(20000,100),(100,20000)):
            windows=small_object_windows(width,height)
            self.assertGreater(len(windows),1)
            self.assertLessEqual(len(windows),48)
            for x in np.linspace(0,width-1,31):
                for y in np.linspace(0,height-1,19):
                    self.assertTrue(any(a<=x<c and b<=y<d for a,b,c,d in windows))
            self.assertTrue(all(0<=a<c<=width and 0<=b<d<=height for a,b,c,d in windows))
        self.assertEqual(small_object_windows(200,100),[])
        self.assertEqual(small_object_windows(4000,40),[])
        with self.assertRaises(ValueError):
            small_object_windows(0,900)

    def test_more_than_300_separate_objects_across_all_ten_classes_are_retained(self):
        rows=np.array([[i*4,10,i*4+2,12,.8,i%10] for i in range(370)],dtype=np.float32)
        actual=merge_views(np.empty((0,6),np.float32),rows,.5)
        self.assertEqual(len(actual),370)
        self.assertEqual(set(actual[:,5]),set(range(10)))
        self.assertEqual(len(merge_views(np.empty((0,6),np.float32),rows,.5,limit=350)),350)

    def test_invalid_detection_capacity_is_rejected_before_loading_a_model(self):
        for limit in (0,True,1.5,10001):
            with self.assertRaises(ValueError):
                AssetDetector("missing.pt",max_detections=limit)

    def test_invalid_detail_tile_size_is_rejected_before_loading_a_model(self):
        for edge in (0,True,32,1025,192.5):
            with self.assertRaises(ValueError):
                AssetDetector("missing.pt",detail_tile_size=edge)

    def test_per_view_detection_limit_is_passed_to_the_model(self):
        calls=[]
        def predict(**kwargs):
            calls.append(kwargs)
            rows=[[i*4,10,i*4+2,12,.8,i%10] for i in range(370)]
            return [Results(kwargs["source"],path="image.jpg",names=CLASS_NAMES,boxes=torch.tensor(rows))]
        detector=self.make_detector(predict)
        result=detector.detect(np.zeros((80,1600,3),np.uint8),retain_raw=False)
        self.assertEqual(result["total"],370)
        self.assertEqual(calls[0]["max_det"],3000)

    def test_clip_retains_small_visible_frame_fragment_and_removes_invalid_rows(self):
        rows=np.array([[-20,-3,4,8,.8,0],[101,2,110,9,.8,0],[0,0,10,10,float("nan"),0],[0,0,10,10,.8,1.5]])
        actual=clip_boxes(rows,100,60)
        np.testing.assert_allclose(actual,[[0,0,4,8,.8,0]])

    def test_crop_windows_include_all_frame_corners_and_have_bounded_cost(self):
        windows=detail_windows(4032,3024)
        self.assertEqual(len(windows),5)
        for x,y in ((0,0),(4031,0),(0,3023),(4031,3023)):
            self.assertTrue(any(a<=x<c and b<=y<d for a,b,c,d in windows))
        self.assertEqual(detail_windows(40,40),[])

    def test_original_frame_edge_is_kept_while_artificial_seam_fragment_is_rejected(self):
        rows=np.array([[-5,10,20,35,.9,0],[118,10,120,35,.9,0]])
        actual=restore_tile(rows,(0,0,120,60),200,100)
        np.testing.assert_allclose(actual,[[0,10,20,35,.9,0]])
        self.assertEqual(len(restore_tile(np.array([[0,8,20,35,.9,0]]),(80,40,200,100),200,100)),0)

    def test_tile_coordinates_are_restored_without_padding(self):
        actual=restore_tile(np.array([[10,8,30,35,.9,0]]),(80,40,200,100),200,100)
        np.testing.assert_allclose(actual,[[90,48,110,75,.9,0]])

    def test_nms_selects_actual_box_and_preserves_overlapping_different_classes(self):
        rows=np.array([[10,10,30,30,.8,0],[9,9,29,29,.9,0],[10,10,30,30,.7,1]],dtype=np.float32)
        result=suppress_duplicates(rows,.5)
        np.testing.assert_allclose(result,rows[[1,2]])

    def test_extra_views_cannot_replace_existing_box_with_higher_confidence_inaccurate_box(self):
        base=np.array([[10,10,30,30,.7,0]],dtype=np.float32)
        extra=np.array([[9,9,29,29,.9,0],[60,60,80,80,.8,0]],dtype=np.float32)
        actual=merge_views(base,extra,.5)
        np.testing.assert_allclose(actual,np.concatenate((base,extra[1:])))

    def make_detector(self, callback):
        detector=AssetDetector.__new__(AssetDetector)
        detector.confidence=.25;detector.imgsz=640;detector.device="cpu";detector.half=False
        detector._lock=RLock()
        detector.model=SimpleNamespace(names=CLASS_NAMES,predict=callback)
        return detector

    def test_detail_finds_target_from_crop_and_keeps_raw_json_coordinates_identical(self):
        calls=[]
        def predict(**kwargs):
            calls.append(kwargs)
            source=kwargs["source"][0] if isinstance(kwargs["source"],list) else kwargs["source"]
            # Base view, higher resolution, then four corners and center.
            rows=[[10,8,30,35,.9,0]] if len(calls)==6 else []
            return [Results(source,path="image.jpg",names=CLASS_NAMES,boxes=torch.tensor(rows,dtype=torch.float32).reshape(-1,6))]
        detector=self.make_detector(predict)
        result=detector.detect(np.zeros((100,200,3),dtype=np.uint8),detail=True)
        self.assertEqual(len(calls),7)
        self.assertTrue(all(c["conf"]==.25 for c in calls))
        self.assertEqual(result["total"],1)
        self.assertEqual(result["detections"][0]["bbox"],{"x1":90.,"y1":48.,"x2":110.,"y2":75.})
        np.testing.assert_allclose(result["_raw_result"].boxes.xyxy,[[90,48,110,75]])

    def test_empty_predictions_and_batch_detail_do_not_keep_raw_images(self):
        calls=[]
        def predict(**kwargs):
            calls.append(kwargs)
            sources=kwargs["source"] if isinstance(kwargs["source"],list) else [kwargs["source"]]
            return [Results(source,path="image.jpg",names=CLASS_NAMES,boxes=torch.empty((0,6))) for source in sources]
        detector=self.make_detector(predict)
        images=[np.zeros((100,200,3),np.uint8) for _ in range(2)]
        results=list(detector.detect_many(images,detail=True,batch_size=8))
        self.assertEqual(len(calls),14)
        self.assertTrue(all(r["total"]==0 and "_raw_result" not in r for r in results))

    def test_serialized_result_is_drawn_without_reinference_or_box_expansion(self):
        detector=AssetDetector.__new__(AssetDetector)
        image=np.zeros((60,80,3),np.uint8)
        result={"detections":[{"class_id":0,"class_name":"chair","confidence":.9,
                               "bbox":{"x1":5,"y1":18,"x2":10,"y2":25}}]}
        with tempfile.TemporaryDirectory() as folder, patch.object(detector,"detect",side_effect=AssertionError("Unexpected model call")):
            path=Path(folder)/"result.png"
            detector.save_result_image(image,path,result)
            actual=read_image_safe(path)
            self.assertTrue(actual[18,5].any())
            self.assertFalse(actual[24,4].any())
            self.assertFalse(actual[24,10].any())
            self.assertFalse(image.any())


if __name__=="__main__":
    unittest.main()
