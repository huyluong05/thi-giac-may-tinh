"""Require measured tiny-object gains rather than additional unverified boxes."""
from copy import deepcopy
import unittest

from asset_inventory.config import CLASS_NAMES
from scripts.small_object_probe import probe_gate


def baseline():
    per_class={name:{"annotations":3,"matched":1,"predictions":6 if cid==0 else 1,
                     "small_annotations":2 if cid==0 else 1,"small_matched":int(cid<2)} for cid,name in CLASS_NAMES.items()}
    modes={m:{"per_class":deepcopy(per_class)} for m in ("standard","detail")}
    result={"samples_fingerprint":"fixed","confidence":.25,"imgsz":640,"iou":.5,"images":20,"modes":modes}
    refresh(result)
    return result


def refresh(report):
    for mode in report["modes"].values():
        mode["totals"]={key:sum(c[key] for c in mode["per_class"].values()) for key in next(iter(mode["per_class"].values()))}


class SmallProbeGateTests(unittest.TestCase):
    def test_true_small_match_gain_is_accepted(self):
        before=baseline();after=deepcopy(before)
        chair=after["modes"]["detail"]["per_class"]["chair"]
        chair.update(matched=2,small_matched=2);refresh(after)
        self.assertTrue(probe_gate(before,after)["passed"])

    def test_more_boxes_alone_cannot_pass(self):
        before=baseline();after=deepcopy(before)
        after["modes"]["detail"]["per_class"]["chair"]["predictions"]+=20;refresh(after)
        self.assertFalse(probe_gate(before,after)["passed"])

    def test_gain_with_many_unmatched_predictions_is_rejected(self):
        before=baseline();after=deepcopy(before)
        after["modes"]["detail"]["per_class"]["chair"].update(matched=2,small_matched=2,predictions=30);refresh(after)
        self.assertFalse(probe_gate(before,after)["passed"])

    def test_changed_cohort_and_impossible_counts_are_rejected(self):
        before=baseline();after=deepcopy(before);after["samples_fingerprint"]="changed"
        with self.assertRaises(ValueError):probe_gate(before,after)
        after=deepcopy(before);after["detail_tile_size"]=192
        with self.assertRaisesRegex(ValueError,"tile sizes"):probe_gate(before,after)
        after=deepcopy(before);after["device"]="cpu"
        with self.assertRaisesRegex(ValueError,"devices"):probe_gate(before,after)
        after=deepcopy(before);after["modes"]["detail"]["totals"]["matched"]=1000
        with self.assertRaises(ValueError):probe_gate(before,after)


if __name__=="__main__":unittest.main()
