"""Validate grouped uncertainty and reviewed error accounting with controlled inputs."""

import numpy as np
import pytest
import torch

from asset_inventory.config import CLASS_NAMES
from asset_inventory.learning.evaluation_evidence import calibration, source_bootstrap, stable_enough
from asset_inventory.server.services.annotation_quality import review_diagnostics
from scripts.continual_worker import verify_checkpoint_initialization
from scripts.continual_round_report import verify_m0


def test_m0_archive_rechecks_bytes_without_replacing_them(tmp_path):
    from asset_inventory.learning.continual_store import write
    from asset_inventory.learning.dataset_io import sha256

    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"pinned baseline")
    digest = sha256(checkpoint)
    manifest = {"id": "M0", "model_id": digest, "files": {"weights.pt": digest}}
    write(tmp_path / "snapshot.json", manifest)
    assert verify_m0(tmp_path) == verify_m0(tmp_path) == manifest

    checkpoint.write_bytes(b"modified baseline")
    with pytest.raises(ValueError, match="M0 archive evidence changed"):
        verify_m0(tmp_path)
    assert checkpoint.read_bytes() == b"modified baseline"


def test_checkpoint_initialization_rejects_partial_or_random_weights():
    parent = {"weight": torch.tensor([1., 2.]), "counter": torch.tensor(3)}
    initialized = {key: value.clone() for key, value in parent.items()}
    assert verify_checkpoint_initialization(parent, initialized) == 2

    initialized["weight"][0] = 0
    with pytest.raises(ValueError, match="parent tensor: weight"):
        verify_checkpoint_initialization(parent, initialized)

    del initialized["counter"]
    with pytest.raises(ValueError, match="state keys differ"):
        verify_checkpoint_initialization(parent, initialized)


def test_source_bootstrap_matches_groups_and_rejects_unstable_gain():
    truth=np.arange(len(CLASS_NAMES))
    confident=np.full(len(truth),.8)
    false=np.zeros((len(truth),1),dtype=bool)
    true=np.ones((len(truth),1),dtype=bool)
    groups={f"image-{i}":f"source-{i}" for i in range(3)}
    before={name:(false,confident,truth,truth) for name in groups}
    after={name:(true,confident,truth,truth) for name in groups}
    steady=source_bootstrap(before,after,groups,draws=200)
    assert stable_enough(steady,0.)
    stable_same=source_bootstrap(after,after,groups,draws=200)
    assert not stable_enough(stable_same,0.)
    scopes={label:{"groups":3,"objects":3} for label in CLASS_NAMES.values()}
    result=calibration(after,scopes,3,3)
    assert not result["applied"]
    assert all(row["current"]["false_negative"]==row["validation_candidate"]["false_negative"]==0
               for row in result["classes"].values())


def test_reviewed_one_to_one_matching_counts_duplicate_and_wrong_class():
    def box(cid,left,confidence=None,**flags):
        return {"class_id":cid,"bbox":{"x1":left,"x2":left+20,"y1":10,"y2":30},
                **({"confidence":confidence} if confidence is not None else {}),**flags}
    predictions=[box(0,0,.8),box(0,0,.5),box(1,70,.7),box(4,0,.20)]
    truth=[box(0,0),box(2,70,occluded=True),box(8,105,small=True)]
    result=review_diagnostics(predictions,truth,400,300)["counts"]
    assert (result["true_positive"],result["false_positive"],result["false_negative"])==(1,2,2)
    assert result["duplicate_detection"]==result["wrong_class"]==result["occlusion_error"]==1
    assert result["small_object_error"]==2
