"""Verify real-photo quotas, split protection and immutable copying for dataset expansion."""
from __future__ import annotations

from pathlib import Path
import io
import json
import random
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

from PIL import Image

from scripts.data.common import sha256
from scripts.data.expand_dataset_5000 import add_record, atomic_copy, connect, original_key, quarantine, quota_statistics
from scripts.data.workflow import write_json
from scripts.data.expansion_ingest import SourceIndex, admit, choose_split, photo_quality
from scripts.data.expansion_objects365 import verify_mirror_row, read_bundle
from scripts.data.verify_expansion_5000 import split_findings, verify_pair, perceptual_findings, protected_artifact_findings
from scripts.data.expansion_review import withhold
from scripts.data.expansion_control import initialized_storage, publisher_lock
from scripts.data.expansion_holdouts import freeze, refine_presence


def record(identifier: str,source: str,split: str="train",group: str="family") -> dict:
    """Make a source-labeled fixture with one class and no augmentation."""
    return {"id":identifier,"source_key":source,"group_id":group,"split":split,
            "image":identifier+".jpg","label":identifier+".txt","image_sha256":"i"+identifier,
            "label_sha256":"l"+identifier,"boxes":[(2,.5,.5,.4,.4)]}


class Expansion5000Tests(unittest.TestCase):
    def test_registered_release_requires_matching_runtime_and_preserved_dataset_phase_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"models").mkdir();(root/"backups/releases").mkdir(parents=True)
            runtime=root/"models/best_asset_model.pt";runtime.write_bytes(b"new")
            write_json(root/"models/registry.json",{"default_model":"models/best_asset_model.pt","sha256":sha256(runtime)})
            missing=protected_artifact_findings(root)
            self.assertTrue(missing["runtime_model_matches_registry"])
            self.assertFalse(missing["dataset_phase_baseline_model_preserved"])
            backup=root/"backups/releases/best_asset_model_old.pt";backup.write_bytes(b"old")
            real_sha256=sha256
            def digest(path):
                return "b4fcf2b0dbb1ecdb7ecfb7dd72a9b784ba73328500c7d0e12f07775e5b28d0a4" if path==backup else real_sha256(path)
            with patch("scripts.data.verify_expansion_5000.sha256",side_effect=digest):
                self.assertTrue(protected_artifact_findings(root)["dataset_phase_baseline_model_preserved"])
            runtime.write_bytes(b"unregistered replacement")
            self.assertFalse(protected_artifact_findings(root)["runtime_model_matches_registry"])

    def test_bundle_timeout_resumes_exact_saved_offset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            partial=Path(directory)/"bundle.partial"
            first=MagicMock();first.__enter__.return_value=first
            first.status=200;first.headers={};first.read.side_effect=[b"ab",TimeoutError("interrupted")]
            second=MagicMock();second.__enter__.return_value=second
            second.status=206;second.headers={"Content-Range":"bytes 2-4/5"};second.read.side_effect=[b"cde",b""]
            with patch("scripts.data.expansion_objects365.urllib.request.urlopen",side_effect=[first,second]) as opened, patch("scripts.data.expansion_objects365.time.sleep"):
                self.assertEqual(read_bundle("https://public.example/bundle",partial,5),5)
                self.assertEqual(opened.call_args_list[1].args[0].get_header("Range"),"bytes=2-")
            self.assertEqual(partial.read_bytes(),b"abcde")

    def test_unverified_resume_response_preserves_existing_partial(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            partial=Path(directory)/"bundle.partial";partial.write_bytes(b"ab")
            response=MagicMock();response.__enter__.return_value=response
            response.status=200;response.headers={}
            with patch("scripts.data.expansion_objects365.urllib.request.urlopen",return_value=response):
                with self.assertRaisesRegex(ValueError,"verified resume range"):
                    read_bundle("https://public.example/bundle",partial,5)
            self.assertEqual(partial.read_bytes(),b"ab")

    def test_long_server_retry_after_pauses_instead_of_retrying_early(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            error=urllib.error.HTTPError("https://public.example/bundle",429,"busy",{"Retry-After":"120"},None)
            with patch("scripts.data.expansion_objects365.urllib.request.urlopen",side_effect=error) as opened, patch("scripts.data.expansion_objects365.time.sleep") as slept:
                with self.assertRaises(urllib.error.HTTPError):
                    read_bundle("https://public.example/bundle",Path(directory)/"bundle.partial",5)
                self.assertEqual(opened.call_count,1);slept.assert_not_called()

    def test_group_refinement_corrects_overfilled_fresh_holdouts_by_class_presence(self) -> None:
        rows=[{"group_id":f"c{cid}_{number}","boxes":[(cid,.5,.5,.4,.4)],
               "split":"train" if number<12 else "val" if number<16 else "test"}
              for cid in range(10) for number in range(20)]
        target=refine_presence(rows)
        for cid in range(10):
            actual={split:sum(target[r["group_id"]]==split for r in rows if r["boxes"][0][0]==cid) for split in ("train","val","test")}
            self.assertEqual(actual,{"train":16,"val":2,"test":2})

    def test_new_photos_keep_fresh_holdouts_even_if_legacy_quota_is_full(self) -> None:
        results={choose_split(f"new_photo_{i}",{3},{},{"seed":20261105}) for i in range(100)}
        self.assertEqual(results,{"train","val","test"})

    def test_perceptual_verification_catches_different_photos_across_splits(self) -> None:
        rows=[{**record("first","photo_a"),"source_phash":"0123456789abcdef"},
              {**record("second","photo_b","test","other"),"source_phash":"0123456789abcdee"}]
        self.assertEqual(perceptual_findings(rows)[0]["hamming_distance"],1)

    def test_fresh_stratification_is_idempotent_and_leaves_baseline_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            storage=Path(directory).resolve()
            database=connect(storage/"inventory.sqlite")
            baseline=None
            for cid in range(10):
                for number in range(10):
                    identifier=f"c{cid}_{number}"
                    image=storage/"images/train"/(identifier+".jpg")
                    label=storage/"labels/train"/(identifier+".txt")
                    image.parent.mkdir(parents=True,exist_ok=True);label.parent.mkdir(parents=True,exist_ok=True)
                    image.write_bytes(identifier.encode());label.write_text(f"{cid} .5 .5 .4 .4\n")
                    row={**record(identifier,identifier,group=identifier),"boxes":[(cid,.5,.5,.4,.4)],
                         "image":str(image),"label":str(label),"image_sha256":sha256(image),"label_sha256":sha256(label),
                         "expanded_pool_origin":"new_test_source"}
                    add_record(database,row)
            base_image=storage/"images/train/baseline.jpg";base_label=storage/"labels/train/baseline.txt"
            base_image.write_bytes(b"baseline source copy");base_label.write_text("2 .5 .5 .4 .4\n")
            baseline={**record("baseline","baseline",group="base_group"),"image":str(base_image),"label":str(base_label),
                      "image_sha256":sha256(base_image),"label_sha256":sha256(base_label),"expanded_pool_origin":"native_standard_v2"}
            add_record(database,baseline);database.commit()
            result=freeze(database,storage,20261105)
            self.assertGreater(result["moved_pairs"],0)
            self.assertEqual(result["baseline_source_families_moved"],0)
            self.assertTrue(base_image.exists());self.assertTrue(base_label.exists())
            for split in ("train","val","test"):
                self.assertTrue(all(n>0 for n in quota_statistics(database)[split]["real_class_photographs"].values()))
            self.assertTrue(freeze(database,storage,20261105)["reused"])
            database.close()

    def test_only_one_publisher_can_modify_the_same_pool(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            storage=Path(directory)
            with publisher_lock(storage):
                with self.assertRaisesRegex(RuntimeError,"publisher is running"):
                    with publisher_lock(storage):
                        self.fail("Second publisher must not start")
            with publisher_lock(storage):
                pass

    def test_acquisition_requires_initialized_inventory_marker(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config={"storage_root":directory}
            with self.assertRaisesRegex(ValueError,"Initialize"):
                initialized_storage(config)
            database=connect(Path(directory)/"inventory.sqlite");database.close()
            with self.assertRaisesRegex(ValueError,"signature"):
                initialized_storage(config)

    def test_visual_quarantine_moves_only_derivatives_and_preserves_source_photo(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            storage=Path(directory).resolve()
            database=connect(storage/"inventory.sqlite")
            raw=storage/"sources/raw.jpg"
            raw.parent.mkdir();raw.write_bytes(b"immutable original source")
            image=storage/"images/train/example.jpg"
            label=storage/"labels/train/example.txt"
            image.parent.mkdir(parents=True);label.parent.mkdir(parents=True)
            image.write_bytes(b"derivative pixels");label.write_text("2 .5 .5 .4 .4\n")
            row={**record("example","photo"),"image":str(image),"label":str(label),"source_image":str(raw),
                 "source_phash":"0123456789abcdef","image_sha256":sha256(image),"label_sha256":sha256(label)}
            add_record(database,row);database.commit()
            changes=withhold(database,storage,{"example":"ambiguous identity"})
            self.assertEqual(len(changes),1)
            self.assertEqual(raw.read_bytes(),b"immutable original source")
            self.assertEqual((storage/"quarantine/images/train/example.jpg").read_bytes(),b"derivative pixels")
            self.assertFalse(image.exists())
            self.assertEqual(quota_statistics(database)["train"]["real_class_photographs"]["computer"],0)
            self.assertEqual(withhold(database,storage,{"example":"ambiguous identity"}),[])
            with self.assertRaisesRegex(ValueError,"semantic review"):
                add_record(database,{**row,"id":"another_crop"})
            index=SourceIndex(database)
            with self.assertRaisesRegex(ValueError,"semantic review"):
                admit(database,index,{**row,"id":"near_copy","source_key":"other_source"},b"new derivative",{"storage_root":str(storage)})
            database.close()

    def test_hash_index_finds_all_four_bit_neighbors_including_different_splits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database=connect(Path(directory)/"inventory.sqlite")
            index=SourceIndex(database)
            rng=random.Random(20261106)
            for number in range(100):
                value=rng.getrandbits(64)
                row={**record(str(number),f"photo{number}","test" if number%2 else "train",f"group{number}"),"source_phash":f"{value:016x}"}
                index.add(row)
                neighbor=value
                for bit in rng.sample(range(64),4):
                    neighbor^=1<<bit
                found=index.matches(f"{neighbor:016x}")
                self.assertTrue(any(r["source_key"]==f"photo{number}" for r in found))
            database.close()

    def test_admission_rejects_augmentation_invalid_labels_and_unsafe_names_before_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            storage=Path(directory)
            database=connect(storage/"inventory.sqlite")
            index=SourceIndex(database)
            for changes,message in (({"augmented":True},"Augmented"),({"id":"../escape"},"safe filename"),({"boxes":[]},"nonempty")):
                with self.assertRaisesRegex(ValueError,message):
                    admit(database,index,{**record("valid","photo"),**changes},b"image bytes",{"storage_root":str(storage)})
            self.assertFalse((storage/"images").exists())
            database.close()

    def test_bridge_of_two_protected_splits_is_withheld_before_publication(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            storage=Path(directory)
            database=connect(storage/"inventory.sqlite")
            index=SourceIndex(database)
            for split in ("train","test"):
                index.add({**record(split,split,split,split),"source_phash":"0123456789abcdef"})
            row={**record("bridge","new_photo"),"source_phash":"0123456789abcdef"}
            with self.assertRaisesRegex(ValueError,"bridge protected splits"):
                admit(database,index,row,b"new image bytes",{"storage_root":str(storage)})
            self.assertFalse((storage/"images").exists())
            database.close()

    def test_quality_gate_uses_native_pixels_and_rejects_blurred_photos(self) -> None:
        config={"quality":{"minimum_image_short_side":320,"minimum_native_box_short_side":24}}
        for dimensions,message in (((319,640),"short side"),((640,640),"Laplacian")):
            content=io.BytesIO()
            Image.new("RGB",dimensions,"gray").save(content,format="PNG")
            with self.assertRaisesRegex(ValueError,message):
                photo_quality(content.getvalue(),[(2,.5,.5,.4,.4)],[2],config)

    def test_image_mirror_checks_identity_dimensions_and_primary_box_geometry(self) -> None:
        source={"image_id":42,"image_info":{"width":640,"height":480},"sampling_classes":[2],
                "anns_info":[{"category":"Computer Box","bbox":[10,20,80,100]}]}
        viewer={"id":42,"width":640,"height":480,"annotations":json.dumps([{"category_id":5,"bbox":[10,20,80,100]}])}
        verify_mirror_row(source,viewer,{5:"Computer Box"})
        for changes in ({"id":43},{"width":641},{"annotations":json.dumps([{"category_id":5,"bbox":[100,20,80,100]}])}):
            with self.assertRaises(ValueError):
                verify_mirror_row(source,{**viewer,**changes},{5:"Computer Box"})

    def test_snapshot_never_counts_baseline_relative_as_fresh_holdout(self) -> None:
        base={**record("base","photo_a",group="same_family"),"expanded_pool_origin":"native_standard_v2"}
        relative=record("relative","photo_b",group="same_family")
        fresh=record("fresh","photo_c","test","new_family")
        leaks,cohorts=split_findings([base,relative,fresh])
        self.assertFalse(any(leaks.values()))
        self.assertEqual(cohorts["train"]["computer"],0)
        self.assertEqual(cohorts["test"]["computer"],1)

    def test_verification_detects_malformed_and_mutated_disk_labels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            storage=Path(directory).resolve()
            image=storage/"images/train/example.jpg"
            label=storage/"labels/train/example.txt"
            image.parent.mkdir(parents=True);label.parent.mkdir(parents=True)
            Image.new("RGB",(320,320),"blue").save(image)
            label.write_text("2 .5 .5 .4 .4\n",encoding="utf-8")
            row={**record("example","photo"),"image":str(image),"label":str(label),"image_sha256":sha256(image),"label_sha256":sha256(label)}
            self.assertFalse(verify_pair(row,storage,{2:1})["errors"])
            label.write_text("2 .5 .5 .4 nan\n",encoding="utf-8")
            self.assertIn("file_changed",verify_pair(row,storage,{2:1})["errors"][0])
            row["label_sha256"]=sha256(label)
            self.assertIn("non-finite",verify_pair(row,storage,{2:1})["errors"][0])

    def test_two_crops_of_one_photo_count_once_toward_quota(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database=connect(Path(directory)/"inventory.sqlite")
            add_record(database,record("crop_a","original_photo"))
            add_record(database,record("crop_b","original_photo"))
            stats=quota_statistics(database)["train"]
            self.assertEqual(stats["real_class_photographs"]["computer"],1)
            self.assertEqual(stats["class_image_files"]["computer"],2)
            self.assertEqual(stats["instances"]["computer"],2)
            database.close()

    def test_source_photo_and_family_cannot_cross_splits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database=connect(Path(directory)/"inventory.sqlite")
            add_record(database,record("one","photo"))
            with self.assertRaisesRegex(ValueError,"leak"):
                add_record(database,record("two","photo","val","other_family"))
            with self.assertRaisesRegex(ValueError,"leak"):
                add_record(database,record("three","other_photo","test"))
            database.close()

    def test_idempotence_does_not_overwrite_changed_records(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database=connect(Path(directory)/"inventory.sqlite")
            row=record("one","photo")
            add_record(database,row)
            add_record(database,row)
            self.assertEqual(database.execute("SELECT COUNT(*) FROM images").fetchone()[0],1)
            with self.assertRaisesRegex(ValueError,"changed"):
                add_record(database,{**row,"label_sha256":"edited"})
            database.close()

    def test_augmented_image_is_rejected_by_real_photo_identity(self) -> None:
        with self.assertRaisesRegex(ValueError,"Augmented"):
            original_key({"augmented":True},{})
        row={"id":"crop_b","source_kind":"objects365_annotated_crop"}
        self.assertEqual(original_key(row,{"crop_b":"objects365.photo1"}),"objects365.photo1")

    def test_copy_is_atomic_and_does_not_share_writable_source_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/"source.jpg"
            destination=Path(directory)/"candidate/copy.jpg"
            source.write_bytes(b"untouched original")
            atomic_copy(source,destination,sha256(source))
            self.assertFalse(destination.with_name("copy.jpg.partial").exists())
            destination.write_bytes(b"manual edit")
            self.assertEqual(source.read_bytes(),b"untouched original")
            with self.assertRaisesRegex(ValueError,"Preserving"):
                atomic_copy(source,destination,sha256(source))

    def test_semantic_quarantine_withholds_whole_family_without_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace=Path(directory)
            findings=workspace/"reports/standard_v2/visual_findings.csv"
            findings.parent.mkdir(parents=True)
            findings.write_text("id,observation\nbad,ambiguous display\n")
            write_json(workspace/"reports/reviewed_semantic_quarantine_v1.json",[])
            records=[{**record("bad","photo"),"source_image":"a.jpg"},
                     {**record("relative","photo2"),"source_image":"b.jpg"},
                     {**record("good","photo3",group="clean"),"source_image":"c.jpg"}]
            with patch("scripts.data.expand_dataset_5000.project_path",side_effect=lambda p:(workspace/p).resolve()):
                kept,removed=quarantine(records)
            self.assertEqual([r["id"] for r in kept],["good"])
            self.assertEqual(len(removed),2)
            self.assertTrue(all(r["review_status"]=="pending" for r in removed))
            self.assertEqual(len(records),3)


if __name__ == "__main__":
    unittest.main()
