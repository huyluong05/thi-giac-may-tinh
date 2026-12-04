"""Verify that a newer managed baseline has never seen the round's benchmarks."""

from pathlib import Path

from asset_inventory.learning.dataset_audit import audit, contained_file, labels, MAX_IMAGE_BYTES, MAX_LABEL_BYTES
from asset_inventory.learning.dataset_sources import Sample


def verify_rebase(baseline_root, baseline, round_root, candidate_round) -> None:
    records=[]
    roots={}
    for namespace,root,manifest,roles in (
        ("new",baseline_root,baseline,{"train"}),
        ("round",round_root,candidate_round,{"regression","real_validation","final_holdout"}),
    ):
        for index,row in enumerate(manifest["records"]):
            if row["split"] not in roles:
                continue
            identifier=f"{namespace}-{index}"
            image,label=root/row["image"],root/row["label"]
            truth=labels(contained_file(label,root,MAX_LABEL_BYTES))
            records.append(Sample(identifier,row["split"],row["origin"],image,label,row["image_sha256"],row["label_sha256"],
                truth,tuple([*row["source_links"],"group:"+row["independent_source_group"]]),image.suffix,
                tuple(row["negative_annotation_coverage"]),negative=row["negative"]))
            roots[identifier]=root
    def load(row):
        root=roots[row.id]
        return contained_file(row.image,root,MAX_IMAGE_BYTES),contained_file(row.label,root,MAX_LABEL_BYTES)
    result,_=audit(records,load,deep=True)
    if result["issues"] or result["collisions"]:
        raise ValueError("The replacement baseline overlaps the candidate's benchmarks")
