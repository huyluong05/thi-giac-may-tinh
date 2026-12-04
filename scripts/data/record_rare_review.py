"""Record assistant visual screening of the fixed November 9 source contact sheets."""
from __future__ import annotations

from asset_inventory.config import project_path
from scripts.data.common import sha256
from scripts.data.workflow import read_json, write_json


APPROVED_OBJECTS365: dict[int, list[int]] = {
    396220: [0], 396296: [0], 396516: [0, 1], 396672: [0], 396788: [0, 4],
    396797: [0, 2], 396873: [0, 2, 4, 5, 6, 7, 8], 397047: [0], 397115: [0],
    397247: [0], 397276: [0], 397341: [0], 397366: [0], 397379: [0], 397464: [0],
    397721: [0, 1], 545058: [0], 545132: [0], 545183: [0], 545268: [0], 545429: [0],
    545597: [0], 545679: [0], 545733: [0, 1, 2, 5, 7], 545760: [0], 545890: [0, 1],
    545907: [0], 545921: [0], 545995: [0], 546142: [0], 546249: [0], 546284: [0],
    546292: [0], 546328: [0, 1], 546364: [0], 546458: [0], 546487: [0], 546494: [0],
}
WITHHELD_OBJECTS365: dict[int, str] = {
    396308: "repeated_stock_watermark_quality_and_rights_review_pending",
    396480: "stage_fixture_or_podium_not_identifiable_desktop_case",
    396586: "collage_and_ambiguous_printer_monitor_scope",
    397149: "CRT_or_monitor_backs_not_resolved_printer_or_desktop_case",
    397421: "possibly_synthetic_architectural_render_not_confirmed_real_photo",
    397607: "occluded_objects_not_resolvable_as_desktop_cases",
    397722: "ambiguous_craft_cutter_or_scanner_not_confirmed_printer",
    545133: "flatbed_scanner_or_other_equipment_not_confirmed_printer",
    545496: "unresolved_portable_device_not_confirmed_printer",
    545658: "occluded_blurred_shape_not_confirmed_fan",
    545937: "stage_lighting_fixture_not_confirmed_image_projector",
    546248: "source_box_covers_double_bass_or_clothing_not_a_fan",
}
APPROVED_LVIS: dict[int, list[int]] = {441293: [0], 166565: [18], 262162: [3], 480591: [3]}


def record() -> None:
    """Bind decisions to exact candidate manifests; do not claim two independent annotators."""
    sources = []
    for path, prefix, accepted, rejected in (
        ("reports/bundle_review_20261109/review_candidates.json", "o365raw_", APPROVED_OBJECTS365, WITHHELD_OBJECTS365),
        ("reports/rare_salvage_20261109/review_candidates.json", "lvis_small_", APPROVED_LVIS, {}),
    ):
        candidates = read_json(project_path(path))["candidates"]
        ids = {int(c["record"]["id"].removeprefix(prefix)) for c in candidates}
        if not set(accepted).issubset(ids) or not set(rejected).issubset(ids):
            raise ValueError("Review identifier does not exist in the source sheets")
        if rejected and set(accepted) | set(rejected) != ids:
            raise ValueError("Every new source photo must have an explicit decision")
        decisions = {}
        for candidate in candidates:
            name = candidate["record"]["id"]
            number = int(name.removeprefix(prefix))
            decisions[name] = {"approved_indices": accepted.get(number, []), "reason": (
                "visible_physical_object_agrees_with_project_class_source_geometry_preserved_other_boxes_unknown"
                if number in accepted else rejected.get(number, "ambiguous_device_or_source_scope_mismatch_needs_human_review"))}
        sources.append({"manifest": path, "manifest_sha256": sha256(project_path(path)), "decisions": decisions})
    result = {"reviewer": "assistant_visual_screening", "human_review_complete": False,
              "independent_annotator_agreement_measured": False,
              "rule": "Approve visible source-grounded physical objects only; do not enlarge boxes, erase watermarks, or assert negative coverage for omitted objects.",
              "base_supplement": "data/work/lvis_small_verified_20261109/provenance.json", "sources": sources}
    path = project_path("reports/reviewed_rare_20261109/decisions.json")
    if path.exists() and read_json(path) != result:
        raise ValueError("Review decisions are frozen; use a new review version")
    write_json(path, result)
    print("SOURCE_REVIEW_RECORDED", sum(len(s["decisions"]) for s in sources), flush=True)


if __name__ == "__main__":
    record()
