"""Record the inspected second office batch, excluding laptop screens and cabinet components."""
from asset_inventory.config import project_path
from scripts.data.common import sha256
from scripts.data.workflow import read_json, write_json


# approved source indices, complete reviewed scopes, explicit wrong-scope indices, reason
REVIEWS = {
243912: ([], [], [], "Distant overlapping displays behind people/dog cannot be confidently resolved; withhold the scene."),
245295: ([0], [], [], "Clear foreground work table retained. Raised table proposal and mixed laptop/electronics displays remain unresolved."),
251723: ([0,3], [], [2], "Separate foreground LCD and rear CRT retained. Laptop excluded; kiosk housing box and exhibit-table components withheld."),
261129: ([0,3,4,5], [1,3,9], [6], "One work desk and three separate desktop monitors retained; laptop display excluded. Open bookcase is outside cabinet scope. Occluded chair fragments remain unknown."),
273606: (list(range(14)), [0,3], [], "Fourteen distinct separate LCD fronts/backs in a lab row retained. No chair visible; counters and cabinet scope are not declared complete."),
299859: ([0,1,2], [0], [], "Three clearly separate beige CRT enclosures retained. Small rear black device remains unresolved; person sits on bed, no chair visible."),
305501: ([0,4], [0,1,3], [1,2,3], "One work desk and one standalone upright display retained. Three integrated laptop screens excluded. No chair visible."),
316708: ([1,2,3], [3], [0], "Two separate CRTs and one square desktop LCD retained. Foreground laptop display excluded. Desk and partly visible chair are unannotated/unknown."),
324713: ([5], [1], [], "Single dining/work table retained. Integrated laptop screens and a small unresolved rear device withheld; visible chairs remain unannotated."),
357992: ([4], [1], [], "One work desk retained. Integrated laptop displays, all-in-one-versus-monitor ambiguity and portrait digital-frame proposal withheld."),
363326: ([0,1,2,3], [3], [], "Four distinct separate desktop display fronts/backs retained. Clear chair and desk lack source annotations, so their absence stays unknown."),
365626: ([0,2], [], [], "Two clear foreground meeting desks retained. Distant table, laptop displays and an unresolved rear device withheld; no complete-class claim."),
5095: ([], [], [], "Source boxes are individual base-cabinet doors/panels rather than reliably bounded whole storage units; withhold."),
8594: ([], [], [], "Refrigerator, person overlap and clipped wall-cabinet component boxes do not provide reliable whole-cabinet labels."),
9236: ([0], [0,1,3], [], "Complete upper enclosed wall cupboard retained. Narrow/cropped lower panels withheld. No chair, standalone table or computer display visible."),
9413: ([2], [0,1,3], [], "Complete upper enclosed two-door wall cupboard retained. Lower ventilation/door panels withheld. Refrigerator and fixed counter are outside target classes."),
9668: ([1], [0,1,3], [], "Clear upper two-door wall cupboard retained. Edge upper unit and bottom-clipped lower proposals withheld; no chair, freestanding table or display visible."),
10909: ([1], [0,1,3], [], "Complete upper cupboard above microwave retained. Other edge/base component boxes withheld; microwave is not a computer monitor, fixed counter is not a table."),
12326: ([1,4], [0,1,3], [], "Two complete upper closed cupboard units retained. Individual door/drawer and lower component proposals withheld; no chair, separate table or display visible."),
12673: ([], [], [], "Upper doors and lower drawer-section boxes divide one furniture piece into components; withhold uncertain whole-unit geometry."),
16963: ([9], [0,1,3], [], "Complete two-door upper cupboard above refrigerator retained. Remaining individual doors/lower panels withheld; kitchen counter, microwave and fridge are outside target scopes."),
17105: ([], [], [], "Source box covers only lower doors of a larger glass-front display cabinet; withhold incomplete whole-object geometry."),
18801: ([], [], [], "Crowded bar cabinet proposals follow individual panels/doors and partial sections; withhold rather than inflate cabinet examples."),
19028: ([1,2], [0,1,3], [], "Complete upper right wall cupboard and complete visible lower right enclosed storage unit retained. Other clipped sections withheld; fixed counter and microwave are not table/monitor."),
}


def main() -> None:
    """Bind every accept/withhold decision to the exact source manifest and annotation archive."""
    manifest = project_path("reports/office_scope_review_20261113_followup/review_candidates.json")
    source = read_json(manifest)
    candidates = source["candidates"]
    if {int(c["record"]["source_key"].split(":")[1]) for c in candidates} != set(REVIEWS):
        raise ValueError("Unexpected images; fixed visual decisions must not be applied to unseen scenes")
    decisions = {}
    for candidate in candidates:
        row = candidate["record"]
        approved, complete, wrong, reason = REVIEWS[int(row["source_key"].split(":")[1])]
        decisions[row["id"]] = {"approved_indices": approved, "complete_classes": complete,
            "wrong_scope_indices": wrong, "wrong_scope_reason": reason if wrong else "",
            "full_scene_review_reason": reason if complete else "", "reason": reason}
    result = {"base_supplement": "data/work/reviewed_office_20261111/provenance.json",
        "reviewer": "assistant_visual_review_not_independent_human_certification", "contact_sheets_inspected": 6,
        "sources": [{"manifest": str(manifest), "manifest_sha256": sha256(manifest),
            "annotation_archive": "datasets/sources/lvis/lvis_v1_train.json.zip",
            "annotation_archive_sha256": source["inputs"]["archive_sha256"], "decisions": decisions}]}
    path = project_path("reports/office_quality_20261113_followup/decisions.json")
    if path.exists() and read_json(path) != result:
        raise ValueError("Existing review decisions differ; use a new review version")
    write_json(path, result)
    print("OFFICE_FOLLOWUP_REVIEW_RECORDED", sum(bool(v["approved_indices"]) for v in decisions.values()), "accepted photos", flush=True)


if __name__ == "__main__":
    main()
