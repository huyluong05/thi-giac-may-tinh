"""Record fixed source-index decisions after inspecting all twelve office contact sheets."""
from pathlib import Path

from asset_inventory.config import project_path
from scripts.data.common import sha256
from scripts.data.workflow import read_json, write_json


# Original source IDs and exact source-box indices, never approval rules for unseen photos.
REVIEWS = {
146638: ([0], [], [], "Keep standalone CRT; laptop and tiny rear device are not accepted. Cabinet boxes split ambiguous desk components."),
451513: ([], [], [], "Crowded school laptops/tablets and wall display; ambiguous fragmented table boxes; withhold whole scene."),
15524: ([1,2], [0,3,9], [0], "Standalone rear LCD and visible filing cabinet retained; integrated laptop display excluded; tables remain incomplete."),
277390: ([0], [], [], "Visible enclosed bar storage body retained; small POS/display types and overlapping tables remain ambiguous."),
486383: ([0,2,3], [0,3], [1,4], "Three standalone desktop screens; laptop displays excluded. No chair visible; cabinet components unresolved."),
141946: ([1,2,3,4,5], [3,9], [0], "Standalone white monitor plus two wall cupboards and two filing pedestals; laptop excluded. Chair/desk unannotated, left unknown."),
284639: ([1,2], [0,1,3,9], [0], "Separate CRT and enclosed media cupboard. Large Toshiba television is outside monitor scope; open AV shelving is not table/cabinet."),
578107: ([1,2,3], [3,9], [0], "Separate CRT and two enclosed desk pedestals; integrated laptop removed; table geometry incomplete and chair unannotated."),
127799: ([], [], [], "Laptop display plus cabinet drawer components; withhold uncertain scope/geometry."),
411321: ([0,5], [0,3], [], "Separate CRT and enclosed lower sink cabinet retained. Other cupboard units/components unresolved; no chair visible."),
501126: ([0], [0,3], [], "Separate desktop display retained; dog crate/cabinet scope uncertain, left unknown."),
88929: ([0,1], [0,9], [], "Two distinct filing cabinets retained; no chair visible. Loose electronics/screens and work surface remain unknown."),
78701: ([], [], [], "Cabinet proposal is a coffee machine; no valid target box retained."),
134818: ([0], [0,1,3,9], [], "Single complete filing cabinet beneath food box; no chair, standalone desk or monitor visible."),
182645: ([0,1,3], [3], [], "Filing cabinet and two clear chairs retained; border chair fragment withheld; laptop is not a standalone monitor."),
188136: ([], [], [], "Distant dark proposed cabinet cannot be confidently distinguished from equipment."),
295097: ([], [], [], "Red storage/crate proposal behind dog is insufficiently clear for a cabinet label."),
381555: ([0], [1,3], [], "Black filing cabinet retained; floor scene has no standalone table or display. Other furniture scope left incomplete."),
508440: ([], [], [], "Dark, boundary-clipped cabinet proposal insufficiently clear."),
521570: ([0], [3], [], "Clear filing cabinet behind person retained; no standalone monitor. Other furniture remains incomplete."),
1347: ([0,3,4], [0], [2], "Main desk and two clear separate CRTs retained; laptop removed; tiny edge display and secondary table withheld."),
16897: ([], [], [], "Collage containing laptops/tablets, not native standalone-monitor training scene."),
61693: ([3,4,5], [], [0], "Three clear lab CRTs retained; foreground laptop excluded; wall display and edge device ambiguous."),
64684: ([], [], [], "Laptop foreground and overlapping tiny monitor-side proposals require more precise review; withhold."),
85160: ([0,2,3,4], [3,9], [1], "Three separate screens and clear foreground chair; laptop removed; rear chair proposals uncertain. No enclosed cabinet visible."),
92344: ([0,1,2,4], [0,3,9], [3], "Three separate desktop monitors plus main table; small laptop excluded. No chair or cabinet visible in frame."),
97492: ([0,3], [3,9], [1,2,4,5], "Two standalone LCDs; laptop/tablet screens removed. Open bookcase is outside cabinet scope; table/chair scope incomplete."),
107148: ([], [], [], "Mostly integrated laptop screens; distant wall/edge display type ambiguous; withhold entire scene."),
109399: ([], [], [], "Crowded laptop event and many unresolved tiny screen proposals; no exhaustive negative claim."),
110593: ([0,1,3,6], [], [4], "Three clear separate desktop screens and main desk retained; laptop removed; edge proposals left unknown."),
121162: ([0,1,2], [], [], "Three clear office display fronts/backs retained; thin fourth edge remains ambiguous. Chairs and cabinets unannotated."),
122264: ([], [], [], "Meeting tablets/integrated devices, not standalone monitors."),
136230: ([1,2], [], [0,3], "Two clear standalone LCDs; tablet and laptop excluded; large Samsung display type left unknown."),
139617: ([], [], [], "All-in-one CRT versus separate monitor scope unclear, plus integrated devices; withhold."),
155107: ([1,4], [0,9], [0,2], "Separate large desktop display and wood table retained; laptops excluded; tiny rear screen ambiguous. No chair/cabinet visible."),
180869: ([], [], [], "All-in-one computer versus separate display scope ambiguous in cluttered office scene."),
182755: ([0,1,2,3], [0,1,3,9], [4], "Three separate desktop LCDs and one desk; laptop display removed; no chair or enclosed cabinet visible."),
187878: ([0,2,3,5,6], [1,3], [1,4], "Three separate desktop LCDs, L-shaped desk and visible chair. Tablet/laptop excluded; cabinet scope incomplete."),
188599: ([], [], [], "Retail row contains laptops, not standalone monitors."),
189376: ([0,1,3], [3], [2], "Three separate display fronts/side retained; integrated laptop excluded. Other furniture remains unknown."),
197805: ([], [], [], "All-in-one iMac versus standalone display ambiguity; do not force target mapping."),
210736: ([], [], [], "Laptop display proposals plus printed screen image on advertising sign; all wrong scope."),
231164: ([1], [], [0], "Clear large desktop display retained; laptop excluded; tiny rear proposals unresolved."),
243361: ([0,1], [3,9], [2,3], "Two separate LCD fronts/backs; two laptops excluded. Prominent PC towers are not cabinets; table/chairs unannotated."),
908: ([], [], [], "Cabinet door/component boxes and wallpaper false label do not reliably describe whole cabinet units."),
2544: ([0], [0,1,3], [], "Upper enclosed wall cupboard retained; boundary lower unit ambiguous. Bathroom has no chair/table/monitor."),
3716: ([0], [0,1,3,9], [1], "Closed wall cupboard retained; open bookshelf excluded from cabinet. Bed/sofa and laptop are not chair/table/standalone display."),
4296: ([1,4,5], [0,3], [], "Three clear complete kitchen cabinet units retained; door fragments withheld. No chair or separate monitor visible."),
}


def main() -> None:
    """Freeze decisions against the exact reviewed candidate manifest."""
    manifest = project_path("reports/office_scope_review_20261111/review_candidates.json")
    candidates = read_json(manifest)["candidates"]
    if {int(c["record"]["source_key"].split(":")[1]) for c in candidates} != set(REVIEWS):
        raise ValueError("Unexpected review source; do not apply fixed decisions to new images")
    decisions = {}
    for candidate in candidates:
        row = candidate["record"]
        accepted, complete, wrong, reason = REVIEWS[int(row["source_key"].split(":")[1])]
        decisions[row["id"]] = {"approved_indices": accepted, "complete_classes": complete,
                                "wrong_scope_indices": wrong, "wrong_scope_reason": reason if wrong else "",
                                "full_scene_review_reason": reason if complete else "", "reason": reason}
    result = {"base_supplement": "data/work/reviewed_furniture_20261109/provenance.json",
              "reviewer": "assistant_visual_review_not_independent_human_certification", "contact_sheets_inspected": 12,
              "sources": [{"manifest": str(manifest), "manifest_sha256": sha256(manifest),
                  "annotation_archive": "datasets/sources/lvis/lvis_v1_train.json.zip",
                  "annotation_archive_sha256": read_json(manifest)["inputs"]["archive_sha256"], "decisions": decisions}]}
    path = project_path("reports/reviewed_office_20261111/decisions.json")
    if path.exists() and read_json(path) != result:
        raise ValueError("A recorded office review cannot be silently overwritten")
    write_json(path, result)
    print("OFFICE_REVIEW_RECORDED", sum(bool(v["approved_indices"]) for v in decisions.values()), "accepted photos")


if __name__ == "__main__":
    main()
