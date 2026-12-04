"""Prospectively withhold reviewed ambiguous screen sources; preserve all source files."""
import csv
import io
from pathlib import Path

from asset_inventory.config import project_path
from scripts.data.common import sha256
from scripts.data.workflow import read_json, write_json


REASONS = {
548010:"Public flight-information panels; hardware type cannot be verified as separate computer monitors under project scope",
118867:"Distant public terminal display proposals lack reliable standalone computer-monitor identity",
484666:"Pawnshop display includes televisions and ambiguous tiny devices rather than verified project monitor labels",
44129:"Very dark distant source screens cannot be semantically resolved as desktop monitors",
173826:"Game-show integrated kiosk/television and tiny display proposals have unresolved project monitor scope",
470472:"Marine navigation instrument display is not a separate computer monitor",
394975:"Mixed pile of televisions and CRT monitors with overlapping component proposals; full-image scope needs further review",
320253:"Distant mall advertising/signage screens cannot be confirmed as separate computer monitors",
51512:"Tiny public-station displays have unresolved computer-monitor identity",
255784:"Mixed public information panels and kiosk screens require scope review before project monitor training",
476298:"All-in-one computer and tiny background screens are ambiguous under separate-monitor definition",
256180:"Tiny partially obscured background screen cannot be resolved as a standalone monitor",
33006:"Distant store checkout display type unresolved, insufficient semantic confidence for positive monitor training",
552832:"Tiny background devices cannot be reliably separated from television/all-in-one equipment",
167743:"Tiny rectangular sticker/sign on outdoor billboard is not a confidently identifiable physical monitor",
314383:"Distant hallway public display hardware unresolved under separate computer-monitor scope",
152245:"Public flight-information screens lack independently resolved hardware scope for desktop monitor class",
35936:"Tiny dark station information displays have unresolved hardware type and visibility",
}


def main() -> None:
    """Append idempotent future-training exclusions and archive the earlier review table."""
    report = project_path("reports/office_existing_monitor_review_20261111")
    path = report / "review_candidates.json"
    manifest = read_json(path)
    candidates = manifest["candidates"]
    if {int(c["record"]["source_key"].split(":")[1]) for c in candidates} != set(REASONS):
        raise ValueError("Quarantine decisions cannot be transferred to unseen sources")
    table = project_path("reports/training_semantic_review.csv")
    before = table.read_bytes()
    with table.open(encoding="utf-8-sig",newline="") as stream:
        reader=csv.DictReader(stream);fields=reader.fieldnames;rows=list(reader)
    backup=report/"semantic_review_before.csv"
    if not backup.exists(): backup.write_bytes(before)
    known={row["source_key"] for row in rows}
    additions=[]
    for candidate in candidates:
        row=candidate["record"];reason=REASONS[int(row["source_key"].split(":")[1])]
        if sha256(Path(row["image"]))!=row["image_sha256"] or sha256(Path(row["label"]))!=row["label_sha256"]:
            raise ValueError("Source pair changed during review")
        if row["source_key"] not in known:
            additions.append({"id":row["id"],"source_key":row["source_key"],"reason":reason,
                "action":"withhold_from_future_training_views_preserve_source",
                "reviewer":"assistant_full_scene_scope_review_not_independent_human_certification","human_review_status":"pending"})
    if additions:
        buffer=io.StringIO(newline="");writer=csv.DictWriter(buffer,fieldnames=fields);writer.writeheader();writer.writerows([*rows,*additions])
        temporary=table.with_suffix(".pending.csv");temporary.write_text(buffer.getvalue(),encoding="utf-8");temporary.replace(table)
    write_json(report/"quarantine_decisions.json",{"review_manifest_sha256":sha256(path),"contact_sheets_inspected":5,
        "sources_withheld":18,"new_rows_written":len(additions),"source_files_preserved":True,"active_manifest_modified":False,
        "reasons":{str(k):v for k,v in REASONS.items()},"review_table_sha256":sha256(table),"human_review_complete":False})
    print("PROSPECTIVE_MONITOR_QUARANTINE",len(additions),"new exclusions; originals preserved")


if __name__=="__main__":main()
