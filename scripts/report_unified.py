"""Verify a published unified checkpoint and render its paired evaluation handoff."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from asset_inventory import get_best_model_path
from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.common import sha256
from scripts.data.verify_expansion_5000 import read_snapshot
from scripts.data.workflow import write_json


def read(path: Path) -> dict:
    """Read a UTF-8 JSON artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def verify_sources(run: str, report: Path) -> dict:
    """Check copied pairs against their admitted sources without changing either."""
    records=read(project_path(f"data/work/{run}/provenance.json"))["records"]
    source_rows,_,_,errors=read_snapshot(Path("C:/Users/huylu/Datasets/asset_inventory_5000_v1"))
    originals={row["id"]:row for row in source_rows}

    def verify(row: dict) -> list[str]:
        failures=[]
        source=originals[row["id"]]
        for kind in ("image","label"):
            expected=row[kind+"_sha256"]
            for scope,entry in (("source",source),("copy",row)):
                if sha256(Path(entry[kind]))!=expected:
                    failures.append(f"{row['id']}:{scope}:{kind}:checksum_changed")
        return failures

    with ThreadPoolExecutor(max_workers=6) as pool:
        for failures in pool.map(verify,records):
            errors.extend(failures)
    indices={key:defaultdict(set) for key in ("source_key","group_id","image_sha256")}
    for row in records:
        for key,index in indices.items():
            index[row[key]].add(row["split"])
    leakage={key:sorted(value for value,splits in index.items() if len(splits)>1) for key,index in indices.items()}
    result={"checked_pairs":len(records),"checked_source_and_copy_files":len(records)*4,
            "source_checksums_unchanged":not errors,"errors":errors,"cross_split_leakage":leakage,
            "copied_files_per_split":dict(Counter(row["split"] for row in records)),
            "human_semantic_review_complete":False}
    result["passed"]=not errors and not any(leakage.values())
    write_json(report/"source_integrity.json",result)
    if not result["passed"]:
        raise ValueError("Source/copy integrity or split audit failed")
    return result


def smoke_api(report: Path) -> dict:
    """Exercise real inference, response metadata, bounded boxes and saved preview."""
    from fastapi.testclient import TestClient
    from asset_inventory.server.app import create_app
    from asset_inventory.server.config import Settings
    photo=project_path("test_images/phong_01.jpg")
    settings=Settings(output_dir=project_path("outputs/unified_release_smoke"),device="0")
    with TestClient(create_app(settings, auth_required=False)) as client:
        assert client.get("/health").status_code==200
        response=client.post("/api/v1/detections",files={"file":(photo.name,photo.read_bytes(),"image/jpeg")})
        assert response.status_code==201,response.text
        payload=response.json()
        assert payload["raw_total"]>0,"Known furnished-room smoke image produced no detections"
        metadata=client.get("/api/v1/models/current").json()
        assert payload["model_id"]==metadata["model_id"]==sha256(get_best_model_path())
        assert metadata["loaded"] and len(metadata["classes"])==10
        for image in payload["images"]:
            for detection in image["detections"]:
                box=detection["bbox"]
                assert 0<=box["x1"]<box["x2"]<=image["width"]
                assert 0<=box["y1"]<box["y2"]<=image["height"]
            assert client.get(image["annotated_url"]).status_code==200
        result={"passed":True,"status_code":response.status_code,"model_id":payload["model_id"],
                "current_model":metadata,"total_detections":payload["raw_total"],
                "weights_sha256":sha256(get_best_model_path()),"input":str(photo)}
    write_json(report/"api_smoke.json",result)
    return result


def generate(run: str) -> None:
    """Produce a reproducible release report only for the active, validated checkpoint."""
    report=project_path("reports/"+run)
    plan=read(report/"plan.json")
    if plan["status"]!="published" or sha256(get_best_model_path())!=plan["runtime_sha256"]:
        raise ValueError("Report requires this run's published checkpoint")
    integrity=verify_sources(run,report)
    smoke_api(report)
    cohorts=[("Validation hiện có",read(report/"baseline_standard.json")[0],read(report/"unified_standard.json")[0]),
             ("Validation nguồn mới",read(report/"baseline_fresh.json")[0],read(report/"unified_fresh.json")[0]),
             ("Test nguồn mới",read(report/"baseline_final_test.json")[0],read(report/"unified_final_test.json")[0])]
    lines=["# Huấn luyện model thống nhất — 2026-11-07","",
           "Đã phát hành một YOLO11s 10 lớp tại `models/best_asset_model.pt`. API và CLI tiếp tục dùng cùng registry/checkpoint. Không ghép dự đoán từ nhiều model khi suy luận.","",
           "## Kết quả đo trực tiếp","",
           "Cả hai model được đo trên cùng ảnh/nhãn của từng bộ, FP32, imgsz=640, batch=4. Không so trực tiếp điểm giữa các bộ khác nhau.","",
           "| Bộ đo | mAP50 trước | mAP50 sau | Thay đổi (điểm %) | mAP50–95 trước → sau |",
           "|---|---:|---:|---:|---:|"]
    for name,before,after in cohorts:
        a=before["metrics"];b=after["metrics"]
        lines.append(f"| {name} | {100*a['metrics/mAP50(B)']:.4f}% | {100*b['metrics/mAP50(B)']:.4f}% | {100*(b['metrics/mAP50(B)']-a['metrics/mAP50(B)']):+.4f} | {100*a['metrics/mAP50-95(B)']:.4f}% → {100*b['metrics/mAP50-95(B)']:.4f}% |")
    lines += ["","Đây là AP tích phân theo ngưỡng confidence, không phải phần trăm dự đoán đúng ở confidence API 0,25. Precision/recall tại ngưỡng evaluator chọn:","",
              "| Bộ đo | Precision trước → sau | Recall trước → sau |","|---|---:|---:|"]
    for name,before,after in cohorts:
        a=before["metrics"];b=after["metrics"]
        lines.append(f"| {name} | {100*a['metrics/precision(B)']:.4f}% → {100*b['metrics/precision(B)']:.4f}% | {100*a['metrics/recall(B)']:.4f}% → {100*b['metrics/recall(B)']:.4f}% |")
    lines += ["","| Lớp | AP50 validation trước → sau | AP50 test nguồn mới trước → sau | Ảnh test |","|---|---:|---:|---:|"]
    registry=read(project_path("models/registry.json"))
    for name in CLASS_NAMES.values():
        old,new=cohorts[0][1]["per_class"][name]["map50"],cohorts[0][2]["per_class"][name]["map50"]
        oldtest,newtest=cohorts[2][1]["per_class"][name]["map50"],cohorts[2][2]["per_class"][name]["map50"]
        lines.append(f"| {name} | {old*100:.4f}% → {new*100:.4f}% | {oldtest*100:.4f}% → {newtest*100:.4f}% | {registry['per_class_test_images'][name]} |")
    lines += ["","## Dữ liệu và huấn luyện","",
              "Train trực tiếp 4 epoch/lớp theo thứ tự cabinet, table, chair. Giữ cố định backbone, bộ hồi quy box, thống kê BatchNorm và các hàng classifier của lớp còn lại. Chỉ hợp nhất hàng trọng số đã vượt hai bộ validation vào một checkpoint YOLO thông thường. Không tăng số tham số hoặc thêm bước xử lý vào inference.","",
              "| Lớp huấn luyện | Ảnh nguồn train | Trong đó nguồn mới | Được ghép vào model cuối |","|---|---:|---:|---|"]
    for row in plan["classes"]:
        target=plan["targets"][str(row["class_id"]) ]
        lines.append(f"| {row['class_name']} | {target['positive_photographs']} | {target['fresh_source_photographs']} | {'Có' if row['class_name'] in plan['accepted_classes'] else 'Giữ hàng trọng số gốc sau kiểm tra tổ hợp'} |")
    selected_ids={identifier for target in plan["targets"].values() for identifier in target["ids"]}
    training=[row for row in read(project_path(f"data/work/{run}/provenance.json"))["records"] if row["id"] in selected_ids]
    unique_photos=len({row["source_key"] for row in training})
    new_photos=len({row["source_key"] for row in training if row["expanded_pool_origin"].startswith("new_")})
    lines += ["",f"Train thực dùng {unique_photos:,} ảnh nguồn duy nhất, trong đó {new_photos:,} ảnh nguồn mới từ pool công khai đã thu thập. Một ảnh có thể chứa nhiều lớp nên không cộng các hàng để tính số ảnh duy nhất.","",
              f"Bản sao riêng có {integrity['checked_pairs']:,} cặp ảnh/nhãn. Đã đối chiếu checksum {integrity['checked_source_and_copy_files']:,} file nguồn và bản sao; không thay dữ liệu gốc. {plan['withheld_train_class_photo_pairs']} lượt ảnh–lớp được bỏ khỏi manifest train vì nhãn mơ hồ hoặc toàn bộ đối tượng mục tiêu quá nhỏ; không xóa file nguồn.","",
              "Chọn model chỉ trên validation. Khóa SHA và tiêu chí trước khi kiểm tra test mới một lần. Guard validation: AP50 từng lớp không giảm quá 0,0001 điểm phần trăm; guard test: mAP50 tăng, mAP50–95 không giảm quá 0,01 điểm phần trăm, AP50 mỗi lớp không giảm quá 0,5 điểm. Kết quả thực trong `release_decision.json`.","",
              "## Giới hạn và sử dụng","",
              "Mức tăng lần này còn nhỏ. Chưa đạt AP50 ≥ 98% cho cả 10 lớp; không bảo đảm mọi bối cảnh hoặc chỉ lộ một góc rất nhỏ. Việc giữ cố định hồi quy box cũng có nghĩa lần train này không học lại hình dạng box. Cơ chế clip box/preview hiện có được giữ nguyên.","",
              "Ảnh mới tách theo source_key/group_id so với inventory native_standard_v2; chưa chứng nhận loại trừ mọi dữ liệu lịch sử/pretrain trên Internet. Nhãn theo nguồn công khai vẫn cần review ngữ nghĩa độc lập, không coi audit tự động là hai người gán nhãn. Bộ test nguồn mới có phân bố khác bộ lịch sử 776 ảnh; điểm thấp hơn giữa hai bộ không phải phép so sánh model hợp lệ.","",
              "Model trước đã được lưu trong `backups/releases/`; inference chỉ nạp `models/best_asset_model.pt`. Nếu API đang chạy từ trước, khởi động lại process để nạp checkpoint mới.","",
              "## Chạy lại và kiểm tra","","```powershell",
              ".\\.venv\\Scripts\\python.exe test_detector.py",
              f".\\.venv\\Scripts\\python.exe -m scripts.report_unified --run {run}",
              f".\\.venv\\Scripts\\python.exe -m scripts.assess_target --data data/work/{run}/fresh.yaml",
              "```","",
              "Không chạy lại finalize để chọn lại theo test. Muốn huấn luyện một đợt mới, dùng tên run mới với các bước `scripts.train_unified --run <tên> --prepare`, `--review`, `--train --epochs 4`, rồi `--finalize`. Nếu bản ghép bị từ chối trên validation và chưa mở test, có thể chạy `scripts.refine_unified --run <tên>` rồi finalize; ngưỡng được giữ nguyên. Muốn công bố một lần kiểm tra mù mới cần có test độc lập mới, không coi việc đổi tên run là đổi bộ test. Chỉ finalize khi các bước trước đạt; báo cáo công bố không đồng nghĩa chứng nhận nhãn thủ công.","",
              "Artifacts: `plan.json`, `training.log`, `train_withheld.csv`, `validation_selection.json`, `release_decision.json`, `source_integrity.json`, `api_smoke.json`, `tests.xml` trong `reports/"+run+"/`."]
    text="\n".join(lines)+"\n"
    (report/"README.md").write_text(text,encoding="utf-8")
    project_path("docs/RETRAINING_UNIFIED.md").write_text(text,encoding="utf-8")
    print(json.dumps({"published":True,"source_integrity":integrity["passed"],"model":registry["default_model"],"sha256":registry["sha256"]}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",default="unified_20261107")
    args=parser.parse_args()
    if Path(args.run).name!=args.run:
        parser.error("Use a safe run directory name")
    generate(args.run)
