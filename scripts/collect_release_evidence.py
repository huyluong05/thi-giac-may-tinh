"""Collect a local release evidence index and render figures from original measurements."""

import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from asset_inventory.config import CLASS_NAMES, project_path
from asset_inventory.learning.dataset_io import sha256

TZ = timezone(timedelta(hours=7))
RUN = "main_merged_train10_20261120_232032"


def copy_new(source: Path, destination: Path) -> None:
    raw=source.read_bytes()
    if destination.exists() and destination.read_bytes()==raw:
        return
    with destination.open("xb") as stream:
        stream.write(raw)


def render_examples(root: Path, target: Path) -> list[tuple[str,str,str]]:
    from asset_inventory.vision.cropper import read_image_safe, write_image_safe

    manifest="data/final_standard_v2/provenance.json"
    records=json.loads((root/manifest).read_bytes())["records"]
    indexed={row["id"]:row for row in records}
    augmented=indexed["001c8836bf3ede513e73__aug_001"]
    original=indexed[augmented["parent_id"]]
    entries=[]
    for row,folder,title in ((original,"dataset","Ảnh train gốc và box nhãn YOLO"),
                             (augmented,"augmentation","Ảnh train sau biến đổi affine, lật ngang và độ sáng")):
        source=Path(row["image"])
        if not source.is_file():
            source=root/f"data/final_standard_v2/images/{row['split']}/{row['id']}.jpg"
        original_name=f"{folder}/{row['id']}.jpg"
        copy_new(source,target/original_name)
        entries.append((original_name,source.relative_to(root).as_posix(),title))
        image=read_image_safe(source)
        if image is None:
            raise ValueError("Evidence image cannot be decoded")
        h,w=image.shape[:2]
        name=f"{folder}/{row['id']}_labels.jpg"
        output=target/name
        if not output.exists():
            from cv2 import rectangle
            canvas=image.copy()
            for _,cx,cy,bw,bh in row["boxes"]:
                rectangle(canvas,(round((cx-bw/2)*w),round((cy-bh/2)*h)),
                          (round((cx+bw/2)*w),round((cy+bh/2)*h)),(40,210,80),2)
            if not write_image_safe(output,canvas):
                raise OSError(output)
        entries.append((name,manifest,"Vẽ box gốc từ các tọa độ ground truth trong provenance"))
    transform="augmentation/transform.json"
    if not (target/transform).exists():
        payload={key:augmented[key] for key in ("id","parent_id","split","augmentation","image_sha256","label_sha256")}
        payload["classes"]={int(box[0]):CLASS_NAMES[int(box[0])] for box in augmented["boxes"]}
        (target/transform).write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    entries.append((transform,manifest,"Tham số và checksum của đúng ảnh biến đổi trong thư mục"))
    return entries


def render_training(root: Path, target: Path) -> tuple[str,str,str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    source=f"runs/training/{RUN}/fit/results.csv"
    with (root/source).open(encoding="utf-8-sig",newline="") as stream:
        rows=[{key.strip():value for key,value in row.items()} for row in csv.DictReader(stream)]
    epochs=[int(row["epoch"]) for row in rows]
    output="training/validation-curves.png"
    if not (target/output).exists():
        figure,axes=plt.subplots(figsize=(8.0,4.2),layout="constrained")
        for key,label in (("metrics/mAP50(B)","mAP50"),("metrics/mAP50-95(B)","mAP50–95")):
            axes.plot(epochs,[float(row[key])*100 for row in rows],marker="o",label=label)
        axes.axvline(4,color="#777777",linestyle="--",label="Epoch 4 (checkpoint hiện hành)")
        axes.set(xlabel="Epoch",ylabel="Điểm validation (%)",title="Diễn biến đánh giá trong lần train lịch sử")
        axes.grid(alpha=.18)
        axes.legend()
        figure.savefig(target/output,dpi=150)
        plt.close(figure)
    return output,source,"Đồ thị tái tạo từ results.csv lịch sử"


def main():
    root=project_path(".")
    report=root/"report"
    target=report/"evidence"
    groups=("dataset","augmentation","training","detection","continual_learning","multi_agent",
            "benchmarks","screenshots","architecture","tests","logs")
    for group in groups:
        (target/group).mkdir(parents=True,exist_ok=True)
    copies=[
        ("dataset/standard-v2.md","reports/standard_v2/README.md","Số ảnh và box của bộ standard v2"),
        ("detection/correct-keyboard.jpg","reports/multi_agent/ablation/04_keyboard_standard.jpg","Mục tiêu keyboard đúng trên crop 25%"),
        ("detection/missed-cabinet.jpg","reports/multi_agent/ablation/09_cabinet_standard.jpg","Mục tiêu cabinet không ghép được trên crop 25%"),
        ("continual_learning/readiness.md","reports/final_system_audit/production_readiness_report.md","Điều kiện dữ liệu và tài nguyên lúc kiểm tra trước"),
        ("architecture/data-and-agents.md","docs/AUTONOMOUS_MULTI_AGENT_VISION.md","Sơ đồ vai trò và giao tiếp giữa các bước xử lý"),
    ]
    for figure,meaning in (("BoxPR_curve.png","Đường precision–recall"),("BoxF1_curve.png","Đường F1 theo confidence"),
                           ("BoxP_curve.png","Đường precision"),("BoxR_curve.png","Đường recall"),
                           ("confusion_matrix.png","Ma trận nhầm lẫn đếm tuyệt đối")):
        copies.append((f"benchmarks/{figure}",f"runs/evaluation/round-001-m0-regression/{figure}",
                       meaning+" trên hồi quy lịch sử của cùng checkpoint"))
    for output,source,_ in copies:
        copy_new(root/source,target/output)
    entries=[*copies,*render_examples(root,target),render_training(root,target)]
    references=(
        ("multi_agent/ablation.json","reports/multi_agent/ablation/benchmark.json","Ablation thật, JSON gốc"),
        ("benchmarks/serving-test.json",f"reports/{RUN}/epoch_4_release_merged_test.json","AP trên 3.017 ảnh test lịch sử"),
        ("benchmarks/regression.json","reports/continual_learning/round_001/m0_historical_regression.json","Chỉ số và ma trận hồi quy 3.539 ảnh"),
    )
    for output,source,meaning in references:
        original=root/source
        raw=json.loads(original.read_bytes())
        records=raw if isinstance(raw,list) else [raw]
        for item in records:
            for field in ("weights","data","save_dir"):
                if isinstance(item.get(field),str):
                    item[field]=Path(item[field].replace("\\","/")).name
        path=target/output
        if not path.exists():
            path.write_text(json.dumps({"source_sha256":sha256(original),"measurement":raw},
                                       ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        entries.append((output,source,meaning+" với đường dẫn máy được lược bỏ"))
    registered={item[0] for item in entries}
    for folder in ("benchmarks","screenshots","tests","logs"):
        for path in sorted((target/folder).rglob("*")):
            key=path.relative_to(target).as_posix()
            if path.is_file() and key not in registered:
                category={"benchmarks":"Đo cùng checkpoint", "screenshots":"Ảnh hoặc kết quả trình duyệt cách ly",
                          "tests":"Đầu ra kiểm thử", "logs":"Nhật ký xác minh cục bộ"}
                entries.append((key,"",category[folder]))
    lines=["# Danh mục bằng chứng nghiệm thu","",
           "Ảnh lấy từ kho cục bộ và bài chạy bằng tài khoản thử. Quyền nộp lại ảnh từ nguồn dữ liệu cần được xác minh theo giấy phép gốc.",
           "Dữ liệu thử nghiệm và bằng chứng lịch sử có phạm vi riêng. Các chỉ số được giải thích trong tài liệu đánh giá.","",
           "| Bằng chứng | Nguồn | Thời điểm tệp (UTC+7) | Ý nghĩa | SHA-256 |",
           "| --- | --- | --- | --- | --- |"]
    for output,source,meaning in sorted(entries):
        file=target/output
        source_file=root/source if source else file
        when=datetime.fromtimestamp(source_file.stat().st_mtime,TZ).strftime("%Y-%m-%d %H:%M:%S")
        origin=f"[Tệp gốc](../{source})" if source else "Đo trong đợt nghiệm thu"
        lines.append(f"| [{output}](evidence/{output}) | {origin} | {when} | {meaning} | `{sha256(file)}` |")
    lines.extend(["","Chưa có ảnh Homography, benchmark holdout thực địa, kết quả huấn luyện ứng viên thật hoặc số đo TensorRT.",
                  "Chỉ sử dụng ảnh và trọng số có quyền chia sẻ khi chọn tài sản để nộp.",""])
    (report/"EVIDENCE_MANIFEST.md").write_text("\n".join(lines),encoding="utf-8")
    print(f"Indexed {len(entries)} evidence files")


if __name__=="__main__":
    main()
