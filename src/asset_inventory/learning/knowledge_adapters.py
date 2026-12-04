"""Normalize public-source discovery and label semantics to the serving taxonomy."""

from collections import defaultdict
import csv
from dataclasses import dataclass
from html.parser import HTMLParser
from io import StringIO
import json
from pathlib import Path
import re
from typing import ClassVar, Protocol
from urllib.parse import parse_qs, unquote, urlsplit

from asset_inventory.config import CLASS_NAMES
from asset_inventory.learning.knowledge_transport import MIB, PublicTransport, TransportError, public_https

QUERY_TERMS = {
    "chair":("office chair","classroom chair","ghế văn phòng"),
    "table":("office desk","meeting table","bàn làm việc"),
    "computer":("desktop computer tower","computer system unit","thùng máy tính"),
    "monitor":("desktop computer monitor","computer LCD monitor","màn hình máy tính"),
    "keyboard":("computer keyboard","desktop keyboard","bàn phím máy tính"),
    "mouse":("computer mouse","wired computer mouse","chuột máy tính"),
    "printer":("office printer","laser printer","máy in văn phòng"),
    "fan":("electric desk fan","pedestal fan","quạt điện"),
    "projector":("multimedia projector","classroom video projector","máy chiếu"),
    "cabinet":("office filing cabinet","office storage cabinet","tủ hồ sơ"),
}
EQUIVALENTS = {
    "openimages-v7":{"chair":"chair","desk":"table","table":"table","computer monitor":"monitor",
                    "computer keyboard":"keyboard","computer mouse":"mouse","printer":"printer",
                    "mechanical fan":"fan","ceiling fan":"fan","filing cabinet":"cabinet"},
    "coco":{"chair":"chair","dining table":"table","keyboard":"keyboard","mouse":"mouse"},
    "lvis":{"chair":"chair","desk":"table","table":"table","computer monitor":"monitor",
            "computer keyboard":"keyboard","computer mouse":"mouse","printer":"printer",
            "filing cabinet":"cabinet","electric fan":"fan","projector":"projector"},
    "objects365":{"chair":"chair","desk":"table","mouse":"mouse","fan":"fan","computer box":"computer",
                  "printer":"printer","keyboard":"keyboard"},
}
AMBIGUOUS={"monitor","monitor/tv","moniter/tv","tv","computer","desktop pc","cabinetry","opendoor","door","pens",
           "pen/pencil","pen","pencil","black mouse","data fan","cabinet","mouse"}
LICENSES=frozenset({"CC0-1.0","CC-BY-2.0","CC-BY-3.0","CC-BY-4.0"})
COMMONS=frozenset({"commons.wikimedia.org"})
COMMONS_MEDIA=frozenset({"upload.wikimedia.org"})
FLICKR=frozenset({"www.flickr.com","flickr.com"})
OPEN_IMAGES_MEDIA=frozenset({"open-images-dataset.s3.amazonaws.com"})
COCO_MEDIA=frozenset({"images.cocodataset.org"})


def map_category(source: str, name: str) -> tuple[str,str | None]:
    """Use explicit source semantics. Unscoped matches remain ambiguous."""
    name=re.sub(r"[_\-]+"," ",name.strip().casefold())
    target=EQUIVALENTS.get(source,{}).get(name)
    if target:
        return ("EXACT_MATCH" if name==target else "VALIDATED_EQUIVALENT"),target
    if name in AMBIGUOUS:
        return "AMBIGUOUS",None
    if name in {"stool","drawing table","table lamp","cpu","wall fan grille"}:
        return "PARTIAL_MATCH",None
    return "UNSUPPORTED",None


def license_id(url: str) -> str | None:
    """Accept unambiguous Creative Commons URLs from primary metadata."""
    try:
        parsed=urlsplit(url)
        if parsed.scheme not in ("http","https") or parsed.netloc not in ("creativecommons.org","www.creativecommons.org"):
            return None
        path=re.sub(r"/deed(?:\.[a-zA-Z_-]+)?/?$","",parsed.path.rstrip("/"))
        if path=="/publicdomain/zero/1.0":
            return "CC0-1.0"
        match=re.fullmatch(r"/licenses/by/(2\.0|3\.0|4\.0)",path)
        if match:
            return "CC-BY-"+match[1]
    except (AttributeError,TypeError,ValueError):
        pass
    return None


class PlainText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str]=[]

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def plain(value: str) -> str:
    parser=PlainText()
    parser.feed(value[:3000])
    return " ".join(" ".join(parser.parts).split())[:400]


@dataclass(frozen=True)
class Candidate:
    source: str
    source_id: str
    version: str
    title: str
    landing: str
    download: str
    license: str
    license_url: str
    creator: str
    identity: str
    hosts: frozenset[str]
    label: bytes | None = None
    size: int | None = None
    geometry: tuple[int,int] | None = None
    annotation_license: str | None = None


@dataclass
class DiscoveryResult:
    found: int
    candidates: list[Candidate]
    reason: str | None = None
    metadata: dict | None = None


class SourceAdapter(Protocol):
    id: str
    def search(self, asset: str, query: str, limit: int, transport: PublicTransport) -> DiscoveryResult: ...


class CommonsAdapter:
    id="wikimedia"
    url="https://commons.wikimedia.org/w/api.php"

    @staticmethod
    def _result(page: dict, source="wikimedia") -> Candidate | None:
        rows=page.get("imageinfo") or []
        if not rows:
            return None
        row=rows[0]
        info=row.get("extmetadata") or {}
        fields=lambda key: (info.get(key) or {}).get("value","")
        copyright_url=fields("LicenseUrl")
        license=license_id(copyright_url)
        creator=plain(fields("Artist") or fields("Credit"))
        download=row.get("url","")
        landing=row.get("descriptionurl","")
        if (not license or not creator or not public_https(download,COMMONS_MEDIA)
                or not public_https(landing,COMMONS) or fields("Restrictions").strip()
                or row.get("mime") not in ("image/jpeg","image/png","image/webp")
                or not isinstance(page.get("pageid"),int) or page["pageid"]<=0):
            return None
        clean_url=urlsplit(download)._replace(query="").geturl()
        return Candidate(source,str(page["pageid"]),row.get("timestamp","unknown"),plain(page["title"]),landing,clean_url,
                         license,copyright_url,creator,"wikimedia:"+str(page["pageid"]),COMMONS_MEDIA,
                         size=row.get("size"))

    def _query(self, transport: PublicTransport, params: dict) -> list[dict]:
        fields={"action":"query","format":"json","formatversion":2,"prop":"imageinfo",
                "iiprop":"url|extmetadata|mime|size|timestamp",
                "iiextmetadatafilter":"LicenseUrl|Artist|Credit|Restrictions"}
        response=transport.json(self.url,COMMONS,{**fields,**params})
        if "error" in response:
            raise TransportError("commons_api_error")
        return response.get("query",{}).get("pages",[])

    def search(self, asset, query, limit, transport) -> DiscoveryResult:
        licensed='filetype:bitmap (incategory:"CC-BY-4.0" OR incategory:"CC-BY-3.0" OR incategory:"CC-BY-2.0" OR incategory:"CC-Zero")'
        params={"generator":"search","gsrnamespace":6,"gsrlimit":limit}
        pages={}
        candidates=[]
        for term in (f'intitle:"{QUERY_TERMS[asset][0]}" {licensed}',query+" "+licensed,query):
            for row in self._query(transport,{**params,"gsrsearch":term}):
                if row.get("pageid") not in pages:
                    pages[row.get("pageid")]=row
                    candidate=self._result(row)
                    if (candidate and candidate.size and candidate.size<=4*MIB and
                            min(row["imageinfo"][0].get("width",0),row["imageinfo"][0].get("height",0))>=256):
                        candidates.append(candidate)
            if len(candidates)>=limit:
                break
        if len(candidates)<limit:
            for row in self._query(transport,{"titles":"File:"+QUERY_TERMS[asset][0].title()+".jpg","redirects":1}):
                if row.get("pageid") and row["pageid"] not in pages:
                    pages[row["pageid"]]=row
                    if candidate:=self._result(row):
                        candidates.append(candidate)
        return DiscoveryResult(len(pages),candidates[:limit],"license_or_attribution_unverified" if pages and not candidates else None)

    def verify_origins(self, titles: list[str], identifiers: list[str], transport: PublicTransport) -> list[Candidate]:
        found={}
        for key, values in (("titles",titles),("pageids",identifiers)):
            if not values:
                continue
            for row in self._query(transport,{key:"|".join(dict.fromkeys(values)),"redirects":1}):
                if (item:=self._result(row,"openverse")) and item.size and item.size<=4*MIB:
                    found[item.identity]=item
        return list(found.values())


class OpenverseAdapter:
    id="openverse"
    url="https://api.openverse.org/v1/images/"

    def search(self, asset, query, limit, transport) -> DiscoveryResult:
        hosts=frozenset({"api.openverse.org"})
        payload=transport.json(self.url,hosts,{"q":query,"page_size":limit,"license":"cc0,by","mature":"false","source":"wikimedia"})
        rows=payload.get("results",[])[:limit]
        titles,identifiers=[],[]
        for row in rows:
            landing=(row.get("foreign_landing_url") or "").replace("http://","https://",1)
            if not public_https(landing,COMMONS) or row.get("license") not in ("cc0","by"):
                continue
            address=urlsplit(landing)
            path=unquote(address.path)
            params=parse_qs(address.query)
            redirect=re.fullmatch(r"/wiki/Special:Redirect/page/(\d{1,12})",path)
            page=redirect[1] if redirect else params.get("curid",[""])[0]
            if re.fullmatch(r"[1-9]\d{0,11}",page):
                identifiers.append(page)
                continue
            title=path.removeprefix("/wiki/") if path.startswith("/wiki/") else params.get("title",[""])[0]
            if title.startswith("File:") and len(title)<=250 and "|" not in title:
                titles.append(title)
        candidates=CommonsAdapter().verify_origins(titles,identifiers,transport)
        return DiscoveryResult(len(rows),candidates,"origin_not_verified" if rows and not candidates else None)


def yolo_box(cid: int, x: float, y: float, width: float, height: float, iw: float=1, ih: float=1) -> tuple:
    if not (iw>0 and ih>0 and 0<=x<x+width<=iw and 0<=y<y+height<=ih):
        raise ValueError("invalid_coordinates")
    return cid,(x+width/2)/iw,(y+height/2)/ih,width/iw,height/ih


def label_bytes(boxes: list[tuple]) -> bytes:
    ordered=sorted(set(boxes))
    return "".join(f"{cid} "+" ".join(f"{value:.8f}" for value in values)+"\n" for cid,*values in ordered).encode()


def coco_boxes(annotation: dict, source: str, cid: int, width: int, height: int) -> tuple:
    """Convert LVIS polygons or a COCO-family pixel box. Crowd boxes stay excluded."""
    if annotation.get("iscrowd") or annotation.get("ignore"):
        raise ValueError("crowd_or_ignored")
    polygons=annotation.get("segmentation")
    box=annotation.get("bbox")
    if source=="lvis" and isinstance(polygons,list) and polygons:
        if any(not isinstance(poly,list) or len(poly)<6 or len(poly)%2 for poly in polygons):
            raise ValueError("invalid_polygon")
        xs=[coord for poly in polygons for coord in poly[::2]]
        ys=[coord for poly in polygons for coord in poly[1::2]]
        box=[min(xs),min(ys),max(xs)-min(xs),max(ys)-min(ys)]
    return yolo_box(cid,*box,width,height)


class CocoAdapter:
    """Read bounded, as-published COCO-family annotation subsets with per-image rights."""
    annotation_license: ClassVar[str]="CC-BY-4.0"

    def __init__(self, source: str, root: Path):
        self.id=source
        self.root=root

    def document(self) -> Path:
        folder=self.root/"data/knowledge_inputs"/self.id
        registered=folder/"instances.json"
        if registered.is_file() or self.id!="coco":
            return registered
        train=self.root/"datasets/coco/annotations/instances_train2017.json"
        return train if train.is_file() else self.root/"datasets/coco/annotations/instances_val2017.json"

    def search(self, asset, query, limit, transport) -> DiscoveryResult:
        if self.id=="objects365":
            return DiscoveryResult(0,[],"academic_terms_and_authorization_required")
        path=self.document()
        if not path.is_file() or not path.resolve().is_relative_to(self.root):
            return DiscoveryResult(0,[],"bounded_annotation_index_missing")
        if path.stat().st_size>64*MIB:
            return DiscoveryResult(0,[],"annotation_index_over_budget")
        data=json.loads(path.read_bytes())
        catalog={row["id"]:map_category(self.id,row["name"]) for row in data["categories"]}
        details={"class_mapping":{row["name"]:catalog[row["id"]] for row in data["categories"]
                                  if catalog[row["id"]][0]!="UNSUPPORTED"},
                 "sampled_index":path.name}
        if path.name=="instances_val2017.json":
            return DiscoveryResult(0,[],"official_validation_reserved",details)
        eligible={cid for cid,(_,target) in catalog.items() if target==asset}
        requested=list(dict.fromkeys(ann["image_id"] for ann in data["annotations"] if ann["category_id"] in eligible))
        candidates=[]
        licenses={row["id"]:row["url"] for row in data.get("licenses",[])}
        by_image={row["id"]:row for row in data["images"]}
        ids={image_id for image_id in requested[:limit*4] if image_id in by_image}
        boxes,invalid=defaultdict(list),set()
        class_ids={label:cid for cid,label in CLASS_NAMES.items()}
        for annotation in data["annotations"]:
            image_id=annotation["image_id"]
            if image_id not in ids or not (label:=catalog.get(annotation["category_id"],(None,None))[1]):
                continue
            try:
                image=by_image[image_id]
                boxes[image_id].append(coco_boxes(annotation,self.id,class_ids[label],image["width"],image["height"]))
            except (TypeError,ValueError,KeyError):
                invalid.add(image_id)
        for image_id in requested[:limit*4]:
            if len(candidates)>=limit:
                break
            if not boxes[image_id] or image_id in invalid:
                continue
            image=by_image[image_id]
            url=(image.get("coco_url") or "").replace("http://","https://",1)
            license_url=licenses.get(image.get("license"),"")
            license=license_id(license_url)
            landing=(image.get("flickr_url") or image.get("original_landing_url") or "").replace("http://","https://",1)
            creator=plain(image.get("author") or image.get("creator") or "")
            if not (license and creator and public_https(landing,FLICKR) and public_https(url,COCO_MEDIA)
                    and re.fullmatch(r"/train2017/\d{12}\.jpg",urlsplit(url).path)):
                continue
            candidates.append(Candidate(self.id,str(image_id),"2017" if self.id=="coco" else "v1",asset,landing,url,license,
                                        license_url,creator,"coco:"+str(image_id),COCO_MEDIA,label_bytes(boxes[image_id]),
                                        geometry=(image["width"],image["height"]),annotation_license=self.annotation_license))
        return DiscoveryResult(len(requested),candidates,"photo_attribution_or_mapping_missing" if not candidates else None,details)


class OpenImagesAdapter:
    id="openimages-v7"
    catalog_url="https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv"

    def __init__(self, root: Path):
        self.index=root/"data/knowledge_inputs/openimages-v7"
        self.root=root

    def search(self, asset, query, limit, transport) -> DiscoveryResult:
        raw=transport.bytes(self.catalog_url,frozenset({"storage.googleapis.com"}),64*1024)
        catalog=dict(csv.reader(StringIO(raw.decode("utf-8-sig"))))
        mapping={mid:map_category(self.id,name) for mid,name in catalog.items()}
        details={"class_mapping":{name:mapping[mid] for mid,name in catalog.items() if mapping[mid][1] or mapping[mid][0]=="AMBIGUOUS"}}
        photos,annotations=self.index/"images.csv",self.index/"boxes.csv"
        if not all(path.is_file() and path.resolve().is_relative_to(self.root) and path.stat().st_size<=64*MIB
                   for path in (photos,annotations)):
            return DiscoveryResult(0,[],"bounded_annotation_index_missing",details)
        metadata={}
        with photos.open(encoding="utf-8-sig",newline="") as stream:
            for row in csv.DictReader(stream):
                license=license_id(row.get("License",""))
                creator=plain(row.get("Author",""))
                identity=row.get("ImageID","")
                landing=row.get("OriginalLandingURL","")
                if (re.fullmatch("[a-f0-9]{16}",identity) and row.get("Subset")=="train" and license and creator
                        and row.get("Rotation") in ("0","0.0") and public_https(landing,FLICKR)):
                    metadata[identity]=(row,license,creator)
        boxes,invalid=defaultdict(list),set()
        hits=set()
        class_ids={label:cid for cid,label in CLASS_NAMES.items()}
        with annotations.open(encoding="utf-8-sig",newline="") as stream:
            for row in csv.DictReader(stream):
                identity=row.get("ImageID","")
                target=mapping.get(row.get("LabelName"),(None,None))[1]
                if identity not in metadata or not target:
                    continue
                if target==asset:
                    hits.add(identity)
                try:
                    if any(row.get(key)!="0" for key in ("IsGroupOf","IsDepiction","IsInside")) or row.get("Confidence")!="1":
                        raise ValueError("label_unsuitable")
                    x1,y1,x2,y2=(float(row[key]) for key in ("XMin","YMin","XMax","YMax"))
                    boxes[identity].append(yolo_box(class_ids[target],x1,y1,x2-x1,y2-y1))
                except (KeyError,ValueError):
                    invalid.add(identity)
        candidates=[]
        for identity in sorted(hits-invalid)[:limit]:
            row,license,creator=metadata[identity]
            url=f"https://open-images-dataset.s3.amazonaws.com/train/{identity}.jpg"
            candidates.append(Candidate(self.id,identity,"v7",plain(row.get("Title","")),row["OriginalLandingURL"],url,
                                        license,row["License"],creator,"openimages:"+identity,OPEN_IMAGES_MEDIA,
                                        label_bytes(boxes[identity]),annotation_license="CC-BY-4.0"))
        return DiscoveryResult(len(hits),candidates,"photo_or_annotations_unverified" if not candidates else None,details)


class HubDiscovery:
    id="dataset-discovery"

    def search(self, asset, query, limit, transport) -> DiscoveryResult:
        rows=transport.json("https://huggingface.co/api/datasets",frozenset({"huggingface.co"}),
                            {"search":query.replace(" ","-"),"limit":limit,"filter":"task_categories:object-detection"})
        candidates=[]
        for row in rows[:limit]:
            name=row.get("id","")
            if re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?",name) and not row.get("private") and not row.get("gated"):
                licenses=[tag.removeprefix("license:") for tag in row.get("tags",[]) if tag.startswith("license:")]
                candidates.append({"id":name,"url":"https://huggingface.co/datasets/"+name,"license_tags":licenses,
                                   "status":"awaiting_image_and_annotation_provenance"})
        return DiscoveryResult(len(rows),[],"metadata_only",{"datasets":candidates})


def adapters(root: Path) -> dict[str,SourceAdapter]:
    sources=(CommonsAdapter(),OpenverseAdapter(),OpenImagesAdapter(root),CocoAdapter("coco",root),
             CocoAdapter("lvis",root),CocoAdapter("objects365",root),HubDiscovery())
    return {adapter.id:adapter for adapter in sources}
