"""Bounded detail inference geometry; boxes are selected, never enlarged or unioned."""
from __future__ import annotations

import cv2
import numpy as np


def clip_boxes(rows: np.ndarray, width: int, height: int) -> np.ndarray:
    """Clip xyxy/conf/class rows to actual pixels and discard invalid predictions."""
    rows=np.asarray(rows,dtype=np.float32).reshape(-1,6).copy()
    rows=rows[np.isfinite(rows).all(axis=1)]
    rows[:,[0,2]]=np.clip(rows[:,[0,2]],0,width)
    rows[:,[1,3]]=np.clip(rows[:,[1,3]],0,height)
    valid=(rows[:,2]-rows[:,0]>=.01)&(rows[:,3]-rows[:,1]>=.01)
    valid&=(rows[:,4]>=0)&(rows[:,4]<=1)&(rows[:,5]>=0)&(rows[:,5]==np.floor(rows[:,5]))
    return rows[valid]


def detail_windows(width: int, height: int) -> list[tuple[int,int,int,int]]:
    """Cover corners and center with at most five overlapping crops, retaining full-image context."""
    if min(width,height)<64:
        return []
    w,h=round(width*.6),round(height*.6)
    origins=((0,0),(width-w,0),(0,height-h),(width-w,height-h),((width-w)//2,(height-h)//2))
    return list(dict.fromkeys((x,y,x+w,y+h) for x,y in origins))


def small_object_windows(width: int, height: int, tile_size: int=640,
                         overlap: float=.25, max_tiles: int=48) -> list[tuple[int,int,int,int]]:
    """Cover native pixels with overlapping tiles, increasing tile size only to bound work."""
    if any(isinstance(v,bool) or not isinstance(v,int) or v<1 for v in (width,height,tile_size,max_tiles)):
        raise ValueError("Image dimensions, tile size and tile budget must be positive integers")
    if not 0<overlap<1:
        raise ValueError("Tile overlap must be between zero and one")
    if min(width,height)<64 or max(width,height)<=tile_size:
        return []
    def positions(length: int, edge: int) -> list[int]:
        if length<=edge:
            return [0]
        stride=max(1,int(edge*(1-overlap)))
        count=int(np.ceil((length-edge)/stride))+1
        return [round(i*(length-edge)/(count-1)) for i in range(count)]
    edge=tile_size
    while True:
        xs,ys=positions(width,edge),positions(height,edge)
        if len(xs)*len(ys)<=max_tiles:
            break
        edge=max(edge+1,int(np.ceil(edge*1.15)))
    w,h=min(width,edge),min(height,edge)
    return [(x,y,x+w,y+h) for y in ys for x in xs
            if (x,y,x+w,y+h)!=(0,0,width,height)]


class ViewConsensus:
    """Track supporting views for extra detections, retaining actual boxes and bounded memory."""
    def __init__(self, iou: float, limit: int=3000, single_view_confidence: float=.7):
        self.iou,self.limit,self.single_view_confidence=iou,limit,single_view_confidence
        self.rows=np.empty((0,6),dtype=np.float32)
        self.votes=np.empty(0,dtype=np.int32)
        self.last_seen=np.empty(0,dtype=np.int32)
        self.view=0

    def add(self, rows: np.ndarray) -> None:
        """Count at most one supporting observation per view; never average or union rectangles."""
        self.view+=1
        for row in rows[np.argsort(-rows[:,4],kind="stable")]:
            intersection=np.maximum(0,np.minimum(row[2:4],self.rows[:,2:4])-np.maximum(row[:2],self.rows[:,:2])).prod(axis=1)
            area=(self.rows[:,2]-self.rows[:,0])*(self.rows[:,3]-self.rows[:,1])
            overlap=intersection/np.maximum(area+(row[2]-row[0])*(row[3]-row[1])-intersection,1e-12)
            overlap[self.rows[:,5]!=row[5]]=-1
            if len(overlap) and overlap.max()>self.iou:
                index=int(overlap.argmax())
                if self.last_seen[index]!=self.view:
                    self.votes[index]+=1;self.last_seen[index]=self.view
                if row[4]>self.rows[index,4]:
                    self.rows[index]=row
            else:
                self.rows=np.vstack((self.rows,row))
                self.votes=np.append(self.votes,1);self.last_seen=np.append(self.last_seen,self.view)
        if len(self.rows)>self.limit:
            keep=np.argsort(-self.rows[:,4],kind="stable")[:self.limit]
            self.rows,self.votes,self.last_seen=self.rows[keep],self.votes[keep],self.last_seen[keep]

    def confirmed(self) -> np.ndarray:
        """Keep repeated observations or a strong single view; confidence itself is unchanged."""
        return self.rows[(self.votes>=2)|(self.rows[:,4]>=self.single_view_confidence)].copy()


def restore_tile(rows: np.ndarray, window: tuple[int,int,int,int], width: int, height: int) -> np.ndarray:
    """Reject artificial crop-edge fragments; retain objects truncated at the original frame edge."""
    x,y,right,bottom=window
    w,h=right-x,bottom-y
    rows=clip_boxes(rows,w,h)
    keep=np.ones(len(rows),dtype=bool)
    if x>0:
        keep&=rows[:,0]>2
    if y>0:
        keep&=rows[:,1]>2
    if right<width:
        keep&=rows[:,2]<w-2
    if bottom<height:
        keep&=rows[:,3]<h-2
    rows=rows[keep].copy()
    rows[:,[0,2]]+=x
    rows[:,[1,3]]+=y
    return clip_boxes(rows,width,height)


def suppress_duplicates(rows: np.ndarray, iou: float, limit: int=3000) -> np.ndarray:
    """Apply class-aware NMS, preserving one original rectangle instead of expanding boxes."""
    if not len(rows):
        return rows
    order=np.argsort(-rows[:,4],kind="stable")
    selected=[]
    area=(rows[:,2]-rows[:,0])*(rows[:,3]-rows[:,1])
    while len(order) and len(selected)<limit:
        chosen=int(order[0]);selected.append(chosen)
        rest=order[1:]
        left=np.maximum(rows[chosen,:2],rows[rest,:2])
        right=np.minimum(rows[chosen,2:4],rows[rest,2:4])
        intersection=np.maximum(0,right-left).prod(axis=1)
        overlap=intersection/np.maximum(area[chosen]+area[rest]-intersection,1e-12)
        order=rest[(rows[rest,5]!=rows[chosen,5])|(overlap<=iou)]
    return rows[selected].copy()


def merge_views(base: np.ndarray, additions: np.ndarray, iou: float, limit: int=3000) -> np.ndarray:
    """Retain the original view's detections; add only unmatched class-aware extra candidates."""
    additions=suppress_duplicates(additions,iou,limit=limit)
    keep=np.ones(len(additions),dtype=bool)
    area=(additions[:,2]-additions[:,0])*(additions[:,3]-additions[:,1])
    for row in base:
        left=np.maximum(row[:2],additions[:,:2]);right=np.minimum(row[2:4],additions[:,2:4])
        intersection=np.maximum(0,right-left).prod(axis=1)
        overlap=intersection/np.maximum((row[2]-row[0])*(row[3]-row[1])+area-intersection,1e-12)
        keep&=(additions[:,5]!=row[5])|(overlap<=iou)
    return np.concatenate((base,additions[keep][:max(0,limit-len(base))]))


def draw_boxes(image: np.ndarray, detections: list[dict]) -> np.ndarray:
    """Draw exactly the supplied detections on a copy; do not run a model or add box padding."""
    canvas=image.copy()
    height,width=canvas.shape[:2]
    for detection in detections:
        box=detection["bbox"]
        values=np.array([[box["x1"],box["y1"],box["x2"],box["y2"],detection["confidence"],detection["class_id"]]])
        rows=clip_boxes(values,width,height)
        if not len(rows):
            continue
        x1,y1,x2,y2=rows[0,:4]
        start=(int(np.floor(x1)),int(np.floor(y1)))
        end=(min(width-1,int(np.ceil(x2))-1),min(height-1,int(np.ceil(y2))-1))
        cid=int(rows[0,5])
        color=((37*cid+70)%200+55,(67*cid+120)%200+55,(97*cid+40)%200+55)
        cv2.rectangle(canvas,start,end,color,1)
        label=f"{detection['class_name']} {detection['confidence']*100:.1f}%"
        cv2.putText(canvas,label,(start[0],max(12,start[1]-4)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
    return canvas
