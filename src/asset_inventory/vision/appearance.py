"""Lightweight local appearance comparison for labelled object crops."""

from math import ceil, floor

import cv2
import numpy as np


def appearance_vector(pixels: np.ndarray, box: tuple[float,float,float,float]) -> np.ndarray | None:
    """Extract unit-length HOG from a visible crop while preserving its aspect ratio."""
    height,width=pixels.shape[:2]
    x1,y1,x2,y2=box
    cropped=pixels[max(0,floor(y1)):max(0,min(height,ceil(y2))),
                   max(0,floor(x1)):max(0,min(width,ceil(x2)))]
    if min(cropped.shape[:2])<12:
        return None
    gray=cv2.cvtColor(cropped,cv2.COLOR_BGR2GRAY)
    h,w=gray.shape
    scale=64/max(h,w)
    scaled=cv2.resize(gray,(max(1,round(w*scale)),max(1,round(h*scale))),
                      interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    border=np.pad(scaled,(((64-scaled.shape[0])//2,(65-scaled.shape[0])//2),
                          ((64-scaled.shape[1])//2,(65-scaled.shape[1])//2)),mode="edge")
    hog=cv2.HOGDescriptor((64,64),(16,16),(8,8),(8,8),9)
    vector=hog.compute(border).ravel()
    length=np.linalg.norm(vector)
    return vector/length if length>0 else None


def nearest_classes(vector: np.ndarray, references: dict[int,np.ndarray]) -> list[tuple[int,float]]:
    """Rank classes by the mean cosine similarity of up to three nearest reference crops."""
    result=[]
    for cid,matrix in references.items():
        similarity=matrix@vector
        count=min(3,len(similarity))
        if count:
            result.append((cid,float(np.partition(similarity,len(similarity)-count)[-count:].mean())))
    return sorted(result,key=lambda row:(-row[1],row[0]))
