import {COLORS} from './helpers.mjs';
import {btn,h,svg} from './ui.mjs';

const between=(n,min,max)=>Math.max(min,Math.min(max,n));
const safePoint=(point,width,height)=>({x:between(point.x,0,width),y:between(point.y,0,height)});

export function drawnBox(start,end,width,height){
  const a=safePoint(start,width,height),b=safePoint(end,width,height);
  if(a.x===b.x||a.y===b.y)return null;
  return {x1:Math.min(a.x,b.x),y1:Math.min(a.y,b.y),x2:Math.max(a.x,b.x),y2:Math.max(a.y,b.y)};
}

export function movedBox(box,dx,dy,width,height){
  dx=between(dx,-box.x1,width-box.x2);dy=between(dy,-box.y1,height-box.y2);
  return {x1:box.x1+dx,y1:box.y1+dy,x2:box.x2+dx,y2:box.y2+dy};
}

export function resizedBox(box,handle,point,width,height){
  const {x,y}=safePoint(point,width,height);
  const minWidth=Math.min(.35,box.x2-box.x1),minHeight=Math.min(.35,box.y2-box.y1);
  const next={...box};
  if(handle.includes('w'))next.x1=Math.min(x,box.x2-minWidth);
  if(handle.includes('e'))next.x2=Math.max(x,box.x1+minWidth);
  if(handle.includes('n'))next.y1=Math.min(y,box.y2-minHeight);
  if(handle.includes('s'))next.y2=Math.max(y,box.y1+minHeight);
  return next;
}

export function historyOf(initial=[]){
  let items=[structuredClone(initial)],index=0;
  return {
    get boxes(){return items[index];},
    get undoable(){return index>0;},
    get redoable(){return index<items.length-1;},
    push(boxes){
      if(JSON.stringify(items[index])===JSON.stringify(boxes))return;
      items=items.slice(Math.max(0,index-47),index+1);
      items.push(structuredClone(boxes));index=items.length-1;
    },
    undo(){if(index>0)index--;},
    redo(){if(index<items.length-1)index++;}
  };
}

export function createBoxViewer(sample,callbacks){
  const width=sample.width,height=sample.height;
  let view={x:0,y:0,width,height},boxes=[],baseline=[],selected=null,tool='select',gesture=null,shown=null;
  const canvas=svg('svg',{class:'annotation-canvas',role:'img','aria-label':'Ảnh gốc và khung nhãn đối tượng'});
  const image=svg('image',{href:sample.image_url||'',x:0,y:0,width,height,preserveAspectRatio:'none'});
  const original=svg('g',{class:'annotation-baseline','aria-hidden':'true'});
  const overlay=svg('g',{class:'annotation-overlay','aria-hidden':'true'});
  canvas.append(image,original,overlay);
  const zoomLabel=h('output',{class:'pill numeric'});
  const controls=h('div',{class:'actions annotation-viewer-tools'},
    btn('−','',()=>zoom(1/1.25)),btn('+','',()=>zoom(1.25)),zoomLabel,
    btn('Vừa khung','scan',fit),btn('Toàn màn hình','image',fullscreen));
  const host=h('div',{class:'annotation-viewer'},controls,canvas);
  if(!sample.image_url)host.append(h('p',{class:'annotation-image-error',role:'status'},'Ảnh gốc không còn trong kho.'));
  image.addEventListener('error',()=>host.append(h('p',{class:'annotation-image-error',role:'status'},'Không tải được ảnh gốc.')),{once:true});

  function setView(next){
    view={...next,x:between(next.x,0,width-next.width),y:between(next.y,0,height-next.height)};
    canvas.setAttribute('viewBox',[view.x,view.y,view.width,view.height].join(' '));
    zoomLabel.textContent=Math.round(width/view.width*100)+'%';
    paint();
  }
  function fit(){setView({x:0,y:0,width,height});}
  function zoom(factor,anchor={x:view.x+view.width/2,y:view.y+view.height/2}){
    const w=between(view.width/factor,width/12,width),h=height*w/width;
    setView({x:anchor.x-(anchor.x-view.x)*w/view.width,y:anchor.y-(anchor.y-view.y)*h/view.height,width:w,height:h});
  }
  function fullscreen(){
    if(document.fullscreenElement===host){document.exitFullscreen().catch(()=>{});return;}
    if(host.classList.contains('annotation-expanded')){host.classList.remove('annotation-expanded');return;}
    if(host.requestFullscreen)host.requestFullscreen().catch(()=>host.classList.add('annotation-expanded'));
    else host.classList.add('annotation-expanded');
  }
  function draw(item,isOriginal=false){
    const {x1,y1,x2,y2}=item.bbox;
    const active=!isOriginal&&selected===item.id;
    const shape=svg('rect',{x:x1,y:y1,width:x2-x1,height:y2-y1,stroke:COLORS[item.class_id],
      'stroke-width':active?3:2,'vector-effect':'non-scaling-stroke',
      class:isOriginal?'annotation-baseline-box':active?'annotation-box selected':'annotation-box'});
    if(!isOriginal)shape.dataset.box=item.id;
    if(isOriginal||!active||tool!=='select')return shape;
    const size=6*view.width/Math.max(1,canvas.clientWidth);
    const points={nw:[x1,y1],n:[(x1+x2)/2,y1],ne:[x2,y1],e:[x2,(y1+y2)/2],se:[x2,y2],s:[(x1+x2)/2,y2],
      sw:[x1,y2],w:[x1,(y1+y2)/2]};
    return [shape,...Object.entries(points).map(([edge,[x,y]])=>{
      if(edge.length===1&&Math.min(x2-x1,y2-y1)<4*size)return null;
      const dot=svg('rect',{x:x-size/2,y:y-size/2,width:size,height:size,'data-box':item.id,'data-edge':edge,
        class:'annotation-handle',style:'cursor:'+edge+'-resize'});
      return dot;
    }).filter(Boolean)];
  }
  function paint(){
    original.replaceChildren(...baseline.map(item=>draw(item,true)));
    const display=shown||boxes;
    overlay.replaceChildren(...display.flatMap(item=>draw(item)));
    canvas.dataset.tool=tool;
  }
  function point(event,matrix=canvas.getScreenCTM()?.inverse()){
    return matrix&&new DOMPoint(event.clientX,event.clientY).matrixTransform(matrix);
  }
  function cancel(){
    gesture=null;shown=null;paint();
    host.classList.remove('annotation-expanded');
  }
  canvas.addEventListener('wheel',event=>{
    if(!event.ctrlKey&&!event.metaKey)return;
    event.preventDefault();
    zoom(event.deltaY<0?1.2:1/1.2,point(event)||undefined);
  },{passive:false});
  canvas.addEventListener('pointerdown',event=>{
    if(event.button!==0||gesture||!sample.image_url)return;
    const matrix=canvas.getScreenCTM()?.inverse(),start=point(event,matrix);
    if(!start||start.x<0||start.x>width||start.y<0||start.y>height)return;
    event.preventDefault();
    const target=event.target.closest('[data-box]');
    const box=boxes.find(item=>item.id===target?.dataset.box);
    if(tool==='select'&&!box){callbacks.select(null);return;}
    if(tool==='select')callbacks.select(box.id);
    gesture={pointer:event.pointerId,matrix,start,originalView:view,box,edge:target?.dataset.edge,kind:tool};
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove',event=>{
    if(gesture?.pointer!==event.pointerId)return;
    const now=point(event,gesture.matrix);
    const {start,box,edge,kind,originalView}=gesture;
    const dx=now.x-start.x,dy=now.y-start.y;
    if(kind==='pan'){setView({...originalView,x:originalView.x-dx,y:originalView.y-dy});return;}
    if(kind==='add'){
      const bbox=drawnBox(start,now,width,height);
      shown=bbox?[...boxes,{id:'drawing',class_id:callbacks.classId(),bbox}]:null;
    }else{
      const bbox=edge?resizedBox(box.bbox,edge,now,width,height):movedBox(box.bbox,dx,dy,width,height);
      shown=boxes.map(item=>item.id===box.id?{...item,bbox}:item);
    }
    paint();
  });
  function end(event,commit){
    if(gesture?.pointer!==event.pointerId)return;
    const kind=gesture.kind,updated=shown;
    gesture=null;shown=null;
    if(commit&&updated&&kind==='add'){
      const item={...updated.at(-1),id:callbacks.newId(),origin_id:null,small:false,occluded:false};
      callbacks.change([...boxes,item],item.id);
    }else if(commit&&updated&&kind==='select')callbacks.change(updated,selected);
    else paint();
  }
  canvas.addEventListener('pointerup',event=>end(event,true));
  canvas.addEventListener('pointercancel',event=>end(event,false));
  canvas.addEventListener('lostpointercapture',event=>end(event,false));
  const observer=new ResizeObserver(paint);
  observer.observe(canvas);
  fit();
  return {host,fit,cancel,dispose:()=>{observer.disconnect();cancel();},
    update(next){({boxes,baseline,selected,tool}=next);paint();}};
}
