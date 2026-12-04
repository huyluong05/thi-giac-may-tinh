import {assetUrl, clippedBox, COLORS, csvText, number, percent} from './helpers.mjs';
import {btn, check, dateText, download, field, h, icon, iconBtn, imageAsset, kindText, label, panel, pill, placeholder,
  progress, select, shortId, svg, table, tag, toast} from './ui.mjs';

const suffix=job=>job.id.slice(0,12);
const assetHref=source=>{try{return assetUrl(source);}catch{return null;}};

function captionInk(color){
  const linear=part=>{
    const channel=parseInt(part,16)/255;
    return channel<=.04045?channel/12.92:((channel+.055)/1.055)**2.4;
  };
  const luminance=.2126*linear(color.slice(1,3))+.7152*linear(color.slice(3,5))+.0722*linear(color.slice(5,7));
  return luminance>.179?'#000':'#fff';
}

function exportRows(job){
  return [['Ảnh','Lớp','Tin cậy (%)','x1','y1','x2','y2'],...job.images.flatMap(image=>image.detections.map(d=>{
    const box=clippedBox(d.bbox,image.width,image.height);
    return [image.filename,d.class_name,(d.confidence*100).toFixed(2),box?.x1,box?.y1,box?.x2,box?.y2];
  }))];
}

export function renderResult(container,job,ctx,{initialIndex=0,archived=false}={}){
  if(!job.images.length){
    container.replaceChildren(placeholder('Không có ảnh trong kết quả','Hãy mở một kết quả khác.'));
    return;
  }
  let index=Math.min(Math.max(initialIndex,0),job.images.length-1), selected=null, hovered=null, page=0;
  let classFilter='', confidence=0, search='', sort='source', view='boxes';
  const hiddenClasses=new Set();
  let zoom=1, x=0, y=0, drag=null, suppressClick=false, closing=false;
  let previousSelected=null,previousHovered=null;
  const overlay=new Map(),rowNodes=new Map(),badgeNodes=new Map();
  const imageNav=h('div',{class:'result-image-nav','aria-label':'Ảnh trong phiên'});
  const display=h('div',{class:'image-display'});
  const viewport=h('div',{class:'viewer-viewport',tabindex:'0','aria-label':'Khung xem ảnh. Dùng các phím mũi tên để dịch ảnh khi phóng to.'},display);
  const resultInfo=h('p',{class:'subtle viewer-meta'});
  const imageStats=h('div',{class:'result-totals image-stats','aria-live':'polite'});
  const status=h('span',{class:'viewer-zoom numeric','aria-live':'polite'});
  const canvas=h('div',{class:'viewer'},viewport);
  const expansion=h('dialog',{class:'viewer-fallback','aria-label':'Khung ảnh toàn màn hình'});
  const origin=document.createComment('viewer position');
  const list=h('div',{class:'detection-list'});
  const listCount=h('span',{class:'subtle numeric','aria-live':'polite'});
  const perPage=30;
  const image=()=>job.images[index];

  function transform(){
    const photo=display.querySelector('.photo-canvas');
    const width=view==='compare'?display.offsetWidth:photo?.offsetWidth||0;
    const height=view==='compare'?display.offsetHeight:photo?.offsetHeight||0;
    const spanX=zoom>1?Math.max(0,(width*zoom-viewport.clientWidth)/2):0;
    const spanY=zoom>1?Math.max(0,(height*zoom-viewport.clientHeight)/2):0;
    x=Math.max(-spanX,Math.min(spanX,x));y=Math.max(-spanY,Math.min(spanY,y));
    display.style.transform='translate('+x+'px,'+y+'px) scale('+zoom+')';
    status.textContent=Math.round(zoom*100)+'%';
    viewport.classList.toggle('zoomed',zoom>1);
    zoomOut.disabled=zoom<=1;
    zoomIn.disabled=zoom>=6;
  }
  function zoomBy(factor){zoom=Math.max(1,Math.min(6,zoom*factor));transform();}
  function reset(){zoom=1;x=0;y=0;transform();}
  function highlight(){
    for(const id of new Set([selected,hovered,previousSelected,previousHovered])){
      overlay.get(id)?.classList.toggle('selected',id===selected);
      overlay.get(id)?.classList.toggle('hovered',id===hovered);
      rowNodes.get(id)?.classList.toggle('selected',id===selected);
      rowNodes.get(id)?.classList.toggle('hovered',id===hovered);
      badgeNodes.get(id)?.setAttribute('aria-pressed',String(id===selected));
    }
    previousSelected=selected;previousHovered=hovered;
  }
  const qualifies=d=>!hiddenClasses.has(d.class_id)&&(!classFilter||String(d.class_id)===classFilter)&&d.confidence>=confidence&&
    (!search||[d.class_name,label(d.class_name)].some(text=>text.toLocaleLowerCase('vi').includes(search)));
  function filtered(){
    const rows=image().detections.map((d,id)=>({d,id})).filter(({d})=>qualifies(d));
    if(sort==='confidence')rows.sort((a,b)=>b.d.confidence-a.d.confidence||a.id-b.id);
    if(sort==='class')rows.sort((a,b)=>label(a.d.class_name).localeCompare(label(b.d.class_name),'vi')||a.id-b.id);
    return rows;
  }
  function choose(id,fromImage=false){
    selected=selected===id?null:id;
    if(selected!==null&&!fromImage&&['original','annotated'].includes(view)){
      view=mode.value='boxes';
      renderCanvas();
    }
    if(fromImage&&selected!==null){
      const item=filtered().findIndex(row=>row.id===id);
      if(item!==-1&&Math.floor(item/perPage)!==page){page=Math.floor(item/perPage);renderRows();}
      rowNodes.get(id)?.scrollIntoView({block:'nearest',behavior:'instant'});
    }
    highlight();
  }

  function boxesLayer(img){
    const layer=svg('svg',{class:'box-layer',viewBox:'0 0 '+img.width+' '+img.height,'aria-hidden':'true'});
    const labelScale=Math.max(1,Math.max(img.width,img.height)/900);
    const rows=filtered(),captions=[];
    for(const {d,id} of rows){
      const box=clippedBox(d.bbox,img.width,img.height);
      if(!box)continue;
      const color=COLORS[d.class_id]||'#2563eb';
      const group=svg('g',{class:'box-group'});
      const rect=svg('rect',{x:box.x1,y:box.y1,width:box.x2-box.x1,height:box.y2-box.y1,
        stroke:color,'stroke-width':ctx.preferences.lineWidth,'vector-effect':'non-scaling-stroke',fill:'transparent'});
      group.append(rect);
      if(ctx.preferences.labels||ctx.preferences.scores){
        const words=[ctx.preferences.labels?label(d.class_name):'',ctx.preferences.scores?Math.round(d.confidence*100)+'%':''].filter(Boolean).join(' ');
        const size=14*labelScale,line=Math.min(img.height,size*1.45);
        const width=Math.min(img.width,(words.length*8+12)*labelScale);
        const left=Math.min(box.x1,Math.max(0,img.width-width));
        const preferred=Math.min(Math.max(0,box.y1-line),img.height-line);
        const positions=[preferred,preferred-line,preferred-2*line,box.y2];
        const available=rows.length>120?null:positions.find(top=>top>=0&&top+line<=img.height&&
          !captions.some(cap=>left<cap.right&&left+width>cap.left&&top<cap.bottom&&top+line>cap.top));
        const top=available??preferred;
        if(available!==undefined&&available!==null)captions.push({left,right:left+width,top,bottom:top+line});
        const captionClass='box-caption'+(available==null?' crowded':'');
        group.append(svg('rect',{x:left,y:top,width,height:line,fill:color,rx:2*labelScale,class:captionClass}));
        const text=svg('text',{x:left+5*labelScale,y:top+line*.73,fill:captionInk(color),'font-size':size,class:captionClass});
        text.textContent=words;group.append(text);
      }
      group.addEventListener('click',()=>{if(!suppressClick)choose(id,true);});
      group.addEventListener('pointerenter',()=>{hovered=id;highlight();});
      group.addEventListener('pointerleave',()=>{hovered=null;highlight();});
      overlay.set(id,group);layer.append(group);
    }
    return layer;
  }
  function canvasImg(img,variant,boxes){
    const canvas=h('div',{class:'photo-canvas'});
    canvas.style.aspectRatio=img.width+' / '+img.height;
    canvas.style.maxWidth='min(100%, calc(var(--canvas-height) * '+(img.width/img.height)+'))';
    const photo=imageAsset(variant==='annotated'?img.annotated_url:img.original_url,
      {alt:img.filename,draggable:'false',width:img.width,height:img.height});
    photo.addEventListener('error',()=>photo.replaceWith(placeholder('Không đọc được ảnh','Tệp ảnh của kết quả này không khả dụng.',[],'image')));
    canvas.append(photo);
    if(boxes)canvas.append(boxesLayer(img));
    return canvas;
  }
  function renderCanvas(){
    overlay.clear();
    const img=image();
    if(view==='compare')display.replaceChildren(
      h('div',{class:'compare-cell'},pill('Ảnh gốc'),canvasImg(img,'original',false)),
      h('div',{class:'compare-cell'},pill('Ảnh có box'),canvasImg(img,'original',true)));
    else display.replaceChildren(canvasImg(img,view==='annotated'?'annotated':'original',view==='boxes'));
    display.classList.toggle('compare',view==='compare');
    highlight();transform();
  }
  function renderRows(){
    const img=image(),items=filtered();
    listCount.textContent=number(items.length)+' / '+number(img.total)+' đối tượng';
    rowNodes.clear();badgeNodes.clear();
    if(!items.length){
      list.replaceChildren(placeholder(img.total?'Không khớp bộ lọc':'Không phát hiện đối tượng',
        img.total?'Thử điều chỉnh lớp hoặc mức tin cậy.':'Dùng ảnh rõ hơn, giảm mức tin cậy hoặc bật dò thêm đối tượng nhỏ.',[],'search'));
      return;
    }
    page=Math.min(page,Math.ceil(items.length/perPage)-1);
    const cards=items.slice(page*perPage,(page+1)*perPage).map(({d,id})=>{
      const box=clippedBox(d.bbox,img.width,img.height);
      const coordinates=box?Object.values(box).map(v=>Math.round(v)).join(', ')+' px':'—';
      const pick=btn('',null,()=>choose(id),{className:'detection-pick','aria-pressed':'false','aria-label':'Chọn đối tượng '+(id+1)+' '+label(d.class_name)});
      pick.append(h('span',{class:'detection-name'},tag(d.class_name,d.class_id),pill(percent(d.confidence),'blue')),
        h('small',{class:'numeric subtle'},'Box '+(id+1)+' · Class '+d.class_id+' · '+coordinates));
      const card=h('div',{class:'detection-card',onpointerenter:()=>{hovered=id;highlight();},onpointerleave:()=>{hovered=null;highlight();}},
        pick,iconBtn('Phản hồi đối tượng '+(id+1),'message',()=>ctx.openFeedback(job,index,id)));
      rowNodes.set(id,card);badgeNodes.set(id,pick);return card;
    });
    list.replaceChildren(...cards);
    if(items.length>perPage)list.append(h('div',{class:'pagination'},
      iconBtn('Trang đối tượng trước','back',()=>{page--;renderRows();},{disabled:page===0}),
      h('span',{},(page+1)+' / '+Math.ceil(items.length/perPage)),
      iconBtn('Trang đối tượng sau','arrow',()=>{page++;renderRows();},{disabled:(page+1)*perPage>=items.length})));
    highlight();
  }
  function refilter(){selected=null;hovered=null;page=0;renderCanvas();renderRows();}
  function switchImage(next){
    index=next;selected=null;hovered=null;page=0;zoom=ctx.preferences.zoom;x=0;y=0;
    const img=image();
    resultInfo.textContent=img.filename+' · '+img.width+' × '+img.height+' px';
    const mean=img.detections.length?img.detections.reduce((total,item)=>total+item.confidence,0)/img.detections.length:null;
    imageStats.replaceChildren(pill(number(new Set(img.detections.map(d=>d.class_id)).size)+' lớp trong ảnh'),
      pill('Tin cậy trung bình '+percent(mean)));
    const review=img.cross_view;
    if(review&&review.state!=='skipped'){
      const title={agreement:'Hai góc nhìn nhất quán',conflict:'Hai góc nhìn mâu thuẫn',
        inconclusive:'Chưa đủ bằng chứng',unavailable:'Kiểm tra góc nhìn không khả dụng'}[review.state];
      imageStats.append(pill(title,review.state==='conflict'?'amber':'blue'));
      if(review.state==='conflict')imageStats.append(h('small',{class:'subtle'},
        number(review.conflicting)+' vị trí khác lớp · '+number(review.primary_only)+' chỉ có ở ảnh gốc · '+
        number(review.alternate_only)+' chỉ có ở ảnh lật'));
    }
    for(const [i,node] of Array.from(imageNav.children).entries())node.setAttribute('aria-pressed',String(i===index));
    for(const [variant,anchor] of [['original',original],['annotated',annotated]]){
      const url=assetHref(img[variant+'_url']);
      if(url){anchor.href=url;anchor.hidden=false;}else{anchor.removeAttribute('href');anchor.hidden=true;}
    }
    renderCanvas();renderRows();
  }
  job.images.forEach((img,i)=>{
    const button=btn('',null,()=>switchImage(i),{className:'image-tab','aria-pressed':'false',title:img.filename});
    button.append(imageAsset(img.original_url,{alt:'',loading:'lazy'}),h('span',{},img.filename),pill(number(img.total)));
    imageNav.append(button);
  });
  viewport.addEventListener('pointerdown',event=>{
    suppressClick=false;
    if(zoom<=1||event.button!==0||!event.isPrimary)return;
    drag={id:event.pointerId,px:event.clientX,py:event.clientY,x,y,moved:false};
  });
  viewport.addEventListener('pointermove',event=>{
    if(!drag||drag.id!==event.pointerId||!(event.buttons&1))return;
    const dx=event.clientX-drag.px,dy=event.clientY-drag.py;
    if(!drag.moved&&Math.abs(dx)+Math.abs(dy)<4)return;
    if(!drag.moved)viewport.setPointerCapture(event.pointerId);
    drag.moved=true;x=drag.x+dx;y=drag.y+dy;transform();
  });
  for(const action of ['pointerup','pointercancel','lostpointercapture'])viewport.addEventListener(action,event=>{
    if(drag?.id!==event.pointerId)return;
    suppressClick=drag.moved;drag=null;
  });
  viewport.addEventListener('keydown',event=>{
    if(zoom<=1)return;
    const delta={ArrowLeft:[-30,0],ArrowRight:[30,0],ArrowUp:[0,-30],ArrowDown:[0,30]}[event.key];
    if(delta){event.preventDefault();x+=delta[0];y+=delta[1];transform();}
  });

  const original=h('a',{class:'button',download:''},icon('download',16),'Ảnh gốc');
  const annotated=h('a',{class:'button',download:''},icon('download',16),'Ảnh có box');
  const zoomOut=iconBtn('Thu nhỏ','minus',()=>zoomBy(.8));
  const zoomIn=iconBtn('Phóng to','plus',()=>zoomBy(1.25));
  const full=iconBtn('Toàn màn hình','expand',toggleFullscreen,{'aria-pressed':'false'});
  const mode=select([['boxes','Ảnh có box tương tác'],['original','Ảnh gốc'],['annotated','Ảnh box từ máy chủ'],['compare','So sánh hai ảnh']],
    {'aria-label':'Chế độ xem ảnh',onchange:e=>{view=e.target.value;reset();renderCanvas();}},view);
  function fullscreenState(){
    const expanded=expansion.open||document.fullscreenElement===canvas;
    const text=expanded?'Thoát toàn màn hình':'Toàn màn hình';
    full.title=text;
    full.setAttribute('aria-label',text);
    full.setAttribute('aria-pressed',String(expanded));
    transform();
  }
  function closeExpansion(restoreFocus=true){
    if(!expansion.open)return;
    expansion.close();
    origin.after(canvas);origin.remove();expansion.remove();
    fullscreenState();
    if(restoreFocus)full.focus({preventScroll:true});
  }
  async function toggleFullscreen(){
    if(expansion.open){closeExpansion();return;}
    if(document.fullscreenElement===canvas){await document.exitFullscreen().catch(()=>{});return;}
    if(document.fullscreenEnabled&&canvas.requestFullscreen){
      try{await canvas.requestFullscreen();return;}catch{}
    }
    if(closing)return;
    canvas.before(origin);
    container.append(expansion);expansion.append(canvas);expansion.showModal();
    fullscreenState();full.focus({preventScroll:true});
  }
  expansion.addEventListener('cancel',event=>{event.preventDefault();closeExpansion();});
  canvas.addEventListener('fullscreenchange',fullscreenState);
  const tools=h('div',{class:'viewer-tools'},
    mode,
    h('div',{class:'actions zoom-tools'},zoomOut,status,
      zoomIn,iconBtn('Vừa khung / đặt lại','refresh',reset),full));
  const options=h('details',{class:'viewer-options'},h('summary',{},'Tùy chọn box'),
    h('div',{class:'actions'},check('Nhãn lớp',ctx.preferences.labels,e=>{ctx.save({labels:e.target.checked});renderCanvas();}),
      check('Điểm tin cậy',ctx.preferences.scores,e=>{ctx.save({scores:e.target.checked});renderCanvas();}),
      field('Độ dày box',select(Array.from({length:6},(_,i)=>[i+1,(i+1)+' px']),
        {onchange:e=>{ctx.save({lineWidth:Number(e.target.value)});renderCanvas();}},ctx.preferences.lineWidth))));
  canvas.prepend(tools);canvas.append(options,resultInfo,imageStats);
  const filters=h('div',{class:'result-filters'},
    field('Tìm lớp',h('input',{type:'search',placeholder:'Tên đối tượng',oninput:e=>{search=e.target.value.trim().toLocaleLowerCase('vi');refilter();}})),
    field('Lọc theo lớp',select([['','Tất cả lớp'],...ctx.classes.map(c=>[c.id,label(c.name)])],{onchange:e=>{classFilter=e.target.value;refilter();}})),
    field('Tin cậy ≥',h('input',{type:'number',min:0,max:100,step:1,value:0,oninput:e=>{confidence=Math.min(100,Math.max(0,Number(e.target.value)||0))/100;refilter();}})),
    field('Sắp xếp',select([['source','Thứ tự gốc'],['confidence','Tin cậy cao trước'],['class','Theo lớp']],{onchange:e=>{sort=e.target.value;page=0;renderRows();}})));
  const totals=h('div',{class:'result-totals'},
    pill(kindText(job.kind),'blue'),pill(number(job.number_of_images)+' ảnh'),pill(number(job.raw_total)+' phát hiện gốc'),
    job.kind==='inventory'&&job.options.deduplicate?pill(number(job.inventory_total)+' đối tượng sau gộp ước lượng'):null,
    job.options.deduplicate?pill(number(job.duplicates_removed)+' lượt trùng'):null,
    ctx.kind==='user'?null:pill('Model '+shortId(job.model_id)),job.options.detail?pill('Dò ảnh nhỏ'):null,
    ctx.kind==='user'?null:pill(number(Math.round(job.elapsed_ms))+' ms'));
  const exports=h('div',{class:'actions export-actions'},original,annotated,
    btn('CSV','download',()=>download('asset-'+suffix(job)+'.csv',csvText(exportRows(job)),'text/csv;charset=utf-8')),
    btn('JSON','download',()=>download('asset-'+suffix(job)+'.json',JSON.stringify(job,null,2),'application/json')),
    btn('Sao chép',null,async()=>{try{
      await navigator.clipboard.writeText(kindText(job.kind)+' · '+job.number_of_images+' ảnh · '+job.raw_total+' phát hiện · '+job.inventory_total+' kiểm kê');
      toast('Đã sao chép tóm tắt.');
    }catch{toast('Trình duyệt chưa cấp quyền sao chép.','danger');}}),
    btn('In',null,()=>window.print()));
  const preview=h('section',{class:'panel result-pane'},h('header',{class:'panel-head'},h('div',{},h('h2',{},'Xem kết quả'),h('p',{},'Chọn vùng box hoặc đối tượng để đối chiếu.')),
    btn('Phản hồi ảnh','message',()=>ctx.openFeedback(job,index))),job.images.length>1?imageNav:null,canvas);
  const detections=h('section',{class:'panel result-aside'},h('header',{class:'panel-head'},h('div',{},h('h2',{},'Đối tượng'),listCount)),filters,list);
  const settings=h('details',{class:'panel result-settings',open:archived&&ctx.kind!=='user'?'':null},
    h('summary',{},'Thông tin phiên và tham số'),
    table(['Mã phiên','Thời gian','Model của phiên','Độ tin cậy','IoU','Cỡ suy luận','Ảnh nhỏ','Gộp trùng'],[
      [h('code',{title:job.id},shortId(job.id)),dateText(job.created_at),h('code',{title:job.model_id},shortId(job.model_id)),percent(job.options.confidence),percent(job.options.iou),
        String(job.options.image_size)+' px',job.options.detail?'Bật':'Tắt',job.options.deduplicate?'Bật':'Tắt']
    ],'Thông tin phiên'));
  const aggregateFields=['Lớp','Phát hiện gốc',...(job.options.deduplicate?['Sau gộp trùng']:[])];
  const peak=Math.max(1,...Object.values(job.raw_counts));
  const aggregate=ctx.classes.map(({id,name})=>({id,name,count:job.raw_counts[name]??0,dedup:job.inventory_counts[name]}));
  const aggregateTable=h('div',{});
  const presentOnly=check('Chỉ lớp có phát hiện',false,renderAggregate);
  function renderAggregate(){
    const rows=presentOnly.querySelector('input').checked?aggregate.filter(row=>row.count>0):aggregate;
    aggregateTable.replaceChildren(rows.length?table([...aggregateFields,'Tỷ trọng','Phân bố','Hiện box'],rows.map(({id,name,count,dedup})=>[
      tag(name,id),number(count),...(job.options.deduplicate?[number(dedup)]:[]),percent(job.raw_total?count/job.raw_total:null),
      progress(count,peak,'Lượt phát hiện '+label(name)),check(label(name),!hiddenClasses.has(id),e=>{
        if(e.target.checked)hiddenClasses.delete(id);else hiddenClasses.add(id);
        refilter();
      })
    ]),'Tổng hợp nhận diện'):placeholder('Chưa phát hiện đối tượng',null,[],'scan'));
  }
  renderAggregate();
  const aggregatePanel=panel('Tổng hợp theo lớp','Số phát hiện trên toàn bộ ảnh của phiên.',aggregateTable,[presentOnly,
    btn('CSV tổng hợp','download',()=>download('asset-'+suffix(job)+'-summary.csv',
      csvText([aggregateFields,...aggregate.map(({name,count,dedup})=>[name,count,...(job.options.deduplicate?[dedup]:[])])]),
      'text/csv;charset=utf-8'))]);
  container.replaceChildren(...[h('div',{class:'result-summary'},totals,exports),
    job.kind==='inventory'&&ctx.kind==='user'?h('p',{class:'subtle'},'Đối chiếu các tài sản xuất hiện ở nhiều góc trước khi chốt số tài sản thực tế.'):null,
    h('div',{class:'results-grid'},preview,detections),aggregatePanel,settings].filter(Boolean));
  const observer=new ResizeObserver(transform);
  observer.observe(viewport);
  switchImage(index);
  function dispose(){
    closing=true;
    ctx.signal.removeEventListener('abort',dispose);
    observer.disconnect();
    closeExpansion(false);
    if(document.fullscreenElement===canvas)document.exitFullscreen().catch(()=>{});
  }
  ctx.signal.addEventListener('abort',dispose,{once:true});
  return dispose;
}
