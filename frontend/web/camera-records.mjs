import {api,endpoint} from './api.mjs';
import {clippedBox,COLORS,number,percent} from './helpers.mjs';
import {btn,dateText,download,field,h,heading,kpi,label,link,loading,megabytes,panel,pill,placeholder,refreshError,
  select,shortId,svg,table,tag,toast} from './ui.mjs';
import {conditionLabel,outcomeLabel,reasonLabel,reviewLabel,sessionLabel,videoOffset} from './camera-labels.mjs';

const route=(suffix,params)=>endpoint('camera/'+suffix,params);
const validId=id=>/^[a-f0-9]{32}$/.test(id||'');
const request=(path,body)=>api(path,{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify(body),signal:AbortSignal.timeout(12000)});
const reasonText=reason=>reasonLabel[reason]||reason;
const failureText=error=>error.name==='TimeoutError'?'Chưa xác nhận được thao tác. Hãy tải lại trạng thái trước khi thử lại.':error.message;

function attemptHistory(id,ctx){
  const body=h('div',{class:'page-stack'},loading());
  const outcomes=select([['','Mọi kết quả'],...Object.entries(outcomeLabel)],{'aria-label':'Lọc kết quả nhật ký',onchange:()=>load(0)});
  const refresh=btn('Làm mới','refresh',()=>load(offset));
  let offset=0,requestVersion=0;
  const page=panel('Nhật ký lọc mẫu','Mỗi dòng là một lần kiểm tra frame của phiên '+shortId(id)+'.',body,
    [outcomes,refresh,link('Đóng nhật ký','close','#camera-data')]);
  async function load(next){
    offset=next;
    const version=++requestVersion;
    refresh.disabled=true;body.replaceChildren(loading());
    try{
      const data=await api(route('sessions/'+id+'/attempts',{limit:25,offset,outcome:outcomes.value}),{signal:ctx.signal});
      if(ctx.signal.aborted||version!==requestVersion)return;
      const rows=data.items.map(item=>[h('code',{},shortId(item.frame_id)),dateText(item.created_at),
        pill(outcomeLabel[item.outcome],item.outcome==='saved'?'green':'amber'),reasonText(item.reason),
        percent(item.quality?.score),percent(item.priority?.score),
        (item.quality?.warnings||[]).map(reasonText).join(' · ')||'—',
        item.sample_id?link('Mở mẫu','arrow','#camera-review?sample='+item.sample_id):'—']);
      if(!rows.length){body.replaceChildren(placeholder('Chưa có lượt phù hợp','Chọn loại kết quả khác hoặc kiểm tra phiên đang thu thập.'));return;}
      body.replaceChildren(table(['Frame','Thời điểm','Kết quả','Lý do','Chất lượng','Ưu tiên','Cảnh báo','Mẫu'],rows,'Nhật ký lọc mẫu'),
        h('div',{class:'pagination'},number(offset+1)+'–'+number(offset+rows.length)+' / '+number(data.total),
          h('div',{class:'actions'},btn('Trước','back',()=>load(Math.max(0,offset-25)),{disabled:offset===0}),
            btn('Sau','arrow',()=>load(offset+25),{disabled:offset+rows.length>=data.total}))));
    }catch(error){if(!ctx.signal.aborted&&version===requestVersion)body.replaceChildren(refreshError(error,()=>load(next)));}
    finally{if(version===requestVersion)refresh.disabled=false;}
  }
  load(0);
  return page;
}

export function cameraDataPage(host,ctx){
  const body=h('div',{class:'page-stack'},loading());
  const refresh=btn('Làm mới','refresh',load);
  const sessionId=ctx.params.get('attempts');
  host.replaceChildren(heading('Tiến độ thu thập camera','Theo dõi số mẫu, mức độ đa dạng theo lớp và các phiên đã ghi.',
    [refresh,link('Mở camera','image','#camera','button primary'),link('Duyệt mẫu','list','#camera-review')]),
    validId(sessionId)?attemptHistory(sessionId,ctx):null,body);
  async function load(){
    refresh.disabled=true;body.replaceChildren(loading());
    try{
      const [data,history]=await Promise.all([api(route('stats'),{signal:ctx.signal}),api(route('sessions',{limit:15}),{signal:ctx.signal})]);
      if(ctx.signal.aborted)return;
      const cards=h('div',{class:'kpi-grid four'},kpi('Ảnh đã thu',number(data.samples),'image',megabytes(data.bytes_used)),
        kpi('Chờ duyệt',number(data.images_pending),'list','Bao gồm mẫu chuyển duyệt chi tiết'),
        kpi('Lượt loại',number(data.rejected_attempts),'close','Lọc chất lượng, trùng và ưu tiên'),
        kpi('Ảnh gần trùng',number(data.near_duplicates),'layers',number(data.exact_duplicates)+' lượt trùng hoàn toàn'));
      const rows=data.classes.map(c=>[
        tag(c.class_name,c.class_id),number(c.class_id),number(c.samples),number(c.pending),number(c.rejected),number(c.verified),
        number(c.near_duplicates),number(c.physical_assets),number(c.sessions),number(c.quality_warnings),
        Object.entries(c.conditions).map(([key,count])=>(conditionLabel[key]||key)+' '+number(count)).join(' · ')||'—',
        Number.isFinite(c.ap50)?pill(percent(c.ap50),c.ap50<.75?'amber':'blue'):'—'
      ]);
      const sessions=history.items.map(s=>[
        h('strong',{},s.name),s.mode==='guided'?'Có hướng dẫn':'Thông minh',s.source.startsWith('video-')?'Video':'Camera',pill(sessionLabel[s.state]),
        ctx.classes.some(c=>c.id===s.target_class_id)?label(ctx.classes.find(c=>c.id===s.target_class_id).name):'—',
        h('span',{},s.asset_code||'—'),dateText(s.started_at),number(s.saved),number(s.pending),
        link('Xem mẫu','arrow','#camera-review?session='+s.id),
        link('Nhật ký lọc','list','#camera-data?attempts='+s.id),
        s.state!=='ended'?btn('Kết thúc',null,async event=>{
          const button=event.currentTarget;
          button.disabled=true;
          try{await request(route('sessions/'+s.id+'/control'),{action:'end'});load();}
          catch(error){if(!ctx.signal.aborted){button.disabled=false;toast(failureText(error),'danger');}}
        }):'—'
      ]);
      body.replaceChildren(cards,panel('10 lớp tài sản',
        'Một ảnh có thể góp vào nhiều lớp. AP50 lấy từ báo cáo khớp model '+shortId(data.model_id)+'. Lượt gần trùng theo lớp mục tiêu.',
        table(['Lớp','ID','Mẫu','Chờ duyệt','Từ chối','Đã xác minh','Gần trùng','Tài sản có mã','Phiên','Cảnh báo','Điều kiện','AP50'],rows,'Thống kê mẫu theo lớp')),
        panel('Phiên gần đây',number(history.total)+' phiên đã ghi',
          sessions.length?table(['Phiên','Chế độ','Nguồn','Trạng thái','Lớp','Mã tài sản','Bắt đầu','Mẫu','Chờ duyệt','Xem','Nhật ký','Thao tác'],sessions,'Phiên camera'):
            placeholder('Chưa có phiên thu thập','Mở camera và tạo một phiên có hướng dẫn.',[link('Mở camera','image','#camera')],'image')));
    }catch(error){if(!ctx.signal.aborted)body.replaceChildren(refreshError(error,load));}
    finally{refresh.disabled=false;}
  }
  load();
}

function preview(sample){
  if(!sample.image_url||!/^\/api\/v1\/camera\/samples\/[a-f0-9]{32}\/image$/.test(sample.image_url))
    return placeholder('Ảnh gốc đã được gỡ','Metadata của mẫu từ chối còn trong lịch sử.',[],'image');
  const frame=h('div',{class:'camera-review-photo'});
  frame.style.aspectRatio=sample.width+' / '+sample.height;
  const image=h('img',{src:sample.image_url,alt:'Mẫu camera '+shortId(sample.id),width:sample.width,height:sample.height});
  image.addEventListener('error',()=>frame.replaceWith(placeholder('Ảnh không khả dụng','Tải lại metadata của mẫu.',[],'image')),{once:true});
  const overlay=svg('svg',{viewBox:'0 0 '+sample.width+' '+sample.height,class:'camera-review-overlay','aria-hidden':'true'});
  for(const d of sample.detections){
    const box=clippedBox(d.bbox,sample.width,sample.height);
    if(!box)continue;
    const rect=svg('rect',{x:box.x1,y:box.y1,width:box.x2-box.x1,height:box.y2-box.y1,
      fill:'none',stroke:COLORS[d.class_id],'stroke-width':2,'vector-effect':'non-scaling-stroke'});
    const title=svg('title');title.textContent=label(d.class_name)+' '+percent(d.confidence);
    rect.append(title);overlay.append(rect);
  }
  frame.append(image,overlay);return frame;
}

export function cameraReviewPage(host,ctx){
  const listing=h('div',{class:'page-stack'},loading()),shown=h('div',{class:'page-stack'});
  const status=select([['','Tất cả trạng thái'],...Object.entries(reviewLabel)],{},ctx.params.get('sample')?'':'pending_review');
  const category=select([['','Tất cả lớp'],...ctx.classes.map(c=>[c.id,label(c.name)])]);
  const sessions=select([['','Tất cả phiên']]);
  const confidence=h('input',{type:'number',min:0,max:100,placeholder:'%'});
  const priority=h('input',{type:'number',min:0,max:100,placeholder:'%'});
  const filters=h('form',{class:'filters camera-filters',onsubmit:event=>{event.preventDefault();load(0);}},
    field('Trạng thái',status),field('Lớp',category),field('Phiên',sessions),
    field('Tin cậy tối thiểu',confidence),field('Ưu tiên tối thiểu',priority),
    h('div',{class:'actions filters-actions'},h('button',{type:'submit',class:'button primary'},'Áp dụng'),btn('Xóa lọc',null,()=>{
      filters.reset();status.value='';sessions.value='';load(0);
    })));
  host.replaceChildren(heading('Kiểm duyệt mẫu camera','Đối chiếu ảnh gốc, box gợi ý và điều kiện thu thập trước bước gán nhãn.',
    [link('Mở Annotation Studio','scan','#annotation','button primary'),link('Thống kê','database','#camera-data')]),
    panel('Hàng đợi mẫu',null,h('div',{},filters,listing)),shown);
  let offset=0,selection=null,revision=0,detailRevision=0,filterRequest=null;
  const toRange=input=>Number.isFinite(input.valueAsNumber)?input.valueAsNumber/100:null;
  const chosenSession=validId(ctx.params.get('session'))?ctx.params.get('session'):'';
  if(chosenSession){sessions.append(new Option(shortId(chosenSession),chosenSession));sessions.value=chosenSession;}
  async function load(next){
    offset=next;
    const version=++revision;
    filterRequest?.abort();filterRequest=new AbortController();
    const signal=AbortSignal.any([ctx.signal,filterRequest.signal]);
    listing.replaceChildren(loading());
    try{
      const data=await api(route('samples',{status:status.value,class_id:category.value,session_id:sessions.value,
        confidence:toRange(confidence),priority:toRange(priority),offset,limit:12}),{signal});
      if(signal.aborted||version!==revision)return;
      if(!data.items.length){
        if(offset>0){load(Math.max(0,Math.floor((data.total-1)/12)*12));return;}
        listing.replaceChildren(placeholder('Chưa có mẫu phù hợp','Thay bộ lọc hoặc thu thập ảnh ở Camera Learning Studio.',
          [link('Mở camera','image','#camera')],'image'));return;
      }
      const rows=data.items.map(s=>[h('strong',{},shortId(s.id)),dateText(s.created_at),shortId(s.session_id),
        s.target_class_id===null?'—':tag(ctx.classes.find(c=>c.id===s.target_class_id)?.name,s.target_class_id),
        pill(reviewLabel[s.review_status],s.review_status==='rejected'?'amber':''),percent(s.priority.score),reasonText(s.reason),
        btn('Mở mẫu','arrow',()=>open(s.id,true))]);
      listing.replaceChildren(table(['Mẫu','Thời điểm','Phiên','Lớp mục tiêu','Trạng thái','Ưu tiên','Lý do','Chi tiết'],rows,'Mẫu trong hàng đợi'),
        h('div',{class:'pagination'},number(data.offset+1)+'–'+number(data.offset+data.items.length)+' / '+number(data.total),
          h('div',{class:'actions'},btn('Trước','back',()=>load(offset-12),{disabled:offset===0}),
            btn('Sau','arrow',()=>load(offset+12),{disabled:offset+data.items.length>=data.total}))));
    }catch(error){if(!signal.aborted&&version===revision)listing.replaceChildren(refreshError(error,()=>load(next)));}
  }
  function show(sample,scroll){
    selection=sample.id;
    const view=detailRevision;
    const isCurrent=()=>!ctx.signal.aborted&&view===detailRevision&&selection===sample.id;
    const note=h('textarea',{rows:3,maxlength:500});note.value=sample.review_note;
    const actions=h('div',{class:'actions'});
    async function mutate(send,message){
      const buttons=Array.from(actions.querySelectorAll('button'));
      for(const button of buttons)button.disabled=true;
      try{
        const updated=await send();
        if(isCurrent()){show(updated,false);load(offset);toast(message);}
      }catch(error){
        if(isCurrent()){toast(failureText(error),'danger');for(const button of buttons)button.disabled=false;}
      }
    }
    const update=status=>mutate(()=>request(route('samples/'+sample.id+'/review'),{status,note:note.value.trim()}),
      'Đã lưu trạng thái duyệt.');
    if(sample.image_url&&sample.review_status!=='rejected'){
      actions.append(btn(sample.review_status==='needs_detailed_review'?'Lưu ghi chú':'Chờ duyệt chi tiết',
        'list',()=>update('needs_detailed_review')),
        btn('Từ chối ảnh','close',()=>update('rejected')));
    }else if(sample.image_url&&sample.review_status==='rejected'){
      actions.append(btn('Gỡ ảnh gốc','close',()=>{
        if(!window.confirm('Gỡ byte ảnh gốc khỏi kho? Trạng thái từ chối vẫn được giữ.'))return;
        return mutate(()=>api(route('samples/'+sample.id+'/purge'),{method:'POST',signal:AbortSignal.timeout(12000)}),
          'Đã gỡ ảnh gốc.');
      }));
    }
    const targetClass=ctx.classes.find(c=>c.id===sample.target_class_id);
    const ticks=h('div',{class:'actions'},
      pill(reviewLabel[sample.review_status],sample.review_status==='rejected'?'amber':'blue'),
      pill(sample.annotation_status==='unverified'?'Nhãn gợi ý chưa xác minh':'Chưa có nhãn'),
      pill(reasonText(sample.reason)),pill('Chất lượng '+percent(sample.quality.score)),pill('Ưu tiên '+percent(sample.priority.score)));
    const tags=[...new Set([...sample.quality.warnings,...sample.priority.reasons])].map(reason=>pill(reasonText(reason)));
    const detectionRows=sample.detections.map(d=>[tag(d.class_name,d.class_id),percent(d.confidence),
      [d.bbox.x1,d.bbox.y1,d.bbox.x2,d.bbox.y2].map(n=>Math.round(n)).join(', ')+' px']);
    shown.replaceChildren(panel('Mẫu '+shortId(sample.id),dateText(sample.created_at),h('div',{class:'panel-body camera-review-detail'},
      preview(sample),h('div',{class:'form-grid'},ticks,h('div',{class:'actions'},tags),
        h('p',{class:'subtle'},sample.width+' × '+sample.height+' px · Frame '+shortId(sample.frame_id)+' · Phiên '+shortId(sample.session_id)+
          ' · Model '+shortId(sample.model_id)),
        h('p',{},'Lớp mục tiêu '+(targetClass?label(targetClass.name):'—')+' · '+(conditionLabel[sample.condition]||'Điều kiện chưa xác nhận')+
          (sample.asset_code?' · '+sample.asset_code:'')),
        h('p',{class:'subtle'},(sample.source.startsWith('video-')?'Video ':'Camera ')+shortId(sample.source)+' · Nhóm '+shortId(sample.source_group)+
          (sample.video_offset_ms!=null?' · Mốc '+videoOffset(sample.video_offset_ms):'')),
        sample.review_status==='rejected'?h('p',{},sample.review_note||'Đã từ chối mẫu này.'):field('Ghi chú duyệt',note),
        actions),
      detectionRows.length?table(['Lớp gợi ý','Tin cậy','Tọa độ box'],detectionRows,'Nhãn AI gợi ý'):null),[
      link('Gán nhãn mẫu','scan','#annotation?sample='+sample.id),
      btn('Tải metadata','download',()=>download('camera-'+sample.id+'.json',JSON.stringify(sample,null,2),'application/json')),
      btn('Đóng chi tiết','close',()=>{selection=null;detailRevision++;shown.replaceChildren();})
    ]));
    if(scroll)shown.scrollIntoView({block:'start',behavior:'instant'});
  }
  async function open(id,scroll){
    const version=++detailRevision;
    selection=id;shown.replaceChildren(loading());
    try{
      const sample=await api(route('samples/'+id),{signal:ctx.signal});
      if(!ctx.signal.aborted&&version===detailRevision)show(sample,scroll);
    }catch(error){if(!ctx.signal.aborted&&version===detailRevision)shown.replaceChildren(refreshError(error,()=>open(id,scroll)));}
  }
  api(route('sessions',{limit:100}),{signal:ctx.signal}).then(history=>{
    if(ctx.signal.aborted)return;
    const previous=sessions.value;
    sessions.replaceChildren(new Option('Tất cả phiên',''),...history.items.map(s=>new Option(s.name,s.id)));
    if(previous&&!history.items.some(s=>s.id===previous))sessions.append(new Option(shortId(previous),previous));
    sessions.value=previous;
  }).catch(()=>{});
  load(0);
  const initial=ctx.params.get('sample');
  if(validId(initial))open(initial,false);
  return ()=>filterRequest?.abort();
}
