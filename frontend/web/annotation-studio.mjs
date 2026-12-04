import {api,endpoint} from './api.mjs';
import {cameraID} from './camera-media.mjs';
import {createBoxViewer,historyOf} from './annotation-editor.mjs';
import {number,percent} from './helpers.mjs';
import {btn,field,h,heading,label,link,loading,panel,pill,placeholder,refreshError,select,shortId,tag,toast} from './ui.mjs';

export const route=(suffix,params)=>endpoint('annotations/'+suffix,params);
export const send=(suffix,body,timeout=20000)=>api(route(suffix),{method:'POST',signal:AbortSignal.timeout(timeout),
  headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
export const splits={train:'Huấn luyện',val:'Validation độc lập',holdout:'Holdout cuối'};
export const states={pending:'Chờ duyệt',draft:'Bản nháp',approved:'Đã duyệt',negative:'Ảnh nền đã xác nhận',rejected:'Đã từ chối'};
export const errors={false_positive:'Phát hiện nhầm',false_negative:'Bỏ sót',class_confusion:'Nhầm lớp',
  localization:'Sai vị trí box',duplicate_detection:'Box trùng',small_object:'Bỏ sót vật thể nhỏ',
  occlusion:'Bỏ sót vật thể bị che',background_confusion:'Nhầm chi tiết nền'};
const orderNames={priority:'Ưu tiên cao',low_confidence:'Tin cậy thấp',weak_class:'Lớp yếu',feedback:'Có phản hồi',
  small:'Vật thể nhỏ',diverse:'Đa dạng nguồn',newest:'Mới nhất',no_detection:'Chưa có detection',hard_negative:'Nền dễ nhầm',
  routine:'Mẫu thường xen kẽ theo checksum'};
const options=(dict,empty)=>[['',empty],...Object.entries(dict)];
const classOptions=ctx=>ctx.classes.map(c=>[c.id,c.id+' · '+label(c.name)]);
const errorText=error=>error.name==='TimeoutError'?'Hết thời gian chờ. Hãy tải lại trạng thái trước khi thử lại.':error.message;
const seed=version=>(version?.boxes||[]).map(box=>({id:box.id,class_id:box.class_id,bbox:box.bbox,origin_id:box.id,small:false,occluded:false}));

export function annotationPage(host,ctx){
  const queueBody=h('div',{class:'annotation-queue'},loading());
  const board=h('div',{class:'annotation-main',tabindex:'-1'});
  const objects=h('div',{class:'annotation-inspector'});
  const notice=h('p',{class:'annotation-notice',role:'status'});
  const history=h('div',{class:'annotation-history'});
  const defaultSession=ctx.params.get('session');
  const registeredCameraOnly=ctx.params.get('scope')==='camera';
  let selected=null,record=null,editor=null,edits=historyOf(),tool='select',busy=false;
  let savedBoxes='[]',savedNote='',queue=[],page=0,total=0,queryRound=0,imageRound=0,request=null;
  const note=h('textarea',{rows:3,maxlength:1500,placeholder:'Ghi nhận lý do chỉnh sửa hoặc điều kiện khó'});
  const complete=h('input',{type:'checkbox'});
  const compare=h('input',{type:'checkbox',onchange:paint});
  const cls=select(classOptions(ctx),{'aria-label':'Lớp cho box mới hoặc đang chọn'});
  cls.addEventListener('change',()=>changeClass(Number(cls.value)));
  const guidedReview=ctx.params.get('review')==='1';
  const order=select(Object.entries(orderNames),{'aria-label':'Sắp xếp'},guidedReview?'newest':'priority');
  const state=select([['inbox','Chờ duyệt và nháp'],...options(states,'Mọi trạng thái')],{'aria-label':'Trạng thái'},'inbox');
  const session=select([['','Mọi phiên']],{'aria-label':'Phiên camera'});
  const category=select([['','Mọi lớp'],...classOptions(ctx)],{'aria-label':'Lớp'});
  const issue=select(options(errors,'Mọi loại lỗi'),{'aria-label':'Lỗi'});
  const reason=select([['','Mọi lý do'],['manual','Chụp tay'],['periodic','Định kỳ'],['priority','Ưu tiên']],{'aria-label':'Lý do thu thập'});
  const search=h('input',{type:'search',placeholder:'Tên phiên, mã tài sản hoặc địa điểm',maxlength:100});
  const model=h('input',{type:'text',placeholder:'SHA-256 model',maxlength:64,pattern:'[a-f0-9]{64}'});
  const group=h('input',{type:'text',placeholder:'Mã source group',maxlength:128});
  const unique=h('input',{type:'checkbox',checked:!guidedReview});
  const filterForm=h('form',{class:'annotation-filter',onsubmit:event=>{event.preventDefault();loadQueue(0);}},
    field('Tìm ảnh',search),field('Sắp xếp',order),field('Trạng thái',state),field('Phiên',session),
    h('details',{},h('summary',{},'Bộ lọc khác'),h('div',{class:'form-grid'},field('Lớp',category),field('Lỗi đã duyệt',issue),
      field('Lý do thu thập',reason),field('Phiên bản model',model),field('Nhóm nguồn',group),
      h('label',{class:'check'},unique,'Một ảnh đại diện mỗi nhóm gần trùng'))),
    h('button',{class:'button',type:'submit'},'Lọc ảnh'));
  const prev=btn('Ảnh trước','back',()=>step(-1));
  const next=btn('Ảnh sau','arrow',()=>step(1));
  const add=btn('Thêm box','plus',()=>setTool('add'));
  const edit=btn('Chọn / sửa box','scan',()=>setTool('select'));
  const pan=btn('Kéo ảnh','image',()=>setTool('pan'));
  const remove=btn('Xóa box','close',removeBox);
  const undo=btn('Hoàn tác','back',()=>changeHistory('undo'));
  const redo=btn('Làm lại','arrow',()=>changeHistory('redo'));
  const draft=btn('Lưu nháp','database',()=>save('draft'));
  const approve=btn('Duyệt ảnh','check',()=>save('approve'),{className:'button primary'});
  const reject=btn('Từ chối','close',()=>save('reject'));
  const negativeKind=select([['background','Ảnh nền'],['hard_negative','Nền dễ bị nhận nhầm']],{'aria-label':'Loại ảnh nền'});
  const negative=btn('Xác nhận ảnh nền','check',()=>save('negative'));
  const revisions=btn('Lịch sử sửa','history',loadHistory);
  const refresh=btn('Tải lại ảnh','refresh',()=>record&&openImage(record.sample.id));
  const suggest=btn('Gợi ý box AI','scan',suggestBoxes);
  const toolbar=h('div',{class:'annotation-toolbar'},h('div',{class:'actions'},prev,next,add,edit,pan,remove,undo,redo),
    h('div',{class:'actions'},cls,suggest,draft,approve,reject,negative,revisions,refresh));
  const shortcuts=h('details',{class:'annotation-shortcuts'},h('summary',{},'Phím tắt'),
    h('p',{},'A thêm box · V sửa box · G kéo ảnh · Delete xóa · 0–9 chọn lớp · Ctrl+Z hoàn tác · Ctrl+Shift+Z làm lại · Enter duyệt · Space ảnh sau · Shift+Space ảnh trước · R từ chối · N ảnh nền · F vừa khung · Esc hủy thao tác.'));
  const left=h('aside',{class:'panel annotation-sidebar','aria-label':'Hàng đợi ảnh'},filterForm,queueBody);
  host.replaceChildren(heading('AI Annotation Studio','Kiểm tra toàn bộ ảnh trước khi duyệt nhãn cho 10 lớp tài sản.',
    [link('Hoàn thiện dữ liệu','back','#data-completion'),link('Thu thập mẫu','camera','#camera'),
      link('Active Learning','activity','#learning')]),toolbar,notice,
    h('div',{class:'annotation-layout'},left,board,objects),shortcuts,history);
  board.append(placeholder('Chọn ảnh để bắt đầu','Mở một ảnh từ hàng đợi hoặc thu ảnh trong Camera Learning Studio.'));
  objects.append(placeholder('Chưa có ảnh','Danh sách vật thể xuất hiện khi chọn ảnh.'));

  function dirty(){return JSON.stringify(edits.boxes)!==savedBoxes||note.value!==savedNote;}
  function mayLeave(){return !dirty()||window.confirm('Ảnh đang có sửa đổi chưa lưu. Bỏ thay đổi trên ảnh này?');}
  function setTool(value){if(busy||!record||record.state==='rejected')return;editor?.cancel();tool=value;paint();}
  function onSelection(id){
    selected=id;
    const item=edits.boxes.find(box=>box.id===id);
    if(item)cls.value=String(item.class_id);
    paint();
  }
  function changeBoxes(boxes,id){
    if(busy||record.state==='rejected')return;
    edits.push(boxes);onSelection(id);
  }
  function changeClass(cid){
    if(!selected||busy||record?.state==='rejected')return;
    changeBoxes(edits.boxes.map(box=>box.id===selected?{...box,class_id:cid}:box),selected);
  }
  function removeBox(){if(selected&&!busy)changeBoxes(edits.boxes.filter(box=>box.id!==selected),null);}
  function changeHistory(direction){
    if(!busy&&record?.state!=='rejected'){edits[direction]();onSelection(edits.boxes.some(box=>box.id===selected)?selected:null);}
  }
  function showControls(){
    const locked=busy||!record||record.state==='rejected';
    for(const control of [add,edit,pan,cls,approve,reject,negative])control.disabled=locked;
    draft.disabled=locked||['approved','negative'].includes(record?.state);
    remove.disabled=locked||!selected;undo.disabled=locked||!edits.undoable;redo.disabled=locked||!edits.redoable;
    revisions.disabled=refresh.disabled=busy||!record;
    suggest.hidden=record?.state!=='pending'||Boolean(record?.current)||!record?.sample.image_url;
    suggest.disabled=busy;
    const index=queue.findIndex(item=>item.id===record?.sample.id);
    prev.disabled=busy||(index<=0&&page===0);
    next.disabled=busy||(index>=queue.length-1&&page+queue.length>=total);
    for(const [button,mode] of [[add,'add'],[edit,'select'],[pan,'pan']])button.setAttribute('aria-pressed',String(tool===mode));
  }
  function paint(){
    showControls();
    if(!record)return;
    const original=record.original||record.current;
    editor?.update({boxes:edits.boxes,selected,tool,baseline:compare.checked?original?.boxes||[]:[]});
    const predictions=new Map([...(record.original?.boxes||[]),...(record.current?.boxes||[])].map(item=>[item.id,item]));
    const target=ctx.classes.find(item=>item.id===record.sample.target_class_id);
    const items=edits.boxes.map((box,index)=>{
      const ai=predictions.get(box.origin_id),{x1,y1,x2,y2}=box.bbox;
      const small=(x2-x1)*(y2-y1)/(record.sample.width*record.sample.height) < .01;
      const warnings=[ai&&ai.confidence<.4?'Tin cậy thấp':null,small?'Box nhỏ':null,
        (x2-x1)/(y2-y1)>8||(y2-y1)/(x2-x1)>8?'Tỷ lệ bất thường':null].filter(Boolean);
      const activator=h('button',{class:'annotation-object-row',type:'button','aria-pressed':String(selected===box.id),
        onclick:()=>onSelection(box.id)},tag(ctx.classes.find(c=>c.id===box.class_id)?.name,box.class_id),
      h('span',{class:'subtle'},'#'+(index+1)+' · lớp '+box.class_id+' · '+(ai?percent(ai.confidence):'Thủ công')+
        ' · '+(ai?.source==='camera'?'AI camera':ai?'AI theo lô':'Người duyệt')),
      h('code',{},[x1,y1,x2,y2].map(value=>value.toFixed(1)).join(', ')+' px'),
      h('span',{class:'annotation-warnings'},...warnings.map(value=>pill(value,'amber'))));
      const attributes=selected===box.id?h('div',{class:'actions'},...[
        ['small','Vật thể nhỏ'],['occluded','Bị che khuất']
      ].map(([key,text])=>h('label',{class:'check'},h('input',{type:'checkbox',checked:box[key],disabled:busy||record.state==='rejected',
        onchange:event=>changeBoxes(edits.boxes.map(value=>value.id===box.id?{...value,[key]:event.target.checked}:value),box.id)}),text))):null;
      return h('div',{class:'annotation-object'},activator,attributes);
    });
    const statusText=(record.edit?.confirmed&&!dirty())?'Ground truth đã xác nhận':'Đang kiểm tra nhãn';
    const existing=objects.querySelector('.annotation-object-list');
    if(existing){existing.replaceChildren(...items);existing.previousElementSibling.textContent=number(items.length)+' vật thể · '+statusText;return;}
    objects.replaceChildren(h('h3',{},'Vật thể'),h('div',{class:'actions'},
      pill(states[record.state],record.edit?.confirmed?'green':'blue'),pill(record.split?splits[record.split]:'Chưa gán tập'),
      target?tag(target.name,target.id):null),
    h('p',{class:'subtle'},record.sample.width+' × '+record.sample.height+' px · mẫu '+shortId(record.sample.id)),
    h('p',{class:'subtle'},number(items.length)+' vật thể · '+statusText),h('div',{class:'annotation-object-list'},...items),
    h('div',{class:'form-grid'},
      h('label',{class:'check'},compare,'Hiện box AI ban đầu'),
      field('Ghi chú duyệt',note),field('Loại ảnh nền',negativeKind),
      h('label',{class:'check annotation-confirm'},complete,'Tôi đã rà toàn bộ ảnh và xác nhận đủ nhãn cho cả 10 lớp, hoặc ảnh hoàn toàn không chứa lớp nào.')),
    ...[...new Set([...(record.edit?.warnings||[]),...record.warnings])].map(value=>pill(value,'amber')));
  }
  function install(image){
    editor?.dispose();record=image;selected=null;tool='select';
    edits=historyOf(record.edit?.boxes||seed(record.current));
    savedBoxes=JSON.stringify(edits.boxes);savedNote=record.edit?.note||'';
    note.value=savedNote;complete.checked=false;compare.checked=false;
    note.disabled=record.state==='rejected';complete.disabled=note.disabled;
    objects.replaceChildren();history.replaceChildren();
    editor=createBoxViewer(record.sample,{select:onSelection,change:changeBoxes,classId:()=>Number(cls.value),newId:cameraID});
    board.replaceChildren(editor.host);
    paint();
  }
  async function openImage(id,{force=false}={}){
    if(busy||(!force&&!mayLeave()))return;
    busy=true;showControls();
    const version=++imageRound;
    request?.abort();request=new AbortController();
    const signal=AbortSignal.any([ctx.signal,request.signal]);
    notice.textContent='Đang đọc ảnh và phiên bản nhãn…';
    try{
      const image=await api(route('images/'+id),{signal});
      if(signal.aborted||version!==imageRound)return;
      install(image);
      notice.textContent='';
      board.focus({preventScroll:true});
      markQueue();
    }catch(error){if(!signal.aborted&&version===imageRound)notice.textContent=errorText(error);}
    finally{if(version===imageRound){busy=false;showControls();}}
  }
  function markQueue(){
    for(const button of queueBody.querySelectorAll('[data-sample]'))
      button.setAttribute('aria-pressed',String(button.dataset.sample===record?.sample.id));
  }
  async function loadQueue(offset,openIndex=null){
    const version=++queryRound;
    const params={offset,limit:15,order:order.value,state:state.value,session_id:session.value,class_id:category.value,
      error:issue.value,reason:reason.value,search:search.value.trim(),model_id:model.value.trim(),source_group:group.value.trim(),
      representatives:unique.checked,registered_camera_only:registeredCameraOnly?true:null};
    queueBody.replaceChildren(loading());
    try{
      const result=await api(route('queue',params),{signal:ctx.signal});
      if(ctx.signal.aborted||version!==queryRound)return;
      queue=result.items;page=result.offset;total=result.total;
      if(!queue.length&&offset>0){return loadQueue(Math.floor(Math.max(0,total-1)/15)*15,openIndex);}
      const items=queue.map(item=>h('button',{class:'annotation-queue-item',type:'button','data-sample':item.id,onclick:()=>openImage(item.id)},
        item.thumbnail_url?h('img',{src:item.thumbnail_url,alt:'',width:72,height:50,loading:'lazy',decoding:'async'}):h('span',{class:'annotation-no-thumb'},'—'),
        h('span',{},h('strong',{},item.session_name),h('small',{},states[item.state]+' · '+percent(item.priority)),
          h('small',{},item.class_id==null?'Chưa có lớp mục tiêu':label(ctx.classes.find(c=>c.id===item.class_id)?.name)))));
      queueBody.replaceChildren(...items,queue.length?h('div',{class:'pagination'},number(page+1)+'–'+number(page+queue.length)+' / '+number(total),
        h('div',{class:'actions'},btn('Trước','back',()=>loadQueue(page-15),{disabled:page===0}),
          btn('Sau','arrow',()=>loadQueue(page+15),{disabled:page+queue.length>=total}))):
        placeholder('Chưa có ảnh phù hợp','Thay bộ lọc hoặc thu thêm ảnh.'));
      markQueue();showControls();
      const entry=openIndex===null?null:queue[openIndex<0?queue.length-1:openIndex];
      if(entry)await openImage(entry.id,{force:true});
    }catch(error){if(!ctx.signal.aborted&&version===queryRound)queueBody.replaceChildren(refreshError(error,()=>loadQueue(offset,openIndex)));}
  }
  function step(direction){
    if(busy||!mayLeave())return;
    const index=queue.findIndex(item=>item.id===record?.sample.id)+direction;
    if(queue[index])openImage(queue[index].id,{force:true});
    else if(index<0&&page>0)loadQueue(page-15,-1);
    else if(direction>0&&page+queue.length<total)loadQueue(page+15,0);
  }
  async function save(action){
    if(!record||busy||record.state==='rejected')return;
    if(['approve','negative'].includes(action)&&!complete.checked){complete.focus();notice.textContent='Xác nhận đã rà toàn bộ ảnh trước khi duyệt.';return;}
    if(action==='approve'&&!edits.boxes.length){notice.textContent='Thêm box hoặc chọn xác nhận ảnh nền.';return;}
    if(action==='negative'&&edits.boxes.length){notice.textContent='Xóa các box sau khi kiểm tra ảnh hoàn toàn là nền.';return;}
    if(action==='reject'&&!window.confirm('Từ chối ảnh này và lưu lịch sử kiểm duyệt?'))return;
    const id=record.sample.id;
    const successor=queue[queue.findIndex(item=>item.id===id)+1]?.id;
    busy=true;showControls();notice.textContent='Đang lưu phiên bản kiểm duyệt…';
    try{
      const updated=await send('images/'+id+'/review',{action,revision:record.revision,suggestion_id:record.current?.id??null,
        boxes:edits.boxes,note:note.value,complete:complete.checked,negative_kind:action==='negative'?negativeKind.value:null});
      if(ctx.signal.aborted)return;
      install(updated);
      toast(action==='draft'?'Đã lưu bản nháp.':'Đã lưu kết quả kiểm duyệt.');
      notice.textContent='';
      busy=false;
      if(action!=='draft'&&successor)await openImage(successor,{force:true});
      await loadQueue(page,action!=='draft'&&!successor&&state.value==='inbox'?0:null);
    }catch(error){if(!ctx.signal.aborted)notice.textContent=errorText(error);}
    finally{busy=false;showControls();}
  }
  async function suggestBoxes(){
    if(busy||record?.state!=='pending'||record.current)return;
    if(dirty()){notice.textContent='Ảnh đang có sửa đổi. Hãy lưu hoặc hoàn tác trước khi dùng gợi ý AI.';return;}
    const {id,session_id}=record.sample;
    busy=true;showControls();notice.textContent='Đang tạo box gợi ý trên CPU…';
    try{
      const result=await send('suggestions',{session_id,sample_id:id,limit:1},90000);
      const image=await api(route('images/'+id),{signal:ctx.signal});
      if(ctx.signal.aborted)return;
      install(image);
      notice.textContent=result.processed?number(result.boxes)+' box gợi ý. Hãy rà toàn bộ ảnh trước khi duyệt.':'Chưa có gợi ý mới cho ảnh này.';
    }catch(error){if(!ctx.signal.aborted)notice.textContent=errorText(error);}
    finally{busy=false;showControls();}
  }
  async function loadHistory(){
    const id=record?.sample.id;
    if(!id)return;
    history.replaceChildren(loading());
    try{
      const data=await api(route('images/'+id+'/history'),{signal:ctx.signal});
      if(ctx.signal.aborted||record?.sample.id!==id)return;
      history.replaceChildren(panel('Lịch sử nhãn '+shortId(id),null,h('div',{class:'panel-body form-grid'},
        ...data.suggestions.map(item=>h('p',{},'AI '+item.source+' · '+shortId(item.model_id)+' · '+number(item.boxes.length)+' box · '+new Date(item.created_at).toLocaleString('vi-VN'))),
        ...data.revisions.map(item=>h('details',{},h('summary',{},'Bản '+item.revision+' · '+states[item.state]+' · '+new Date(item.created_at).toLocaleString('vi-VN')),
          h('p',{},item.note||'—'),h('p',{},item.errors.map(error=>errors[error.category]).join(' · ')||'—'),
          h('pre',{},JSON.stringify(item.changes,null,2))))),[btn('Đóng lịch sử','close',()=>history.replaceChildren())]));
    }catch(error){if(!ctx.signal.aborted&&record?.sample.id===id)history.replaceChildren(refreshError(error,loadHistory));}
  }
  document.addEventListener('keydown',event=>{
    if(!record||event.defaultPrevented||event.target.closest?.('input,textarea,select,button,[contenteditable="true"]'))return;
    const key=event.key.toLowerCase();
    const action=(event.ctrlKey||event.metaKey)?key==='z'?()=>changeHistory(event.shiftKey?'redo':'undo'):null:
      {a:()=>setTool('add'),v:()=>setTool('select'),g:()=>setTool('pan'),delete:removeBox,f:()=>editor.fit(),
        escape:()=>editor.cancel(),enter:()=>save('approve'),r:()=>save('reject'),n:()=>save('negative'),
        ' ':()=>step(event.shiftKey?-1:1)}[key]||(/^[0-9]$/.test(key)?()=>{cls.value=key;changeClass(Number(key));}:null);
    if(action){event.preventDefault();action();}
  },{signal:ctx.signal});
  const initial=ctx.params.get('sample');
  const validInitial=/^[a-f0-9]{32}$/.test(initial||'');
  api(route('sessions'),{signal:ctx.signal}).then(items=>{
    for(const item of items)session.append(new Option(item.name,item.id));
    if(items.some(item=>item.id===defaultSession))session.value=defaultSession;
  }).catch(()=>{}).finally(()=>{if(!ctx.signal.aborted)loadQueue(0,guidedReview&&!validInitial?0:null);});
  if(validInitial)openImage(initial,{force:true});
  showControls();
  return ()=>{request?.abort();editor?.dispose();};
}
