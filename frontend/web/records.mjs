import {api,endpoint} from './api.mjs';
import {number,percent} from './helpers.mjs';
import {btn,dateKey,dateText,feedbackStatuses,field,h,heading,imageAsset,issues,kindText,label,link,loading,moveDate,panel,pill,
  placeholder,refreshError,resultLink,select,shortId,table,tag,toast} from './ui.mjs';
import {renderResult} from './viewer.mjs';
import {currentTest} from './overview.mjs';

function pagination(data,load){
  const start=data.total?data.offset+1:0,end=Math.min(data.offset+data.items.length,data.total);
  return h('div',{class:'pagination'},
    h('span',{class:'subtle'},number(start)+'–'+number(end)+' / '+number(data.total)),
    h('div',{class:'actions'},btn('Trước','back',()=>load(Math.max(0,data.offset-data.limit)),{disabled:data.offset===0}),
      btn('Sau','arrow',()=>load(end),{disabled:end>=data.total})));
}
export function historyPage(host,ctx){
  const content=h('div',{},loading()),total=h('span',{class:'subtle','aria-live':'polite'});
  const query=h('input',{type:'search',maxlength:200,placeholder:'Tên lượt, tên tệp hoặc mã phiên'});
  const kind=select([['','Tất cả'],['detection','Nhận diện ảnh'],['inventory','Kiểm kê']],{},ctx.params.get('kind'));
  const category=select([['','Tất cả'],...ctx.classes.map(c=>[c.id,label(c.name)])],{},ctx.params.get('class'));
  const model=h('input',{type:'text',placeholder:'SHA-256 model',maxlength:128});
  const start=h('input',{type:'date'}),end=h('input',{type:'date'});
  const sort=select([['newest','Mới nhất'],['oldest','Cũ nhất']]);
  const pageSize=select([[12,'12'],[24,'24'],[48,'48']]);
  let revision=0,offset=0,active=null;
  const filters=h('form',{class:'filters',onsubmit:event=>{event.preventDefault();load(0);}},
    field('Tìm phiên',query),field('Loại phiên',kind),field('Lớp đối tượng',category),ctx.kind==='user'?null:field('Model',model),
    field('Từ ngày',start),field('Đến ngày',end),field('Sắp xếp',sort),field('Số dòng / trang',pageSize),
    h('div',{class:'actions filters-actions'},h('button',{type:'submit',class:'button primary'},'Áp dụng'),
      btn('Xóa lọc',null,()=>{filters.reset();load(0);})));
  host.replaceChildren(heading('Lịch sử kiểm kê','Tìm phiên nhận diện, đối chiếu thao tác và mở báo cáo đã lưu.',
    ctx.kind==='admin'?[]:[link('Nhận diện ảnh','scan','#detect','button primary')]),
    panel('Phiên đã lưu',null,h('div',{},filters,content),[total,btn('Làm mới','refresh',()=>load(offset))]));
  async function load(next){
    offset=next;const current=++revision;
    active?.abort();active=new AbortController();
    const signal=AbortSignal.any?AbortSignal.any([active.signal,ctx.signal]):active.signal;
    total.textContent='';
    if(start.value&&end.value&&end.value<start.value){
      content.replaceChildren(placeholder('Khoảng thời gian chưa hợp lệ','Ngày kết thúc phải từ ngày bắt đầu trở đi.'));return;
    }
    content.replaceChildren(loading());
    const endExclusive=end.value?dateKey(moveDate(new Date(end.value+'T00:00:00'),1)):null;
    try{
      const data=await api(endpoint('results',{q:query.value.trim(),class_id:category.value,kind:kind.value,model_id:model.value.trim(),
        start:start.value,end:endExclusive,sort:sort.value,offset,limit:pageSize.value,timezone_minutes:-new Date().getTimezoneOffset()}),{signal});
      if(ctx.signal.aborted||current!==revision)return;
      total.textContent=number(data.total)+' phiên';
      if(data.offset>0&&!data.items.length){load(Math.max(0,data.offset-data.limit));return;}
      if(!data.items.length){
        content.replaceChildren(placeholder('Không có phiên phù hợp','Bạn có thể xóa bộ lọc hoặc thử nhận diện một ảnh.',[
          btn('Xóa bộ lọc',null,()=>{filters.reset();load(0);}),...(ctx.kind==='admin'?[]:[link('Nhận diện ảnh','scan','#detect')])],'history'));return;
      }
      const rows=data.items.map(item=>[
        h('a',{href:resultLink(item.id),class:'job-cell'},
          item.thumbnail_url?imageAsset(item.thumbnail_url,{alt:'',loading:'lazy'}):null,
          h('span',{},h('strong',{title:item.files.join(', ')},item.title||((item.files[0]||item.id)+(item.files.length>1?' +'+(item.files.length-1):''))),
            ctx.kind==='user'?null:h('code',{title:item.id},shortId(item.id)))),
        dateText(item.created_at),item.source==='camera'?'Camera':kindText(item.kind),number(item.number_of_images),number(item.raw_total),
        ...(ctx.kind==='user'?[]:[number(item.inventory_total),h('code',{title:item.model_id},shortId(item.model_id))]),
        pill('Đã lưu','green'),number(item.feedback_count),
        link('Mở','arrow',resultLink(item.id))]);
      content.replaceChildren(table(['Phiên / ảnh','Thời điểm','Loại','Ảnh','Lượt phát hiện',
        ...(ctx.kind==='user'?[]:['Kiểm kê','Model']),'Trạng thái','Phản hồi','Chi tiết'],rows,'Lịch sử kiểm kê'),
        pagination(data,load));
      if(data.import_errors)content.append(h('p',{class:'panel-body subtle'},number(data.import_errors)+' kết quả cũ chưa lập chỉ mục được.'));
    }catch(error){if(!ctx.signal.aborted&&current===revision)content.replaceChildren(refreshError(error,()=>load(next)));}
  }
  load(0);
  return ()=>active?.abort();
}

export function resultPage(host,ctx,id,requestedImage){
  const body=h('div',{},loading());
  let dispose;
  host.replaceChildren(heading('Chi tiết phiên','Đối chiếu ảnh, các dự đoán đã lưu và tham số của phiên.',
    [link('Lịch sử','back','#history')]),body);
  async function load(){
    try{
      const job=await api(endpoint('results/'+id),{signal:ctx.signal});
      if(ctx.signal.aborted)return;
      dispose=renderResult(body,job,ctx,{archived:true,initialIndex:Math.max(0,job.images.findIndex(im=>im.image_id===requestedImage))});
      if(job.title||job.note)body.prepend(panel(job.title||'Ghi chú',null,h('p',{class:'panel-body'},job.note)));
      const report=h('div',{},loading());
      body.append(panel('Phản hồi của phiên',null,report,[link('Tất cả phản hồi','arrow','#feedback')]));
      async function listIssues(){
        try{
          const data=await api(endpoint('results/'+job.id+'/feedback'),{signal:ctx.signal});
          if(!ctx.signal.aborted)report.replaceChildren(data.items.length?issueTable(data.items,ctx):placeholder('Chưa có phản hồi cho phiên này','Chọn một đối tượng hoặc ảnh để gửi phản hồi.',[],'message'));
        }catch(error){if(!ctx.signal.aborted)report.replaceChildren(refreshError(error,listIssues));}
      }
      document.addEventListener('asset:feedback',listIssues,{signal:ctx.signal});
      listIssues();
    }catch(error){
      if(!ctx.signal.aborted)body.replaceChildren(error.status===404?placeholder('Không tìm thấy phiên','Phiên không có trong lịch sử lưu trữ.',[link('Lịch sử','back','#history')],'history'):refreshError(error,load));
    }
  }
  load();
  return ()=>dispose?.();
}

function issueTable(items,ctx){
  const types=Object.fromEntries(ctx.classes.map(c=>[c.id,c.name]));
  return table(['Mã phản hồi','Loại phản hồi','Lớp đúng','Thời điểm','Phiên / ảnh','Ghi chú','Trạng thái'],items.map(item=>[
    h('code',{title:item.id},shortId(item.id)),
    issues[item.kind]||item.kind,types[item.expected_class_id]?tag(types[item.expected_class_id],item.expected_class_id):'—',
    dateText(item.created_at),link(shortId(item.job_id)+' / '+item.image_id,'arrow',resultLink(item.job_id)+'/'+item.image_id),
    h('span',{class:'feedback-note'},item.note||'—'),pill(feedbackStatuses[item.status]||feedbackStatuses.pending_review,'amber')
  ]),'Phản hồi AI');
}
export function feedbackPage(host,ctx){
  const content=h('div',{},loading()),total=h('span',{class:'subtle','aria-live':'polite'});
  host.replaceChildren(heading('Phản hồi AI','Xem các trường hợp nhầm lớp, phát hiện nhầm hoặc bỏ sót được ghi nhận.',
    [link('Mở lịch sử','history','#history','button primary')]),
    panel('Hàng đợi rà soát','Chọn phiên và ảnh để kiểm tra lại từng phản hồi.',content,[total,btn('Làm mới','refresh',()=>load(0))]));
  let revision=0;
  async function load(offset){
    const current=++revision;
    content.replaceChildren(loading());
    try{
      const data=await api(endpoint('feedback',{limit:20,offset}),{signal:ctx.signal});
      if(ctx.signal.aborted||revision!==current)return;
      total.textContent=number(data.total)+' phản hồi';
      if(!data.items.length){content.replaceChildren(placeholder('Chưa có phản hồi','Mở một kết quả và chọn Phản hồi ảnh để ghi nhận sai sót.',
        [link('Mở lịch sử','history','#history')],'message'));return;}
      content.replaceChildren(issueTable(data.items,ctx),pagination(data,load));
    }catch(error){if(!ctx.signal.aborted&&revision===current)content.replaceChildren(refreshError(error,()=>load(offset)));}
  }
  load(0);
}

const scope={
  chair:'Ghế ngồi',table:'Bàn và bàn làm việc',computer:'Thùng máy tính để bàn',monitor:'Màn hình máy tính',
  keyboard:'Bàn phím rời',mouse:'Chuột máy tính',printer:'Máy in',fan:'Quạt',projector:'Máy chiếu',cabinet:'Tủ đựng đồ'
};
const photoTip={
  chair:'Giữ phần tựa và mặt ghế trong khung hình nếu có thể.',
  table:'Chụp chéo để thấy mặt bàn và cạnh bàn.',
  computer:'Lấy nét vào thùng máy, gồm cả mặt trước hoặc hông.',
  monitor:'Giữ viền màn hình trong khung và tránh phản chiếu mạnh.',
  keyboard:'Chụp từ trên chếch xuống để thấy bố trí phím.',
  mouse:'Đưa camera đến gần và giữ hình dáng chuột trong khung.',
  printer:'Chụp thấy khay giấy hoặc bảng điều khiển.',
  fan:'Giữ lồng quạt cùng chân hoặc thân quạt trong khung.',
  projector:'Chụp thấy thân máy và mặt có ống kính.',
  cabinet:'Chụp thấy mặt tủ, cánh hoặc ngăn kéo.',
};
export function classesPage(host,ctx){
  const content=h('div',{class:'class-grid'},loading());
  const search=h('input',{type:'search',placeholder:'Tên lớp hoặc class_id','aria-label':'Tìm lớp tài sản',oninput:render});
  const order=select([['id','Mã lớp'],['name','Tên lớp'],['detections','Lượt phát hiện']],
    {'aria-label':'Sắp xếp danh mục',onchange:render});
  const state={stats:null,report:null,dataset:null};
  host.replaceChildren(heading('Danh mục tài sản','Các loại tài sản Asset Studio có thể nhận diện và cách chụp ảnh.'),
    panel('Các lớp theo dõi',null,content,[search,order]));
  function render(){
    const value=search.value.trim().toLocaleLowerCase('vi');
    const matches=ctx.classes.filter(c=>[c.name,label(c.name),String(c.id)].some(str=>str.toLocaleLowerCase('vi').includes(value)));
    if(order.value==='name')matches.sort((a,b)=>label(a.name).localeCompare(label(b.name),'vi'));
    if(order.value==='detections')matches.sort((a,b)=>(state.stats?.counts[b.name]||0)-(state.stats?.counts[a.name]||0));
    content.replaceChildren(...matches.map(({name,id})=>h('article',{class:'class-card'},
      h('div',{class:'class-card-head'},tag(name,id),h('code',{},'#'+id)),
      h('p',{},scope[name]||name),ctx.kind==='user'?h('small',{class:'subtle'},photoTip[name]):h('small',{class:'subtle mono'},name),
      h('div',{class:'class-metrics'},
        ctx.kind==='user'?null:h('div',{},h('small',{},'AP50 test'),h('strong',{},percent(state.report?.per_class[name]?.map50))),
        h('div',{},h('small',{},'Đã phát hiện'),h('strong',{},number(state.stats?.counts[name]))),
        ctx.kind==='user'?null:h('div',{},h('small',{},'Ảnh train V4'),h('strong',{},number(state.dataset?.per_class[name]?.images)))),
      link('Xem các phiên','arrow','#history?class='+id,'button'))));
    if(!matches.length)content.append(placeholder('Không tìm thấy lớp','Thử nhập tên tiếng Việt, mã lớp hoặc tên tiếng Anh.',[],'tags'));
  }
  render();
  const paths=['results/stats',...(ctx.kind==='user'?[]:['workspace/performance','workspace/dataset'])];
  Promise.allSettled(paths.map(path=>api(endpoint(path),{signal:ctx.signal}))).then(([stats,report,dataset])=>{
    if(ctx.signal.aborted)return;
    if(stats.status==='fulfilled')state.stats=stats.value;
    if(report?.status==='fulfilled')state.report=currentTest(report.value.records,report.value.model_id);
    if(dataset?.status==='fulfilled')state.dataset=dataset.value.benchmark;
    render();
  });
}
