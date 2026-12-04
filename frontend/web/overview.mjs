import {api,endpoint} from './api.mjs';
import {COLORS,number,percent} from './helpers.mjs';
import {apChart,btn,dateKey,dateText,field,h,heading,icon,imageAsset,kindText,kpi,label,lineChart,link,loading,moveDate,panel,
  pill,placeholder,refreshError,resultLink,select,tag} from './ui.mjs';

export const currentTest=(records,modelId)=>records?.find(record=>record.role==='serving'&&record.split==='test'&&
  (!modelId||record.model_id===modelId));

function recentJobs(history){
  if(!history.items.length)return placeholder('Chưa có phiên nhận diện','Chạy nhận diện ảnh để tạo kết quả đầu tiên.',
    [link('Nhận diện ảnh','scan','#detect')],'history');
  return h('div',{class:'recent-list'},history.items.map(job=>{
    const media=job.thumbnail_url?imageAsset(job.thumbnail_url,{alt:'',loading:'lazy'}):h('span',{class:'image-missing'},icon('image',18));
    const title=job.files[0]||job.id.slice(0,10);
    return h('a',{href:resultLink(job.id),class:'recent-row'},media,
      h('div',{class:'recent-title'},h('strong',{title},title),h('small',{},kindText(job.kind)+' · '+dateText(job.created_at))),
      h('span',{class:'numeric recent-total'},number(job.raw_total),h('small',{},'đối tượng')),icon('chevron',17));
  }));
}
function distribution(classes,counts){
  if(!Object.values(counts).some(n=>n>0))return placeholder('Chưa có đối tượng đã lưu','Phân bố sẽ cập nhật khi có phiên với đối tượng được phát hiện.',[],'tags');
  const peak=Math.max(1,...Object.values(counts));
  return h('div',{class:'distribution'},classes.map(({name,id})=>{
    const fill=h('span');fill.style.width=(counts[name]||0)/peak*100+'%';fill.style.backgroundColor=COLORS[id];
    return h('div',{class:'distribution-row'},tag(name,id),h('div',{class:'ap-track'},fill),
      h('span',{class:'numeric'},number(counts[name]||0)));
  }));
}
function activityPanel(ctx){
  const today=new Date(), start=h('input',{type:'date',value:dateKey(moveDate(today,-6)),required:true});
  const end=h('input',{type:'date',value:dateKey(today),required:true});
  const custom=h('form',{class:'actions date-range',hidden:true,onsubmit:e=>{e.preventDefault();update();}},
    field('Từ ngày',start),field('Đến ngày',end),h('button',{type:'submit',class:'button'},'Áp dụng'));
  const series=[{key:'jobs',label:'Phiên',color:'#2563eb'},{key:'images',label:'Ảnh',color:'#159580'},{key:'detections',label:'Đối tượng',color:'#8b5cd1'}];
  const content=h('div',{class:'panel-body activity-body'});
  const range=select([['7','7 ngày qua'],['30','30 ngày qua'],['custom','Tùy chỉnh']],
    {'aria-label':'Khoảng thời gian hoạt động',onchange:()=>{custom.hidden=range.value!=='custom';if(custom.hidden)update();}},'7');
  let request=null;
  async function update(){
    request?.abort();
    const current=new AbortController();request=current;
    const signal=AbortSignal.any([ctx.signal,current.signal]);
    const now=new Date();
    let first=dateKey(moveDate(now,range.value==='30'?-29:-6)), last=dateKey(moveDate(now,1));
    if(range.value==='custom'){
      if(!start.value||!end.value||end.value<start.value){
        content.replaceChildren(placeholder('Khoảng thời gian chưa hợp lệ','Ngày kết thúc phải từ ngày bắt đầu trở đi.'));return;
      }
      first=start.value;last=dateKey(moveDate(new Date(end.value+'T00:00:00'),1));
    }
    content.replaceChildren(loading());
    try{
      const {days}=await api(endpoint('results/activity',{start:first,end:last,timezone_minutes:-now.getTimezoneOffset()}),{signal});
      if(signal.aborted)return;
      const totals=days.reduce((a,b)=>[a[0]+b.jobs,a[1]+b.images,a[2]+b.detections],[0,0,0]);
      const summary=h('div',{class:'trend-totals'},series.map((entry,i)=>h('div',{},h('strong',{class:'numeric'},number(totals[i])),h('span',{},entry.label))));
      content.replaceChildren(summary,lineChart(days.map(row=>({...row,label:row.day.slice(8)+'/'+row.day.slice(5,7)})),series,{caption:'Hoạt động theo ngày'}));
      if(!totals.some(Boolean))content.append(h('p',{class:'empty-chart'},'Chưa ghi nhận hoạt động trong khoảng này.'));
    }catch(error){if(!signal.aborted)content.replaceChildren(refreshError(error,update));}
  }
  const card=panel('Hoạt động xử lý','Phiên nhận diện, ảnh và phát hiện theo ngày.',h('div',{},custom,content),[range]);
  update();
  return {card,update};
}
export function overviewPage(host,ctx){
  const metrics=h('div',{class:'kpi-grid',role:'region','aria-label':'Chỉ số tổng quan'},loading());
  const jobs=h('div',{},loading()),classes=h('div',{class:'panel-body'},loading()),evaluation=h('div',{class:'panel-body'},loading());
  const hero=h('section',{class:'welcome panel'},h('div',{class:'welcome-copy'},
    h('h2',{},'Kiểm tra ảnh và kiểm kê'),
    h('p',{},'Đối chiếu từng dự đoán trên ảnh. Dùng ảnh mẫu để thử trước khi tải ảnh của bạn.'),
    h('div',{class:'actions'},link('Thử ảnh mẫu','image','#detect?sample=1'),link('Kiểm kê lô','layers','#batch'))),
    h('div',{class:'welcome-media'},h('img',{src:'./assets/sample.jpg',alt:'Ảnh mẫu không gian làm việc',decoding:'async'}),h('span',{},'Ảnh mẫu')));
  const shortcuts=panel('Thao tác nhanh',null,h('div',{class:'quick-list'},[
    ['Mở lịch sử','history','#history','Xem các phiên đã lưu'],
    ['Kiểm tra chất lượng','activity','#performance','Chỉ số theo từng lớp'],
    ['Xem tập dữ liệu','database','#dataset','Ảnh, nhãn và các tập chia']
  ].map(([title,glyph,href,copy])=>h('a',{href},h('span',{class:'quick-icon'},icon(glyph,20)),h('span',{},h('strong',{},title),h('small',{},copy)),icon('chevron',16)))));
  const activity=activityPanel(ctx);
  const refresh=btn('Làm mới','refresh',()=>{load();ctx.refreshMetadata();activity.update();});
  host.replaceChildren(heading('Tổng quan','Theo dõi hoạt động nhận diện và chất lượng mô hình.',
    [refresh,link('Nhận diện ảnh','scan','#detect','button primary')]),
    metrics,h('div',{class:'overview-top'},hero,shortcuts),
    h('div',{class:'dashboard-grid'},activity.card,
      panel('Phân bố đối tượng','Phát hiện gốc tích lũy theo lớp.',classes)),
    h('div',{class:'dashboard-grid'},
      panel('Phiên gần đây',null,jobs,[link('Xem lịch sử','arrow','#history')]),
      panel('AP50 theo lớp','Tập test của model hiện hành.',evaluation,[link('Hiệu suất','arrow','#performance')])));
  let revision=0;
  async function load(){
    const current=++revision;
    metrics.replaceChildren(loading());classes.replaceChildren(loading());jobs.replaceChildren(loading());evaluation.replaceChildren(loading());
    refresh.disabled=true;
    const [stats,recent,performance]=await Promise.allSettled([
      api(endpoint('results/stats'),{signal:ctx.signal}),
      api(endpoint('results',{limit:5}),{signal:ctx.signal}),
      api(endpoint('workspace/performance'),{signal:ctx.signal})]);
    if(ctx.signal.aborted||revision!==current)return;
    refresh.disabled=false;
    if(stats.status==='fulfilled'){
      const data=stats.value;
      metrics.replaceChildren(kpi('Phiên đã xử lý',number(data.jobs),'history','Đã lưu trong hệ thống'),
        kpi('Ảnh đã xử lý',number(data.images),'image','Từ các phiên đã lưu','cyan'),
        kpi('Đối tượng phát hiện',number(data.detections),'scan','Số box trước gộp trùng','purple'),
        kpi('Lớp theo dõi',number(ctx.classes.length),'tags','Danh mục tài sản','amber'),
        kpi('Phản hồi AI',number(data.feedback),'message','Đang chờ rà soát','mint'));
      classes.replaceChildren(distribution(ctx.classes,data.counts));
    }else{metrics.replaceChildren(refreshError(stats.reason,load));classes.replaceChildren(refreshError(stats.reason,load));}
    jobs.replaceChildren(recent.status==='fulfilled'?recentJobs(recent.value):refreshError(recent.reason,load));
    if(performance.status==='fulfilled'){
      const measured=currentTest(performance.value.records,performance.value.model_id);
      evaluation.replaceChildren(measured?
        h('div',{},h('div',{class:'metric-context'},pill('mAP50 '+percent(measured.metrics.map50),'blue'),pill('Mục tiêu AP50 ≥ '+percent(performance.value.target))),
          apChart(ctx.classes,Object.fromEntries(Object.entries(measured.per_class).map(([key,value])=>[key,value.map50])),performance.value.target))
        :placeholder('Chưa có phép đo test cho model hiện hành','Kiểm tra nguồn báo cáo trong trang Hiệu suất.',[],'activity'));
    }else evaluation.replaceChildren(refreshError(performance.reason,load));
  }
  load();
}
