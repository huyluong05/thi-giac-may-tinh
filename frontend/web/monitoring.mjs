import {api,endpoint} from './api.mjs';
import {CLASS_NAMES,number,percent} from './helpers.mjs';
import {currentTest} from './overview.mjs';
import {apChart,btn,dateText,displayAp50,field,h,heading,kpi,label,lineChart,link,loading,metricDelta,panel,pill,placeholder,progress,
  refreshError,select,shortId,table,tag,toast} from './ui.mjs';

const columns=[['precision','Precision','Tỷ lệ dự đoán dương tính đúng trên các dự đoán dương tính.'],
  ['recall','Recall','Tỷ lệ vật thể thực tế được phát hiện đúng.'],
  ['map50','mAP50','Trung bình AP50 của các lớp. AP50 dùng IoU bằng 0,5.'],
  ['map50_95','mAP50–95','AP tổng hợp qua các ngưỡng IoU từ 0,5 đến 0,95.']];
const splitText=split=>split==='test'?'Test':'Validation';
const validScore=value=>Number.isFinite(value)&&value>=0&&value<=1;
const signatureValid=tuple=>Array.isArray(tuple)&&tuple.length===5&&tuple.slice(0,2).every(value=>/^[0-9a-f]{64}$/.test(value))&&
  ['val','test'].includes(tuple[2])&&tuple.slice(3).every(value=>Number.isInteger(value)&&value>0);
export const signatureMatches=(a,b)=>signatureValid(a?.signature)&&signatureValid(b?.signature)&&
  a.signature.every((value,i)=>value===b.signature[i]);

export function targetState(report,classes,target){
  const names=new Set(classes.map(c=>c.name));
  const values=CLASS_NAMES.map(name=>names.has(name)?report?.per_class?.[name]?.map50:null).filter(validScore);
  const complete=values.length===CLASS_NAMES.length;
  return {complete,passed:values.filter(value=>value>=target).length,below:values.filter(value=>value<target).length,
    min:complete?Math.min(...values):null};
}
function sourceInfo(report){
  if(!report)return 'Chưa có báo cáo tương ứng';
  const f=report.signature;
  return splitText(report.split)+' · '+number(report.images)+' ảnh'+(f?' · '+f[3]+' px · batch '+f[4]:'')+' · '+report.source+' · '+dateText(report.updated_at);
}
function reportOption(report,index){
  return [index,(report.role==='serving'?'Hiện hành':'Ứng viên')+' · '+splitText(report.split)+' · '+(report.run?report.run+' / ':'')+report.source];
}
function comparison(records,ctx,target,historical){
  const candidates=records.filter(record=>record.role==='candidate');
  const body=h('div',{});
  const selector=select(candidates.map(reportOption),{'aria-label':'Chọn ứng viên so sánh',hidden:!candidates.length,onchange:render});
  function render(){
    const candidate=candidates[Number(selector.value)||0];
    if(!candidate){body.replaceChildren(placeholder('Chưa có đánh giá ứng viên','Các báo cáo ứng viên đủ thông tin sẽ xuất hiện tại đây.',[],'activity'));return;}
    const serving=records.filter(r=>r.role==='serving');
    const base=serving.find(record=>signatureMatches(record,candidate))||currentTest(serving)||serving[0];
    const comparable=signatureMatches(base,candidate);
    const targetBase=targetState(base,ctx.classes,target),targetCandidate=targetState(candidate,ctx.classes,target);
    const rows=columns.map(([key,name])=>[name,percent(base?.metrics[key]),percent(candidate.metrics[key]),
      comparable&&Number.isFinite(base?.metrics[key])&&Number.isFinite(candidate.metrics[key])?
        metricDelta(candidate.metrics[key]-base.metrics[key]):'—']);
    rows.push(['AP50 thấp nhất',percent(targetBase.min),percent(targetCandidate.min),'—'],
      ['Lớp đạt mục tiêu',number(targetBase.passed),number(targetCandidate.passed),'—']);
    body.replaceChildren(h('div',{class:'panel-body comparison-context'},
      pill(comparable?'Cùng chữ ký đánh giá':'Khác điều kiện đánh giá',comparable?'green':'amber'),
      h('p',{},comparable?'Chênh lệch tính theo điểm phần trăm.':'Cần cùng dữ liệu, tập chia và cấu hình đánh giá để kết luận cải thiện.'),
      h('small',{},'Hiện hành '+shortId(base?.model_id)+' · '+sourceInfo(base)),
      h('small',{},'Ứng viên '+shortId(candidate.model_id)+' · '+sourceInfo(candidate))),
      table(['Chỉ số','Hiện hành','Ứng viên','Chênh lệch'],rows,'So sánh mô hình'));
  }
  render();
  return panel('So sánh với ứng viên','Chỉ tính chênh lệch khi chữ ký đánh giá khớp.',
    h('div',{},body,historical?h('p',{class:'panel-body subtle'},'Báo cáo lịch sử '+historical.source+' · '+dateText(historical.updated_at)+
      ' · model '+shortId(historical.model_id)+' · ứng viên '+shortId(historical.candidate_id)):null),[selector]);
}
export function performancePage(host,ctx){
  const body=h('div',{class:'page-stack'},loading());
  host.replaceChildren(heading('Hiệu suất mô hình','Xem kết quả đánh giá theo từng lớp và đối chiếu theo cùng benchmark.',
    [btn('Làm mới','refresh',load)]),body);
  let sequence=0;
  async function load(){
    const token=++sequence;body.replaceChildren(loading());
    try{
      const [data,model]=await Promise.all([api(endpoint('workspace/performance'),{signal:ctx.signal}),
        api(endpoint('models/current'),{signal:ctx.signal})]);
      if(ctx.signal.aborted||token!==sequence)return;
      if(data.model_id!==model.model_id)throw new Error('Model vừa thay đổi trong lúc tải báo cáo. Hãy thử lại.');
      const classes=model.classes;
      const reports=data.records.filter(r=>r.role==='serving'&&r.model_id===model.model_id);
      const candidates=data.records.filter(r=>r.role==='candidate'&&r.model_id!==model.model_id);
      const bodyMetrics=h('div',{class:'page-stack'});
      const selector=select(reports.map(reportOption),{'aria-label':'Nguồn đánh giá model hiện hành',onchange:renderReport},reports.indexOf(currentTest(reports)));
      function renderReport(){
        const report=reports[Number(selector.value)]||currentTest(reports)||reports[0],goal=targetState(report,classes,data.target);
        if(!report){
          bodyMetrics.replaceChildren(panel('Đánh giá mô hình',null,placeholder('Chưa có kết quả đánh giá tương ứng','Model '+shortId(model.model_id)+' chưa có báo cáo khớp checksum.',[],'activity')));
          return;
        }
        const metrics=h('div',{class:'kpi-grid four'},columns.map(([key,name,description])=>h('div',{title:description},
          kpi(name,percent(report.metrics[key]),'activity',splitText(report.split)))));
        const state=goal.complete?(goal.below===0?'Đạt mốc trên tập '+splitText(report.split):'Chưa đạt mốc trên tập '+splitText(report.split)):'Chưa đủ dữ liệu';
        const goals=h('div',{class:'quality-summary'},pill(state,goal.complete&&goal.below===0?'green':'amber'),
          pill(goal.passed+' / '+CLASS_NAMES.length+' lớp đạt','blue'),pill(goal.below+' lớp dưới mốc'),
          !goal.complete?pill((CLASS_NAMES.length-goal.passed-goal.below)+' lớp thiếu số liệu','amber'):null,pill('Thấp nhất '+displayAp50(goal.min,data.target)));
        const scores=Object.fromEntries(classes.map(({name})=>[name,report.per_class[name]?.map50]));
        const rows=classes.map(({id,name})=>{
          const row=report.per_class[name]||{},valid=validScore(row.map50);
          return [tag(name,id),percent(row.precision),percent(row.recall),displayAp50(row.map50,data.target),percent(row.map50_95),
            number(row.images),number(row.objects??row.instances),valid?metricDelta(Math.max(0,data.target-row.map50)):'—',
            !valid?pill('Chưa có dữ liệu'):row.map50>=data.target?pill('Đạt','green'):pill('Dưới mốc','amber')];
        });
        bodyMetrics.replaceChildren(h('p',{class:'report-note'},sourceInfo(report)),metrics,
          panel('Tiến độ AP50 từng lớp','Mục tiêu AP50 ≥ '+percent(data.target)+' áp dụng riêng cho từng lớp.',
            h('div',{class:'panel-body'},goals,
              report.split==='test'&&data.manifest?.independent_certified===false?
                h('p',{class:'report-note certification-note'},'Kết quả benchmark chưa được chứng nhận độc lập. Khả năng trùng với dữ liệu huấn luyện lịch sử chưa được loại trừ.'):null,
              apChart(classes,scores,data.target))),
          panel('Kết quả theo lớp','AP50 tại IoU 0,5. Khoảng cách được tính bằng điểm phần trăm.',
            table(['Lớp','Precision','Recall','AP50','AP50–95','Ảnh','Đối tượng','Còn thiếu','Mục tiêu'],rows,'Chất lượng theo lớp')));
      }
      const modelCard=panel('Model hiện hành',null,h('div',{class:'panel-body model-facts'},
        h('div',{},h('small',{},'Tên model'),h('strong',{},model.name)),
        h('div',{class:'model-identity'},h('small',{},'SHA-256'),h('code',{},model.model_id),
          btn('Sao chép',null,async()=>{
            try{await navigator.clipboard.writeText(model.model_id);toast('Đã sao chép SHA-256.');}
            catch{toast('Trình duyệt chưa cấp quyền sao chép. Bạn có thể chọn mã SHA-256 ở trên.','danger');}
          })),
        h('div',{},h('small',{},'Suy luận'),h('strong',{},model.image_size+' px'+(ctx.settings?.device?' · '+ctx.settings.device.toUpperCase():''))),
        h('div',{},h('small',{},'Số lớp'),h('strong',{},number(model.classes.length))),
        data.manifest?h('div',{},h('small',{},'Registry'),pill('SHA-256 khớp','green'),
          data.manifest.updated_at?h('small',{},'Cập nhật '+dateText(data.manifest.updated_at)):null):null,
        h('div',{},h('small',{},'Trạng thái'),pill(model.loaded?'Đã nạp model':'Nạp khi suy luận',model.loaded?'green':''))),
        reports.length?[selector]:[]);
      renderReport();
      body.replaceChildren(modelCard,bodyMetrics,comparison([...reports,...candidates],{classes},data.target,data.historical));
    }catch(error){if(!ctx.signal.aborted&&token===sequence)body.replaceChildren(refreshError(error,load));}
  }
  load();
}

function datasetPanel(dataset,classes){
  const splits=Object.values(dataset.splits);
  const all=splits.every(Number.isFinite)?splits.reduce((a,b)=>a+b,0):null;
  const boxCounts=classes.map(({name})=>dataset.per_class[name]?.boxes);
  const full=boxCounts.length>0&&boxCounts.every(Number.isFinite);
  const boxes=full?boxCounts.reduce((a,b)=>a+b,0):null;
  const balance=full&&Math.min(...boxCounts)>0?Math.max(...boxCounts)/Math.min(...boxCounts):null;
  const rows=classes.map(({id,name})=>[tag(name,id),number(dataset.per_class[name]?.images),number(dataset.per_class[name]?.boxes),
    Number.isFinite(dataset.per_class[name]?.boxes)&&full?progress(dataset.per_class[name].boxes,Math.max(1,...boxCounts),'Số box '+label(name)):'—']);
  const colors=['#2563eb','#159580','#7c4abd'];
  const splitBar=h('div',{class:'split-bar','aria-label':'Phân bố tập dữ liệu'});
  const splitItems=['train','val','test'].map((key,i)=>{
    const value=dataset.splits[key],dot=h('span',{class:'class-dot'});
    dot.style.backgroundColor=colors[i];
    if(all>0&&value>0){
      const segment=h('span',{title:key+' · '+number(value)+' ảnh'});segment.style.width=value/all*100+'%';segment.style.backgroundColor=colors[i];splitBar.append(segment);
    }
    return h('span',{},dot,key==='train'?'Train':splitText(key),h('strong',{},number(value)));
  });
  return h('div',{class:'page-stack'},h('div',{class:'kpi-grid four'},
    kpi('Tổng tệp ảnh',number(all),'image',dataset.name),kpi('Box trong train',number(boxes),'scan',classes.length+' lớp','cyan'),
    kpi('Tỷ lệ box lớn / nhỏ',Number.isFinite(balance)?balance.toFixed(2)+'×':'—','activity','Theo số box từng lớp','amber'),
    kpi('Ảnh augment train',number(dataset.augmentations),'layers','Ảnh được tạo bằng biến đổi','purple')),
    panel(dataset.name,'Báo cáo '+dataset.source+' · '+dateText(dataset.updated_at),
      h('div',{class:'panel-body'},splitBar,h('div',{class:'split-summary'},splitItems),
        Number.isFinite(dataset.source_families)?h('p',{class:'subtle'},number(dataset.source_families)+' nhóm nguồn trong train.'):null)),
    panel('Phân bố tập train','Một ảnh có thể xuất hiện trong thống kê của nhiều lớp.',
      table(['Lớp','Tệp ảnh chứa lớp','Bounding box','Tương quan số box'],rows,'Thống kê lớp trong tập train')));
}
export function datasetPage(host,ctx){
  const body=h('div',{class:'page-stack'},loading());
  host.replaceChildren(heading('Dữ liệu huấn luyện','Kiểm tra ảnh, nhãn, phân bố các tập chia và tiến độ thu thập ảnh nguồn.',
    [btn('Làm mới','refresh',load)]),body);
  let revision=0;
  async function load(){
    const current=++revision;body.replaceChildren(loading());
    try{
      const data=await api(endpoint('workspace/dataset'),{signal:ctx.signal});
      if(ctx.signal.aborted||current!==revision)return;
      const active=h('div',{class:'page-stack'});
      const choices=[data.benchmark,data.standard].filter(Boolean);
      const datasetSelect=select(choices.map((d,i)=>[i,d.name]),{'aria-label':'Chọn dataset báo cáo',onchange:render});
      function render(){
        const dataset=choices[Number(datasetSelect.value)||0];
        active.replaceChildren(dataset?datasetPanel(dataset,ctx.classes):placeholder('Chưa có báo cáo dataset','Các tập chỉ hiển thị khi có thống kê xác minh.',[],'database'));
      }
      const milestone=data.original_train;
      const rows=milestone?ctx.classes.map(({name,id})=>{
        const value=milestone.per_class[name],valid=Number.isFinite(value),goal=milestone.target;
        return [tag(name,id),number(value),number(goal),valid?number(Math.max(0,goal-value)):'—',
          valid?h('div',{class:'milestone-cell'},progress(value,Math.max(goal,value),'Tiến độ '+label(name)),percent(value/goal)):'—',
          !valid?pill('Chưa có số liệu'):value>=goal?pill('Đạt','green'):pill('Đang bổ sung','amber')];
      }):[];
      const audit=data.standard?.quality;
      render();
      body.replaceChildren(h('div',{class:'actions dataset-choice'},choices.length?field('Bộ dữ liệu báo cáo',datasetSelect):null),active,
        panel('Mục tiêu 5.000 ảnh nguồn mỗi lớp',milestone?'Ảnh gốc duy nhất trong train · snapshot '+dateText(milestone.snapshot_at)+' · '+milestone.source:null,
          milestone?table(['Lớp','Ảnh nguồn','Mục tiêu','Còn thiếu','Tiến độ','Trạng thái'],rows,'Tiến độ ảnh nguồn'):
            placeholder('Chưa có thống kê ảnh nguồn','Cần có báo cáo phân biệt ảnh gốc, ảnh dẫn xuất và ảnh augment.',[],'database')),
        panel('Kiểm tra chất lượng dữ liệu','Báo cáo lịch sử Standard V2.',
          audit?table(['Hạng mục','Kết quả'],[
            ['Kiểm tra kỹ thuật',audit.technical_passed?pill('Đạt','green'):pill('Chưa đạt','amber')],
            ['Box trùng ghi nhận',number(audit.duplicate_boxes)],['Box cần clip',number(audit.clipped_boxes)],
            ['Box phụ bị cắt đã lọc',number(audit.filtered_fragments)],['Phát hiện ngữ nghĩa chờ rà soát',number(audit.pending_findings)],
            ['Kiểm tra ảnh nền','Chưa có kết quả xác nhận'],['Chia nhóm nguồn',audit.grouping?'Nhóm nguồn và tinh chỉnh số nhãn':'—']
          ],'Kiểm tra Standard V2'):placeholder('Chưa có audit tương ứng','Đợi báo cáo kiểm tra kỹ thuật.',[],'database')));
    }catch(error){if(!ctx.signal.aborted&&current===revision)body.replaceChildren(refreshError(error,load));}
  }
  load();
}

const accuracySeries=columns.map(([key,label],i)=>({key,label,color:['#159580','#d08d11','#2563eb','#8b5cd1'][i]}));
const lossSeries=[['box','Box'],['cls','Phân loại'],['dfl','DFL']].flatMap(([key,label],i)=>[
  {key:'train/'+key+'_loss',label:'Train '+label,color:['#2563eb','#159580','#8b5cd1'][i]},
  {key:'val/'+key+'_loss',label:'Val '+label,color:['#5c89da','#d08d11','#ce558a'][i]}
]);
export function trainingPage(host,ctx){
  const body=h('div',{class:'page-stack'},loading());
  const runSelector=select([],{'aria-label':'Chọn lượt huấn luyện',onchange:()=>{selected=runSelector.value;load(true);}});
  const refresh=btn('Cập nhật','refresh',()=>load(true));
  host.replaceChildren(heading('Tiến độ huấn luyện','Đọc các epoch đã ghi và trạng thái từ báo cáo huấn luyện.',[refresh]),
    h('div',{class:'actions training-chooser'},field('Lượt huấn luyện',runSelector)),body);
  let selected='',timer=null,failures=0,inProgress=false,active=null;
  function schedule(){
    clearTimeout(timer);
    if(!ctx.signal.aborted&&!document.hidden&&failures<3)timer=setTimeout(()=>load(false),25000);
  }
  document.addEventListener('visibilitychange',()=>{
    clearTimeout(timer);
    if(!document.hidden&&failures<3&&!inProgress)load(false);
  },{signal:ctx.signal});
  async function load(manual){
    if(inProgress||ctx.signal.aborted)return;
    if(manual)failures=0;
    inProgress=true;refresh.disabled=true;runSelector.disabled=true;
    try{
      const data=await api(endpoint('workspace/training',{run:selected}),{signal:ctx.signal});
      if(ctx.signal.aborted)return;
      active=data.run;
      runSelector.replaceChildren(...data.runs.map(id=>h('option',{value:id},id)));
      if(active)runSelector.value=active.id;
      if(!active){body.replaceChildren(placeholder('Chưa có lượt phù hợp','Báo cáo sẽ xuất hiện khi có kết quả huấn luyện.',[],'pulse'));return;}
      failures=0;
      const last=active.epochs.at(-1),rows=active.epochs.map(r=>({...r,label:'E'+r.epoch}));
      const status={training:'Báo cáo ghi đang train',completed:'Đã hoàn thành',failed:'Thất bại',review_pending:'Chờ rà soát',
        evaluating:'Đang đánh giá theo báo cáo',ready:'Sẵn sàng theo báo cáo',rejected:'Đã từ chối'}[active.status]||'Chưa xác định';
      body.replaceChildren(h('div',{class:'page-stack'},h('div',{class:'kpi-grid four'},kpi('Epoch đã ghi',number(last?.epoch)+' / '+number(active.requested_epochs),'pulse','Theo CSV'),
        kpi('mAP50 mới nhất',percent(last?.map50),'activity','Validation','cyan'),kpi('mAP50–95 mới nhất',percent(last?.map50_95),'target','Validation','purple'),
        kpi('Tệp ảnh train',number(active.train_images),'database','Theo báo cáo lượt','mint')),
        panel('Tình trạng báo cáo',active.id,h('div',{class:'panel-body quality-summary'},pill(status,active.status==='completed'?'green':'amber'),
          pill('Cập nhật '+dateText(active.updated_at)),pill('Model gốc '+shortId(active.model_id)),
          active.dataset?pill('Dataset '+active.dataset):null,active.source?pill('Nguồn '+active.source):null,
          active.published===null?null:pill(active.published?'Đã phát hành theo báo cáo':'Chưa phát hành'),
          h('p',{class:'subtle'},'Trạng thái tiến trình trực tiếp: chưa xác minh.'))),
        panel('Chỉ số theo epoch','Tập validation của lượt huấn luyện.',
          h('div',{class:'panel-body'},rows.length?lineChart(rows,accuracySeries,{cap:1,caption:'Chỉ số validation theo epoch'}):
            placeholder('Chưa có epoch hoàn chỉnh','Biểu đồ xuất hiện khi CSV có kết quả.',[],'pulse'))),
        rows.some(row=>lossSeries.some(s=>Number.isFinite(row[s.key])))?
          panel('Loss theo epoch',null,h('div',{class:'panel-body'},lineChart(rows,lossSeries,{caption:'Loss train và validation'}))):null,
        rows.length?panel('Epoch gần nhất',null,table(['Epoch',...columns.map(c=>c[1])],active.epochs.slice(-10).reverse()
          .map(row=>[number(row.epoch),...columns.map(c=>percent(row[c[0]]))]),'Chi tiết epoch')):null));
    }catch(error){
      failures++;
      if(!ctx.signal.aborted)body.replaceChildren(refreshError(error,()=>load(true)));
    }finally{inProgress=false;runSelector.disabled=false;refresh.disabled=false;schedule();}
  }
  load(false);
  return ()=>clearTimeout(timer);
}
