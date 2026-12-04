import {api,endpoint} from './api.mjs';
import {number,percent} from './helpers.mjs';
import {photoIntake} from './photo-intake.mjs';
import {completionErrors} from './data-completion.mjs';
import {btn,download,field,h,heading,kpi,label,link,loading,panel,pill,placeholder,refreshError,select,shortId,table,tag} from './ui.mjs';

const path=(operation,params)=>endpoint('dataset-builder/'+operation,params);
const post=(operation,payload)=>api(path(operation),{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify(payload),signal:AbortSignal.timeout(25000)});
const states={WAITING_FOR_DATA:'Chờ dữ liệu',WAITING_FOR_REVIEW:'Chờ duyệt',WAITING_FOR_GPU:'Chờ GPU',DATASET_BUILDING:'Đang dựng',
  AUDIT_FAILED:'Audit thất bại',READY_FOR_FINE_TUNING:'Sẵn sàng fine-tuning',DATASET_READY:'Đạt',
  DATASET_READY_WITH_WARNINGS:'Đạt, có cảnh báo',DATASET_REJECTED:'Dataset bị chặn',INSUFFICIENT_DATA:'Thiếu dữ liệu',
  REVIEW_REQUIRED:'Cần duyệt hoặc audit',LEAKAGE_DETECTED:'Xung đột nguồn đánh giá'};
const folds={train:'Train',regression:'Hồi quy lịch sử',historical_test:'Test lịch sử',real_validation:'Validation thực tế',
  final_holdout:'Final holdout',field_reference:'Ảnh hiện trường tham chiếu'};
const reasons={...completionErrors,approved_camera_train_target:'Chưa đủ ảnh camera đã duyệt cho train',
  independent_camera_train_groups:'Thiếu nhóm camera train độc lập',training_class_coverage:'Train chưa đủ 10 lớp',
  historical_replay_class_coverage:'Replay chưa đủ đại diện 10 lớp',historical_regression_missing:'Thiếu benchmark hồi quy lịch sử',
  independent_validation_class_coverage:'Validation thực tế thiếu ground truth theo lớp',locked_final_holdout_missing:'Chưa có holdout đã khóa',
  gpu_busy_or_insufficient_vram:'GPU đang bận hoặc VRAM trống thấp',ram_unverified_or_low:'RAM trống thấp hoặc chưa đo được',
  dataset_disk_space:'Dung lượng đĩa không đủ để ghi bản sao an toàn',
  time_estimate_or_budget_insufficient:'Ngân sách thời gian chưa đủ hoặc chưa có số đo',holdout_class_coverage:'Holdout thiếu ground truth theo lớp'};
const choice={auto:'Tự đề xuất',balanced:'Balanced Replay',full:'Full Replay',targeted:'Targeted Replay',
  hard:'Hard Example Replay',class_aware:'Class-aware Replay',domain:'Domain-aware Replay'};
const bySource={historical_semantics_not_certified:'Nhãn lịch sử cần rà ngữ nghĩa theo lớp',
  historical_augmentation_lineage_incomplete:'Dữ liệu lịch sử thiếu thông tin augment ở một số dòng',
  byte_audit_not_run:'Chưa đọc byte ảnh/nhãn trong dry-run',field_photos_require_independent_annotation:'Ảnh hiện trường đang chờ nhãn độc lập',
  overlapping_or_repeated_sources_quarantined:'Đã cách ly ảnh trùng hoặc giao nguồn',
  legacy_benchmark_overlap:'Một nhóm trùng trong benchmark lịch sử',
  legacy_benchmark_changed_requires_new_baseline_run:'Benchmark lịch sử mới cần đo lại baseline và candidate cùng phiên bản',
  camera_coverage_below_fine_tuning_target:'Đủ kiểm tra định dạng snapshot, còn thiếu độ phủ camera cho fine-tuning',
  protected_source_overlap:'Nhóm nguồn nối với tập được bảo vệ',camera_source_policy_conflict:'Phiên camera xung đột phạm vi'};
const metric=(value,suffix='')=>Number.isFinite(value)?number(value)+suffix:'—';

export function datasetBuilderPage(host,ctx){
  const controls=h('div',{class:'builder-controls'});
  const body=h('div',{class:'page-stack'},loading());
  const status=h('p',{class:'builder-status',role:'status'});
  let sourceData=null,job=null,wait=null,lock=false,settings=null,version=0,configured=false;
  const source=select([],{'aria-label':'Nguồn replay'});
  const strategy=select(Object.entries(choice),{'aria-label':'Chiến lược replay'});
  const mode=select([['fast','Nhanh'],['balanced','Cân bằng'],['max_quality','Chất lượng tối đa']],{},'balanced');
  const budget=h('input',{type:'number',min:10,max:40000,value:2000,required:true});
  const hours=h('input',{type:'number',min:.25,max:168,step:.25,value:72,required:true});
  const seed=h('input',{type:'number',min:0,max:2147483647,value:42,required:true});
  const legacy=select([['block','Chặn khi giao nguồn'],['quarantine','Cách ly nhóm val/test lịch sử']]);
  const sessions=h('div',{class:'builder-sessions'});
  const auto=h('input',{type:'checkbox'});
  const autoBuilder=h('input',{type:'checkbox'});
  const dry=btn('Chạy dry-run','search',()=>run('dry-run'));
  const audit=btn('Audit ảnh và nhãn','scan',()=>run('audit'));
  const build=btn('Tạo dataset version','database',()=>run('build'),{className:'button primary'});
  const save=btn('Lưu tự động chuẩn bị','check',savePolicy);
  const report=btn('Tải báo cáo','download',()=>job?.result&&download('phase03-dataset-report.json',JSON.stringify(job.result,null,2),'application/json'));
  const reload=btn('Làm mới','refresh',load);
  const fieldImport=btn('Đưa ảnh hiện trường vào hàng duyệt','image',importReference);
  const adoption=h('div',{class:'actions',role:'status'});
  host.replaceChildren(heading('Intelligent Dataset Builder','Chọn replay, kiểm tra nguồn và dựng phiên bản dữ liệu từ các mẫu đã xác nhận.',
    [reload,link('Hoàn thiện dữ liệu','check','#data-completion'),link('Annotation Studio','scan','#annotation')]),
    controls,h('div',{class:'builder-controls'},photoIntake(ctx.signal,load,
      {purpose:ctx.params.get('purpose'),open:ctx.params.get('intake')==='1'})),status,body);
  function options(){
    return {source:source.value,strategy:strategy.value,mode:mode.value,budget:budget.valueAsNumber,hours:hours.valueAsNumber,
      seed:seed.valueAsNumber,legacy_overlap:legacy.value,collection_goals:settings?.options.collection_goals??null,
      sessions:[...sessions.querySelectorAll('input:checked')].map(input=>input.value)};
  }
  function sync(){
    for(const button of [dry,audit,build,save,fieldImport])button.disabled=lock||!sourceData;
    report.disabled=!job?.result;
    autoBuilder.disabled=!auto.checked||lock;
  }
  auto.addEventListener('change',sync);
  function setup(){
    const selected=source.value||settings.options.source;
    source.replaceChildren(...sourceData.historical.map(item=>h('option',{value:item.id,disabled:!item.available},item.id)));
    if(sourceData.historical.some(item=>item.id===selected&&item.available))source.value=selected;
    const prior=new Set(configured?options().sessions:settings.options.sessions);
    if(!configured){
      for(const [key,input] of Object.entries({strategy,mode,budget,hours,seed,legacy_overlap:legacy}))input.value=settings.options[key];
      configured=true;
    }
    const train=sourceData.sessions.filter(item=>item.split==='train');
    sessions.replaceChildren(...train.map(item=>h('label',{class:'check'},
      h('input',{type:'checkbox',value:item.id,checked:prior.has(item.id)}),item.name)));
    auto.checked=settings.enabled;autoBuilder.checked=settings.build;
    controls.replaceChildren(panel('Kế hoạch dựng tập',null,h('div',{class:'panel-body form-grid'},
      h('div',{class:'builder-inputs'},field('Nguồn lịch sử',source),field('Replay',strategy),field('Chế độ',mode),
        field('Giới hạn replay',budget),field('Ngân sách giờ',hours),field('Seed',seed),field('Giao nguồn đánh giá lịch sử',legacy)),
      train.length?h('details',{},h('summary',{},'Chọn phiên train camera'),sessions,h('p',{class:'subtle'},'Bỏ trống để dùng tất cả phiên train đã duyệt.')):null,
      h('div',{class:'actions'},dry,audit,build,report),h('details',{},h('summary',{},'Tự động chuẩn bị'),
        h('div',{class:'form-grid'},h('label',{class:'check'},auto,'Theo dõi các lần duyệt mới'),
          h('label',{class:'check'},autoBuilder,'Tạo snapshot khi vượt quality gate'),save)),
      h('div',{class:'actions'},fieldImport,adoption))));
    sync();
  }
  async function load(){
    const token=++version;
    reload.disabled=true;
    try{
      const [data,policy,latest]=await Promise.all([
        api(path('sources'),{signal:ctx.signal}),api(path('automation'),{signal:ctx.signal}),api(path('jobs/latest'),{signal:ctx.signal})]);
      if(ctx.signal.aborted||token!==version)return;
      sourceData=data;settings=policy;job=latest;
      setup();render();watch(latest);
    }catch(error){if(!ctx.signal.aborted&&token===version)body.replaceChildren(refreshError(error,load));}
    finally{if(token===version)reload.disabled=false;}
  }
  async function run(kind){
    if(lock||![budget,hours,seed].every(input=>input.reportValidity()))return;
    if(kind==='build'&&!window.confirm('Dựng một snapshot mới nếu audit đạt yêu cầu?'))return;
    lock=true;sync();status.textContent='Đang gửi yêu cầu…';
    try{
      job=await post(kind,options());
      if(ctx.signal.aborted)return;
      watch(job);
    }catch(error){status.textContent=error.message;lock=false;sync();}
  }
  function watch(target){
    clearTimeout(wait);
    if(!target||target.status!=='running'){lock=false;sync();return;}
    lock=true;sync();
    status.textContent=target.action==='build'?'Đang audit và dựng dataset…':
      ['audit','preview'].includes(target.action)?'Đang đọc byte ảnh và nhãn. Quét chạy tuần tự trên CPU.':'Đang đối chiếu manifest và chọn replay…';
    wait=setTimeout(async()=>{
      try{
        const current=await api(path('jobs/'+target.id),{signal:ctx.signal});
        if(ctx.signal.aborted)return;
        job=current;
        if(job.status==='running'){watch(job);return;}
        lock=false;
        if(job.result?.version){
          sourceData.versions=await api(path('versions'),{signal:ctx.signal});
        }
        render();
      }catch(error){if(!ctx.signal.aborted){lock=false;status.textContent=error.message;sync();}}
    },1200);
  }
  async function savePolicy(){
    if(lock||![budget,hours,seed].every(input=>input.reportValidity()))return;
    lock=true;sync();
    try{settings=await post('automation',{enabled:auto.checked,build:auto.checked&&autoBuilder.checked,options:options()});
      status.textContent='Đã lưu chế độ tự động chuẩn bị.';}
    catch(error){status.textContent=error.message;}finally{lock=false;sync();}
  }
  async function importReference(){
    if(lock||!window.confirm('Đưa bản sao ảnh hiện trường vào hàng duyệt tham chiếu? Nguồn này chưa đủ căn cứ để dùng làm benchmark độc lập.'))return;
    lock=true;sync();adoption.textContent='Đang đọc ảnh hiện trường…';
    try{
      const result=await post('field-import',{consent:true});
      const saved=result.outcomes.filter(row=>row.outcome==='saved').length;
      adoption.replaceChildren(saved+' / '+result.photos+' ảnh được tiếp nhận. ',link('Mở hàng duyệt','scan','#annotation?session='+result.session_id));
    }catch(error){adoption.textContent=error.message;}finally{lock=false;sync();}
  }
  function render(){
    if(!sourceData)return;
    const data=job?.result;
    const model=sourceData.model,current=sourceData.training;
    const gpu=(data?.readiness.resources||sourceData.resources).gpu;
    if(job?.status!=='running')status.textContent=job?.error?.message||(data?.version?'Đã tạo '+data.version.id:
      data?states[data.quality_gate]||data.quality_gate:'');
    const cards=h('div',{class:'kpi-grid four builder-metrics'},
      kpi('Model đang phục vụ',shortId(model.checksum),'scan',model.source_data||'Chưa rõ provenance'),
      kpi('Dataset đang huấn luyện',metric(current.train_images,' ảnh'),'database',current.data||'Chưa có trạng thái'),
      kpi('GPU',gpu.state==='busy'?'Đang dùng':gpu.state==='available'?'Khả dụng':'Chưa xác định','activity',metric(gpu.free_mib,' MiB trống')),
      kpi('Phiên bản mới nhất',sourceData.versions[0]?.id||'—','layers',data?states[data.readiness.status]||data.readiness.status:'Chưa có kết quả preflight'));
    const versions=panel('Lịch sử phiên bản',null,sourceData.versions.length?table(['Phiên bản','Replay','Ảnh','Ảnh camera train','Manifest','Audit','Cấu hình'],
      sourceData.versions.map(item=>{
        const id=item.id;
        const artifact=(name,text)=>/^round-[a-f0-9]{20}$/.test(id)?h('a',{href:path('versions/'+id+'/'+name),download:''},text):'—';
        return [id,choice[item.strategy],number(item.images),number(item.camera_train),artifact('manifest','Tải manifest'),
          artifact('audit','Tải audit'),artifact('training-plan','Tải cấu hình')];
      }),'Dataset versions'):placeholder('Chưa có phiên bản','Dataset đạt quality gate sẽ xuất hiện tại đây.'));
    if(!data){body.replaceChildren(cards,versions);sync();return;}
    const counts=data.distribution;
    const train=counts.train?.by_class||{};
    const classes=ctx.classes.map(c=>{
      const row=train[c.name]||{}, priority=data.priorities[c.id];
      return [tag(c.name,c.id),metric(row.images),metric(row.boxes),metric(row.source_groups),percent(priority?.ap50),
        metric(priority?.verified_errors),percent(priority?.score)];
    });
    const columns=Object.entries(counts).map(([split,row])=>[folds[split]||split,number(row.images),number(row.historical),number(row.camera),
      number(row.negatives),number(row.source_groups),h('progress',{value:row.camera,max:Math.max(1,row.images),'aria-label':'Tỷ lệ ảnh camera'})]);
    const checks=panel('Quality gate và nguồn',data.audit.deep?'Đối chiếu byte ảnh, label và pHash trên dữ liệu dự kiến dùng.':'Dry-run theo manifest.',
      h('div',{class:'panel-body form-grid'},h('div',{class:'actions'},pill(states[data.quality_gate]||data.quality_gate),
        pill(metric(data.audit.verified_files,' tệp đã kiểm tra')),pill(metric(data.audit.duplicate_groups,' nhóm trùng')),
        pill(metric(data.audit.metadata_collisions,' nhóm giao tập theo metadata')),pill(metric(data.audit.quarantine_count,' ảnh loại'))),
        h('ul',{},...data.audit.issues.slice(0,12).map(item=>h('li',{},item.severity+' · '+(bySource[item.code]||item.code)+(item.id?' · '+item.id:'')))),
        Object.keys(data.audit.quarantined).length?h('details',{},h('summary',{},'Lý do loại ảnh'),
          table(['Mẫu','Lý do'],Object.entries(data.audit.quarantined).map(([id,reason])=>[id,bySource[reason]||reason]),'Ảnh bị loại')):null));
    const readiness=panel('Training Readiness',null,h('div',{class:'panel-body form-grid'},
      h('div',{class:'actions'},pill(states[data.readiness.status]||data.readiness.status),
        pill(choice[data.sampling.strategy]),pill('Đề xuất '+choice[data.strategy_recommendation]),
        pill(metric(data.training_plan.estimated_training_hours,' giờ train ước tính'))),
      h('ul',{},...data.readiness.missing.map(item=>h('li',{},reasons[item]||item))),
      h('p',{class:'subtle'},'Mốc lịch sử '+metric(data.running_training.observed_epoch_seconds,' giây/epoch')+
        ' · '+'Cấu hình '+metric(data.training_plan.epochs,' epoch')+' · '+metric(data.training_plan.imgsz,' px')+
        ' · batch '+metric(data.training_plan.batch)+'.')));
    const bank=panel('Hard Example Bank',metric(data.hard_example_count,' mẫu camera train'),
      data.hard_examples.length?table(['Mẫu','Lỗi','Điều kiện','Nhóm'],data.hard_examples.slice(0,20).map(item=>[
        h('a',{href:'#annotation?sample='+item.id},shortId(item.id)),item.errors.join(', ')||'—',
        item.conditions.join(', ')||'—',shortId(item.source_group)]),'Hard examples'):
        placeholder('Chưa có hard example đủ điều kiện','Các mẫu phải có nhãn xác nhận và thuộc train.'));
    const references=Object.values(data.camera.field_references||{}).reduce((sum,count)=>sum+count,0);
    const overview='Camera đã duyệt '+metric(data.camera.approved_total)+' / '+metric(data.camera.collected)+
      ' · '+metric(data.camera.confirmed_negatives)+' ảnh nền xác nhận · '+number(references)+' ảnh tham chiếu riêng';
    body.replaceChildren(cards,checks,readiness,
      panel('Ảnh theo tập',overview,
        table(['Tập','Ảnh','Lịch sử','Camera','Ảnh nền','Nhóm nguồn','Tỷ lệ camera'],columns,'Tỷ lệ theo tập')),
      panel('Phân bố 10 lớp trong train',null,table(['Lớp','Ảnh','Box','Nhóm','AP50','Lỗi xác minh','Ưu tiên'],classes,'Phân bố theo lớp')),
      bank,versions);
    sync();
  }
  sync();load();
  return ()=>clearTimeout(wait);
}
