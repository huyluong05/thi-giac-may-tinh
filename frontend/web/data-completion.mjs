import {api,endpoint} from './api.mjs';
import {number} from './helpers.mjs';
import {btn,field,h,heading,link,loading,panel,pill,placeholder,refreshError,shortId,table,tag} from './ui.mjs';

const path=(operation)=>endpoint('dataset-builder/'+operation);
const folds={
  train:{label:'Train',purpose:'train',min:30,max:50},
  real_validation:{label:'Validation thực tế',purpose:'val',min:10,max:15},
  final_holdout:{label:'Final holdout',purpose:'holdout',min:10,max:15}
};
const conditions={front:'mặt trước',back:'mặt sau',oblique:'góc nghiêng',near:'gần',far:'xa',
  low_light:'thiếu sáng',partially_occluded:'che khuất',complex_background:'nền phức tạp',confusable:'tài sản dễ nhầm'};
export const completionErrors={
  approved_camera_train_target:'Chưa đủ ảnh camera đã duyệt cho train',
  independent_camera_train_groups:'Chưa đủ nhóm nguồn train',
  training_class_coverage:'Train thiếu lớp',
  historical_replay_class_coverage:'Replay lịch sử thiếu lớp',
  historical_regression_missing:'Thiếu tập hồi quy lịch sử',
  independent_validation_class_coverage:'Validation thiếu lớp',
  locked_final_holdout_missing:'Chưa có final holdout',
  holdout_class_coverage:'Final holdout thiếu lớp',
  confirmed_training_negatives:'Cần ít nhất một ảnh nền được xác nhận trong train',
  collection_goals_train:'Train thiếu ảnh hoặc nguồn theo lớp',
  collection_goals_real_validation:'Validation thiếu ảnh hoặc nguồn theo lớp',
  collection_goals_final_holdout:'Final holdout thiếu ảnh hoặc nguồn theo lớp',
  reviewed_camera_image_missing:'Ảnh đã duyệt thiếu file gốc',
  benchmark_source_unverified:'Đã bỏ mẫu benchmark thiếu mã địa điểm, tài sản hoặc nguồn video',
  dataset_disk_space:'Dung lượng đĩa chưa đủ',
  gpu_busy_or_insufficient_vram:'GPU đang bận hoặc VRAM trống thấp',
  ram_unverified_or_low:'RAM trống thấp hoặc chưa đo được',
  time_estimate_or_budget_insufficient:'Thiếu số đo hoặc ngân sách thời gian',
  historical_semantics_not_certified:'Một số nhãn lịch sử cần rà lại ngữ nghĩa',
  historical_augmentation_lineage_incomplete:'Một số ảnh lịch sử thiếu thông tin ảnh gốc hoặc augmentation',
  overlapping_or_repeated_sources_quarantined:'Đã cách ly ảnh trùng hoặc giao nguồn',
  legacy_benchmark_overlap:'Benchmark lịch sử có nhóm giao nguồn',
  legacy_benchmark_changed_requires_new_baseline_run:'Cần đo lại baseline trên benchmark lịch sử đã cách ly',
  camera_source_policy_conflict:'Một nguồn camera xuất hiện ở nhiều tập',
  invalid_model_registry:'Checksum model chính và registry không khớp',
  serving_train_manifest_unavailable:'Chưa xác minh được manifest dữ liệu từng huấn luyện model chính',
  serving_model_training_source_match:'Ảnh đánh giá trùng dữ liệu model chính đã học',
  field_photos_require_independent_annotation:'Ảnh hiện trường chưa xác minh nguồn được giữ ngoài benchmark',
  byte_audit_not_run:'Chưa chạy kiểm tra nội dung ảnh và nhãn'
};
const gates={REVIEW_REQUIRED:'Cần duyệt hoặc kiểm tra',INSUFFICIENT_DATA:'Thiếu dữ liệu',LEAKAGE_DETECTED:'Giao nguồn',
  DATASET_REJECTED:'Audit chặn',DATASET_READY:'Đạt audit',DATASET_READY_WITH_WARNINGS:'Đạt audit, có cảnh báo'};
const text=key=>completionErrors[key]||key;
const reviewHref='#annotation?review=1&scope=camera';
const ready=code=>['DATASET_READY','DATASET_READY_WITH_WARNINGS'].includes(code);
function capture(label,purpose,{source,target}={}){
  const query=new URLSearchParams({purpose});
  if(source)query.set('source',source);
  if(target!=null)query.set('target',target);
  return link(label,source?'image':'camera','#camera?'+query);
}
const intake=(label,purpose)=>link(label,'image','#dataset-builder?intake=1&purpose='+purpose);

function collectionDeficit(data,role,learning){
  const benchmark=role!=='train';
  const boxes=benchmark?Math.max(0,learning.benchmark_objects-data.ground_truth):0;
  const sources=Math.max(data.sources_missing,benchmark?learning.benchmark_groups-data.source_groups:0);
  return [
    data.images_missing&&data.images_missing+' ảnh',boxes&&boxes+' box đã duyệt',sources&&sources+' nhóm nguồn'
  ].filter(Boolean);
}

export function dataCompletionPage(host,ctx){
  const body=h('div',{class:'page-stack'},loading());
  const notice=h('p',{class:'builder-status',role:'status'});
  const reload=btn('Làm mới','refresh',load);
  let completion=null,policy=null,learning=null,job=null,poll=null,requesting=false;
  const destinations=new Map([['review',0],['background',1],['coverage',2],['audit',3]]);
  let destination=destinations.get(ctx.params.get('focus'));
  function jump(index){
    const title=body.children[index]?.querySelector('h2');
    if(title){title.tabIndex=-1;title.focus({preventScroll:true});title.scrollIntoView({block:'start'});}
  }
  const jumpToCoverage=btn('Xem bảng thiếu ảnh','list',()=>jump(2),{disabled:true});
  host.replaceChildren(heading('Hoàn thiện dữ liệu huấn luyện',
    'Duyệt ảnh, tách nguồn benchmark và tạo snapshot YOLO cho vòng học tiếp theo.',
    [jumpToCoverage,reload,link('Dataset Builder','database','#dataset-builder')]),
  notice,body);

  async function load(){
    reload.disabled=true;
    jumpToCoverage.disabled=true;
    try{
      [completion,policy,job,learning]=await Promise.all([
        api(path('completion'),{signal:ctx.signal,timeoutMs:60000}),
        api(path('automation'),{signal:ctx.signal}),api(path('jobs/latest'),{signal:ctx.signal}),
        api(endpoint('continual-learning/policy'),{signal:ctx.signal})]);
      if(!ctx.signal.aborted){
        render();watch();
        if(destination!=null){jump(destination);destination=null;}
      }
    }catch(error){if(!ctx.signal.aborted)body.replaceChildren(refreshError(error,load));}
    finally{reload.disabled=false;}
  }

  async function submit(key,payload){
    return api(path(key),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload),
      signal:AbortSignal.any([ctx.signal,AbortSignal.timeout(15000)])});
  }

  function watch(){
    clearTimeout(poll);
    if(job?.status!=='running')return;
    poll=setTimeout(async()=>{
      try{
        job=await api(path('jobs/'+job.id),{signal:ctx.signal});
        if(job.status==='running'){watch();return;}
        await load();
      }catch(error){if(!ctx.signal.aborted)notice.textContent=error.message;}
    },1500);
  }

  async function run(action,payload){
    if(requesting||job?.status==='running')return;
    requesting=true;render();
    notice.textContent='Đang gửi yêu cầu…';
    try{
      const response=await submit(action,payload);
      if(ctx.signal.aborted)return;
      if(action==='automation'){
        notice.textContent='Đã lưu mục tiêu và chế độ chuẩn bị.';
        await load();
      }else{
        job=response;notice.textContent='Đã gửi yêu cầu.';watch();
      }
    }catch(error){if(!ctx.signal.aborted)notice.textContent=error.message;}
    finally{requesting=false;if(!ctx.signal.aborted)render();}
  }

  function queueCards(items){
    if(!items.length)return placeholder('Hàng chờ trống');
    return h('ul',{class:'completion-queue'},items.map(item=>{
      const title=item.name||item.session_name+' · '+shortId(item.id);
      return h('li',{},item.thumbnail_url?h('img',{src:item.thumbnail_url,alt:'',loading:'lazy',width:84,height:58}):null,
        h('div',{},h('strong',{},title),h('small',{},item.state==='draft'?'Bản nháp':'Chờ duyệt'),
          item.image_url?h('a',{href:item.image_url,target:'_blank',rel:'noopener'},'Ảnh gốc'):h('small',{},'Thiếu ảnh gốc')),
        link('Mở để duyệt','scan',reviewHref+'&sample='+item.id));
    }));
  }

  function collectionStep(disabled,coverage){
    const opts={...policy.options};
    const inputs=Object.entries(folds).map(([key,fold])=>[key,h('input',{
      type:'number',min:fold.min,max:fold.max,required:true,value:coverage.targets[key],disabled})]);
    const enabled=h('input',{type:'checkbox',checked:policy.enabled&&policy.build,disabled});
    const save=h('form',{class:'form-grid',onsubmit:event=>{
      event.preventDefault();
      const goals=Object.fromEntries(inputs.map(([key,input])=>[key,input.valueAsNumber]));
      run('automation',{enabled:enabled.checked||policy.enabled&&!policy.build,build:enabled.checked,
        options:{...opts,collection_goals:goals}});
    }},h('div',{class:'builder-inputs'},inputs.map(([key,input])=>field(folds[key].label+' · ảnh/lớp',input))),
    h('label',{class:'check'},enabled,'Tự audit và tạo snapshot khi có đủ dữ liệu đã duyệt'),
    h('button',{class:'button',type:'submit',disabled},'Lưu mục tiêu'));
    const columns=Object.values(folds).flatMap(fold=>['Ảnh','Box','Nguồn','Tài sản'].map(value=>fold.label+' · '+value));
    const rows=coverage.classes.map(row=>{
      const missing=[];
      const cells=Object.entries(folds).flatMap(([key,fold])=>{
        const data=row.splits[key];
        const needs=collectionDeficit(data,key,learning);
        if(needs.length)missing.push(h('li',{},fold.label+' · '+needs.join(', '),capture('Thu '+fold.label,fold.purpose,{target:row.id})));
        return [data.images,data.ground_truth,data.source_groups,data.physical_assets].map(value=>h('span',{class:'numeric'},number(value)));
      });
      const diversity=Object.entries(folds).map(([key,fold])=>h('p',{},fold.label+' · '+
        (row.splits[key].conditions_missing.map(key=>conditions[key]).join(', ')||'đã có đủ điều kiện gợi ý')));
      return [String(row.id),tag(row.name,row.id),...cells,
        h('div',{class:'completion-missing'},missing.length?h('ul',{},missing):null,
          h('details',{},h('summary',{},'Góc và điều kiện còn thiếu'),diversity)),
        pill(missing.length?'Đang bổ sung':'Đạt chỉ tiêu lớp',missing.length?'amber':'green')];
    });
    const counts=Object.entries(folds).map(([key,fold])=>pill(fold.label+' · '+
      number(coverage.classes.filter(row=>!collectionDeficit(row.splits[key],key,learning).length).length)+
      '/'+coverage.classes.length+' lớp · '+number(coverage.sources_by_split[key])+' nhóm nguồn'));
    return panel('3. Thu benchmark độc lập',
      'Dùng các tài sản, video và địa điểm tách biệt giữa ba tập. Chỉ tiêu khởi điểm cần nguồn đa dạng và chưa đủ để xác nhận AP50 98%.',
      h('div',{class:'panel-body form-grid'},
        h('div',{class:'actions'},counts),
        h('p',{class:'subtle'},'Train cần '+coverage.minimum_sources_per_class+' nhóm nguồn mỗi lớp và '+
          learning.minimum_groups+' nhóm nguồn toàn tập. Validation và holdout cần ít nhất '+learning.benchmark_objects+
          ' box và '+Math.max(coverage.minimum_sources_per_class,learning.benchmark_groups)+' nhóm nguồn mỗi lớp, mỗi tập.'),
        save,h('div',{class:'completion-collection'},Object.values(folds).map(fold=>h('section',{},h('h3',{},fold.label),
          h('div',{class:'actions'},capture('Camera',fold.purpose),intake('Nhập ảnh điện thoại',fold.purpose),capture('Mở video',fold.purpose,{source:'video'}))))),
        table(['Class ID','Lớp',...columns,'Cần bổ sung','Trạng thái'],rows,'Độ phủ mẫu camera được duyệt theo 10 lớp')));
  }

  function render(){
    if(!completion||!policy)return;
    const {queue,readiness,versions}=completion;
    const counts=queue.counts;
    const candidates=queue.pending.filter(item=>item.candidate);
    const disabled=requesting||job?.status==='running';
    reload.disabled=requesting;
    jumpToCoverage.disabled=false;
    const result=job?.result;
    const opts=policy.options;
    const applicable=result?.camera_revision_token===completion.camera_revision_token&&
      result?.historical_manifest_sha256===completion.historical_manifest_sha256&&
      result?.baseline.checksum===completion.baseline.checksum&&JSON.stringify(job?.options)===JSON.stringify(opts);
    const problems=[...new Set([...(applicable?result.readiness:readiness).publication_missing])];
    const audit=applicable?result.audit:completion.audit;
    const issues=[...new Set(audit.issues.map(item=>item.code))];
    const version=versions[0];
    const gpu=readiness.resources.gpu;
    const unresolved=audit.unresolved_count;
    body.replaceChildren(
      panel('1. Kiểm duyệt ảnh camera','Mở ảnh để xem box gợi ý, sửa nhãn, duyệt hoặc từ chối. Sau khi duyệt, Studio chuyển sang ảnh tiếp theo.',
        h('div',{class:'panel-body form-grid'},h('div',{class:'actions'},pill(queue.pending.length+' ảnh chờ'),
          pill(((counts.approved||0)+(counts.negative||0))+' ảnh đã xác minh','green'),pill((counts.rejected||0)+' ảnh từ chối'),
          counts.field_reference?pill(counts.field_reference+' ảnh tham chiếu tách riêng'):null),
        queueCards(queue.pending)),
        queue.pending.length?[link('Bắt đầu duyệt','scan',reviewHref)]:[]),
      panel('2. Xác nhận ảnh nền','Kiểm tra toàn bộ ảnh, đánh dấu đã rà đủ 10 lớp rồi bấm Xác nhận ảnh nền để tạo nhãn YOLO rỗng. Nếu thấy tài sản, thêm box hoặc từ chối ảnh.',
        h('div',{class:'panel-body form-grid'},h('div',{class:'actions'},pill(candidates.length+' ứng viên chờ'),
          pill((counts.negative||0)+' ảnh nền đã xác nhận','green')),queueCards(candidates)),
        [intake('Nhập thêm ứng viên','train')]),
      collectionStep(disabled,applicable?result.collection:completion.collection),
      panel('4. Tạo phiên bản YOLO','Audit kiểm tra ảnh, nhãn, checksum, replay và tách nguồn trước khi ghi snapshot mới.',
        h('div',{class:'panel-body form-grid'},
          h('div',{class:'actions'},pill(gates[applicable?result.quality_gate:completion.quality_gate]||'Chờ kiểm tra'),
            pill(unresolved?number(unresolved)+' nhóm giao tập chưa xử lý':audit.deep?'Audit không còn giao tập':'Chưa kiểm tra byte cho dữ liệu này',unresolved?'amber':''),
            pill('GPU · '+(gpu.state==='available'?'khả dụng':gpu.state==='busy'?'đang bận':'chưa xác minh')+(gpu.free_mib==null?'':' · '+gpu.free_mib+' MiB trống'))),
          readiness.missing.includes('gpu_busy_or_insufficient_vram')?
            h('p',{class:'subtle'},'Có thể audit trên CPU. Cần GPU khả dụng và đủ VRAM trước khi chạy kế hoạch train.'):null,
          h('p',{class:'subtle'},'Nguồn replay '+opts.source+' · '+(opts.legacy_overlap==='quarantine'?
            'Cách ly giao nguồn val/test lịch sử.':'Chặn khi phát hiện nhóm bảo vệ giao nhau.')),
          problems.length?h('ul',{},problems.map(key=>h('li',{},text(key)))):null,
          unresolved?h('details',{},h('summary',{},'Nhóm giao tập phải xử lý'),
            h('p',{class:'subtle'},'Loại ảnh của nhóm camera bị giao tập và thu lại từ nguồn độc lập. Ảnh holdout giữ vai trò ban đầu.'),
            h('ul',{},audit.unresolved.map(item=>h('li',{},item.group+' · '+Object.keys(item.splits).join(' / '),
              item.reason==='camera_source_policy_conflict'?h('ul',{},Object.entries(item.splits).flatMap(([split,ids])=>
                ids.map(id=>h('li',{},h('a',{href:'#annotation?review=1&sample='+id},split+' · '+shortId(id)))))):null)))):null,
          issues.length?h('details',{},h('summary',{},'Kết quả audit'),
            h('ul',{},issues.map(code=>h('li',{},text(code))))):null,
          job?.status==='running'?h('p',{role:'status'},'Đang chạy '+job.action+' trên CPU…'):null,
          job?.error?h('p',{role:'alert'},job.error.message):null,
          version?h('p',{},'Snapshot '+version.id+' · '+number(version.images)+' ảnh · ',h('a',{
            href:path('versions/'+version.id+'/manifest')},'Tải manifest')):h('p',{class:'subtle'},'Chưa có snapshot YOLO chính thức.')),
        [btn('Chạy dry-run đầy đủ','search',()=>run('dry-run',opts),{disabled}),
          btn('Tạo dataset chính thức','database',()=>run('build',opts),
            {disabled:disabled||Boolean(problems.length)||Boolean(unresolved)||!applicable||!ready(result?.quality_gate),className:'button primary'}),
          link('Cấu hình replay','settings','#dataset-builder')]));
  }

  ctx.signal.addEventListener('abort',()=>clearTimeout(poll),{once:true});
  load();
}
