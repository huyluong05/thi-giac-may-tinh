import {api} from './api.mjs';
import {route,send,splits,states,errors} from './annotation-studio.mjs';
import {collectionActions,conditionLabel} from './camera-labels.mjs';
import {number,percent} from './helpers.mjs';
import {btn,displayAp50,field,h,heading,kpi,label,link,loading,panel,pill,refreshError,select,shortId,table,tag} from './ui.mjs';

const readinessNames={NOT_READY:'Chưa có dữ liệu',COLLECTING:'Đang thu thập',REVIEW_REQUIRED:'Cần duyệt nhãn',
  AUDIT_FAILED:'Có lỗi phải xử lý',READY_FOR_DATASET_BUILD:'Có thể dựng tập dữ liệu',READY_FOR_TRAINING:'Sẵn sàng huấn luyện'};
const tasks={reviewed_train_target:'Chưa đủ 300 ảnh đã duyệt cho train',independent_train_groups:'Cần tối thiểu 3 nhóm train độc lập',
  independent_validation:'Thiếu validation thực tế độc lập',protected_holdout:'Thiếu holdout đã khóa và kiểm duyệt',
  confirmed_negatives:'Thiếu ảnh nền được xác nhận',class_coverage_needs_replay:'Cần bổ sung hoặc kiểm tra replay đủ 10 lớp',
  baseline_unavailable:'Chưa có checksum model hiện hành',gpu_unavailable_or_in_use:'Chưa xác nhận GPU rảnh',
  source_split_conflicts:'Có nhóm nguồn xuất hiện ở nhiều tập',unassigned_reviewed_samples:'Còn ảnh đã duyệt thuộc phiên chưa gán tập',
  reviewed_image_audit_failed:'Audit ảnh đã duyệt cần xử lý',staged_replay_compatibility_unverified:'Chưa đối chiếu trùng nguồn và mapping với tập replay ở Phase 03'};
const weights={uncertainty:'Bất định',novelty:'Độ mới và đa dạng nguồn',class_weakness:'Lớp yếu',error_severity:'Lỗi đã xác nhận hoặc báo cáo',
  sample_hardness:'Độ khó',dataset_imbalance:'Mất cân bằng lớp'};
const gpuNames={unknown:'Chưa xác định',busy_or_display_in_use:'GPU đang được dùng hoặc chia sẻ với màn hình',
  unavailable:'Không khả dụng',idle_at_check:'Không thấy tiến trình compute lúc kiểm tra'};
const splitOptions=Object.entries(splits);
const bars=(value,max)=>h('progress',{max:Math.max(max,1),value,'aria-label':number(value)+' trên '+number(Math.max(1,max))});

export function learningPage(host,ctx){
  const body=h('div',{class:'page-stack'},loading());
  const refresh=btn('Làm mới','refresh',load);
  host.replaceChildren(heading('Learning Intelligence','Theo dõi nhãn đã xác nhận, lỗi nhận diện và độ sẵn sàng của dữ liệu.',
    [refresh,link('Mở Annotation Studio','scan','#annotation','button primary')]),body);
  let loaded=0;
  async function load(){
    const version=++loaded;
    refresh.disabled=true;
    body.replaceChildren(loading());
    try{
      const [report,sessions,config,diagnostics]=await Promise.all([
        api(route('learning'),{signal:ctx.signal}),api(route('sessions'),{signal:ctx.signal}),api(route('priority-weights'),{signal:ctx.signal}),
        api(route('diagnostics'),{signal:ctx.signal}).catch(()=>null)
      ]);
      if(ctx.signal.aborted||version!==loaded)return;
      render(report,sessions,config,diagnostics);
    }catch(error){if(!ctx.signal.aborted&&version===loaded)body.replaceChildren(refreshError(error,load));}
    finally{if(version===loaded)refresh.disabled=false;}
  }
  function render(data,sessions,config,diagnostics){
    const report=data.benchmark.record;
    const stats=data.states, counts=data.corrections;
    const cards=h('div',{class:'kpi-grid four'},
      kpi('Ảnh camera',number(data.total),'image',number(data.physical_assets)+' tài sản có mã · '+number(data.source_groups)+' nhóm nguồn'),
      kpi('Chờ duyệt',number((stats.pending||0)+(stats.draft||0)),'list',number(stats.draft||0)+' bản nháp'),
      kpi('Đã xác nhận',number((stats.approved||0)+(stats.negative||0)),'check',number(stats.negative||0)+' ảnh nền'),
      kpi('Có thể xuất train',number(data.readiness.eligible.train||0),'database',number(stats.rejected||0)+' ảnh bị từ chối'));
    const metrics=h('div',{class:'actions'},pill(number(counts.ai_boxes||0)+' box AI'),
      pill(number(counts.corrected||0)+' box sửa lớp/vị trí'),pill(number(counts.removed||0)+' box dư'),
      pill(number(counts.added||0)+' vật thể bỏ sót đã bổ sung'),pill(number(data.audit_failures)+' lượt lỗi audit','amber'));
    const maxImages=Math.max(...data.classes.map(item=>item.approved_images),1);
    const totalErrors=item=>Object.values(item.errors).reduce((sum,count)=>sum+count,0);
    const maxErrors=Math.max(...data.classes.map(totalErrors),1);
    const classes=data.classes.map(item=>{
      const issues=Object.entries(item.current_errors).map(([error,count])=>(errors[error]||error)+' '+count).join(' · ');
      return [tag(item.name,item.id),item.ap50==null?'—':h('div',{class:'form-grid'},
        pill(displayAp50(item.ap50,data.target)),bars(item.ap50*100,100)),percent(item.ap50_95),
        item.recall==null?'—':(item.recall*100).toFixed(2)+'%',item.precision==null?'—':(item.precision*100).toFixed(2)+'%',
        item.ground_truth??'—',item.false_positive??'—',item.false_negative??'—',
        h('div',{class:'form-grid'},number(item.approved_images),bars(item.approved_images,maxImages)),
        number(item.physical_assets),number(item.verified_source_groups),issues?h('div',{class:'form-grid'},issues,bars(totalErrors(item),maxErrors)):'—'];
    });
    const need=data.recommendations.map(id=>{
      const item=data.classes.find(value=>value.id===id);
      const areas=Object.keys(item.current_errors).map(value=>errors[value]).join(', ');
      return h('li',{},h('strong',{},label(item.name)),item.ap50==null?' · Có lỗi đã xác minh':
        ' · AP50 '+displayAp50(item.ap50,data.target),' · Ưu tiên '+percent(item.learning_priority),areas?' · '+areas:'',
      item.benchmark_confusions.length?' · Dự đoán nhầm thành '+item.benchmark_confusions.map(pair=>label(pair.with)+' ('+pair.count+')').join(', '):'',
      item.collection_actions.length?' · '+item.collection_actions.map(key=>collectionActions[key]).join('. '):'',
      item.next_conditions.length?' · Chưa có mẫu xác nhận điều kiện '+item.next_conditions.map(key=>conditionLabel[key]||key).join(', '):'',
      ' ',link('Mở Guided','camera','#camera?target='+id));
    });
    const readiness=h('div',{class:'panel-body form-grid'},
      h('div',{class:'actions'},pill(readinessNames[data.readiness.status],data.readiness.status==='AUDIT_FAILED'?'amber':'blue'),
        pill(gpuNames[data.readiness.gpu]||data.readiness.gpu),pill('Baseline '+shortId(data.model_id))),
      h('div',{class:'actions'},...splitOptions.map(([key,name])=>pill(name+' · '+number(data.readiness.eligible[key]||0)+' ảnh / '+
        number(data.readiness.groups_by_split[key]||0)+' nhóm'))),
      h('ul',{},...data.readiness.missing.map(key=>h('li',{},tasks[key]||key))),
      data.source_warnings.location_missing?h('p',{class:'subtle'},number(data.source_warnings.location_missing)+
        ' ảnh chưa khai địa điểm. Nhóm nguồn vẫn được đối chiếu bằng phiên, video, mã tài sản và độ tương đồng ảnh.'):null,
      ...Object.entries(data.readiness.conflicts).map(([id,values])=>h('p',{class:'subtle'},'Nhóm '+shortId(id)+' · '+values.join(', '))));
    const stateGraph=h('div',{class:'learning-bars'},...Object.entries(states).map(([key,text])=>
      h('div',{},h('span',{},text),bars(stats[key]||0,data.total),h('strong',{},number(stats[key]||0)))));
    const dataset=panel('Duyệt nhãn và phân bố dữ liệu',
      'Lỗi được đếm trên mẫu đã duyệt trong kho camera, bao gồm mẫu ưu tiên Active Learning.',
      h('div',{class:'panel-body form-grid'},stateGraph,metrics,
        table(['Lớp','AP50','AP50–95','Recall','Precision','GT','FP','FN','Ảnh đã duyệt','Tài sản','Nguồn train','Lỗi đã xác minh'],classes,'Kết quả theo 10 lớp')));
    const goal=data.research_target;
    const research=panel('Mục tiêu nghiên cứu AP50 ≥ 98%','Xác nhận từng lớp theo báo cáo holdout đã kiểm chứng của model hiện hành.',
      h('div',{class:'panel-body form-grid'},h('div',{class:'actions'},pill(goal.confirmed_classes+' / 10 lớp xác nhận đạt'),
        pill(goal.below_target_classes+' lớp dưới mốc'),pill(goal.insufficient_classes+' lớp thiếu xác nhận','amber')),
      table(['Lớp','AP50 hiện tại','Khoảng cách theo benchmark hiện tại','AP50 holdout','Tốt nhất cùng holdout','GT / nguồn holdout','Trạng thái'],
        data.classes.map(item=>[tag(item.name,item.id),displayAp50(item.ap50,data.target),percent(item.ap50_gap),
          displayAp50(item.confirmation?.ap50,data.target),displayAp50(item.confirmation?.best_same_holdout_ap50,data.target),
          item.confirmation?item.confirmation.objects+' / '+item.confirmation.groups:'—',
          item.meets_target==null?'Thiếu xác nhận':item.meets_target?'Đạt':'Dưới mốc']))));
    const benchmarks=panel('Mốc đánh giá và lớp cần thu thập',
      report?'Model chính '+shortId(data.model_id)+' · '+report.source+' · '+report.split:
        'Chưa có đánh giá per-class khớp checksum model chính.',
      h('div',{class:'panel-body form-grid'},
        report&&data.benchmark.minimum_ap50!=null?pill('AP50 thấp nhất '+displayAp50(data.benchmark.minimum_ap50,data.target)):null,
        need.length?h('ul',{},...need):h('p',{class:'subtle'},'Chưa đủ đánh giá hoặc lỗi đã xác minh để xếp lớp ưu tiên.'),
        h('p',{class:'subtle'},'Cơ chế xếp hạng dành 1 trong '+data.adaptive_ranking.routine_slot_every+' vị trí cho ảnh thường khi có ứng viên.'),
        data.benchmark.candidates.length?h('details',{},h('summary',{},'Báo cáo candidate riêng'),
          h('ul',{},...data.benchmark.candidates.map(item=>h('li',{},shortId(item.model_id)+' · '+item.split+' · '+item.source)))):null));
    const hasConfusion=data.verified_confusion.some(row=>row.some(Boolean));
    const matrix=hasConfusion?panel('Nhầm lớp đã xác minh','Hàng là dự đoán, cột là nhãn đúng trên các mẫu camera đã duyệt.',
      table(['Dự đoán',...data.classes.map(item=>label(item.name))],
        data.verified_confusion.map((row,index)=>[label(data.classes[index].name),...row.map(number)]),'Nhầm lớp camera đã xác minh')):
      panel('Nhầm lớp đã xác minh',null,h('p',{class:'panel-body subtle'},'Chưa có lượt nhầm lớp đã xác minh của model hiện hành trong kho camera.'));
    const diagnosticNames={true_positive:'TP',false_positive:'FP',false_negative:'FN',wrong_class:'Nhầm lớp',
      localization_error:'Sai vị trí',duplicate_detection:'Box trùng',small_object_error:'Bỏ sót vật nhỏ',
      occlusion_error:'Bỏ sót vật bị che',background_confusion:'Nhầm ảnh nền'};
    const diagnosis=diagnostics?panel('Lỗi trên ảnh train đã duyệt',
      'Ngưỡng lọc dự đoán lưu '+diagnostics.confidence+' · IoU '+diagnostics.iou+' · Model '+shortId(diagnostics.model_id),
      h('div',{class:'panel-body form-grid'},
        diagnostics.images?h('div',{class:'actions'},pill(number(diagnostics.images)+' ảnh có dự đoán đối chiếu'),
          ...Object.entries(diagnosticNames).map(([key,name])=>pill(name+' '+number(diagnostics.counts[key]||0)))):
          h('p',{class:'subtle'},'Chưa có ảnh train đã duyệt kèm dự đoán của model hiện hành.'),
        diagnostics.sessions.length?table(['Phiên','Ảnh','TP','FP','FN'],diagnostics.sessions.map(item=>[
          link(item.name,'scan','#annotation?session='+item.session_id),number(item.images),
          number(item.counts.true_positive||0),number(item.counts.false_positive||0),number(item.counts.false_negative||0)])):null,
        diagnostics.images?table(['Nhóm đối tượng','GT','Khớp','Recall trên hàng duyệt'],Object.entries(diagnostics.cohorts||{}).map(([name,row])=>[
          ({small:'Nhỏ ≤ 1%',medium:'Vừa > 1% đến 10%',large:'Lớn > 10%',occluded:'Bị che đã đánh dấu',near_edge:'Sát mép'})[name],
          row.ground_truth,row.matched,percent(row.recall)])):null,
        diagnostics.hard_example_count?h('details',{},h('summary',{},'Hard Example Bank · '+number(diagnostics.hard_example_count)),
          h('ul',{},diagnostics.hard_examples.map(item=>h('li',{},link(shortId(item.sample_id),'scan','#annotation?sample='+item.sample_id),
            ' rev '+item.revision+' · FP '+item.counts.false_positive+' · FN '+item.counts.false_negative,
            ' ',h('a',{href:item.history_url,target:'_blank',rel:'noopener'},'Lịch sử nhãn'))))):null)):null;
    body.replaceChildren(cards,dataset,benchmarks,research,diagnosis,matrix,panel('Sẵn sàng chuẩn bị dữ liệu',null,readiness),
      h('div',{class:'learning-tools'},sessionTools(sessions),exportTools(),weightTools(config)));
  }
  function sessionTools(sessions){
    const status=h('p',{role:'status'});
    const picker=select([['','Chọn phiên camera'],...sessions.map(item=>[item.id,item.name+(item.split?' · '+splits[item.split]:'')])]);
    const split=select(splitOptions);
    const location=h('input',{type:'text',maxlength:100,placeholder:'Ví dụ phòng A, khu vực B'});
    const amount=h('input',{type:'number',min:1,max:8,value:4});
    const confidence=h('input',{type:'number',min:0,max:100,value:25});
    const compare=h('input',{type:'checkbox'});
    const assign=btn('Gán và khóa tập','check',()=>operate(async()=>{
      if(!window.confirm('Khóa nhóm dữ liệu của phiên vào tập đã chọn?'))return;
      const value=await send('sessions/'+picker.value+'/policy',{split:split.value,location:location.value});
      status.textContent='Đã khóa '+value.name+' vào '+splits[value.split]+'.';
      const session=sessions.find(item=>item.id===value.id);
      Object.assign(session,value);picker.selectedOptions[0].textContent=value.name+' · '+splits[value.split];
    }));
    const predict=btn('Tạo nhãn gợi ý CPU','activity',()=>operate(async()=>{
      if(!amount.reportValidity()||!confidence.reportValidity())return;
      const result=await send('suggestions',{session_id:picker.value,limit:amount.valueAsNumber,confidence:confidence.valueAsNumber/100,
        compare_new_model:compare.checked},120000);
      status.textContent=number(result.processed)+' ảnh xử lý · '+number(result.boxes)+' box chưa xác minh · '+number(result.skipped)+' ảnh bỏ qua.';
    }));
    const actions=h('div',{class:'actions'},assign,predict);
    let busy=false;
    function update(){
      const current=sessions.find(item=>item.id===picker.value);
      assign.disabled=busy||!current||Boolean(current.split);
      predict.disabled=busy||!current;
      if(current?.split)split.value=current.split;
      split.disabled=location.disabled=busy||!current||Boolean(current.split);
    }
    picker.addEventListener('change',()=>{status.textContent='';location.value=sessions.find(item=>item.id===picker.value)?.location||'';update();});
    async function operate(run){
      if(!picker.value||busy)return;
      busy=true;picker.disabled=true;status.textContent='Đang xử lý…';update();
      try{await run();}catch(error){status.textContent=error.message;}
      finally{busy=false;picker.disabled=false;if(status.textContent==='Đang xử lý…')status.textContent='';update();}
    }
    update();
    return panel('Phiên thu thập','Tạo gợi ý theo lô nhỏ. Người duyệt xác nhận nhãn trong Annotation Studio.',
      h('div',{class:'panel-body form-grid'},field('Phiên camera',picker),field('Tập dữ liệu',split),field('Địa điểm',location),
        field('Ảnh mỗi lô',amount),field('Tin cậy tối thiểu (%)',confidence),
        h('label',{class:'check'},compare,'So với model mới khi checksum thay đổi'),actions,status));
  }
  function exportTools(){
    const split=select(splitOptions);
    const status=h('div',{role:'status'});
    const download=btn('Tạo ZIP YOLO','download',async()=>{
      if(split.value==='holdout'&&!window.confirm('Xuất riêng final holdout để đánh giá độc lập?'))return;
      download.disabled=true;split.disabled=true;status.textContent='Đang kiểm tra và đóng gói ảnh gốc…';
      try{
        const data=await send('exports',{split:split.value},120000);
        const url=/^\/api\/v1\/annotations\/exports\/[a-f0-9]{32}$/.test(data.download_url)?data.download_url:null;
        status.replaceChildren(h('p',{},number(data.images)+' ảnh · '+number(data.boxes)+' box · '+number(data.negatives)+' ảnh nền'),
          url?h('a',{href:url,class:'button primary',download:''},'Tải ZIP đã xác minh'):null);
      }catch(error){status.textContent=error.message;}
      finally{download.disabled=false;split.disabled=false;}
    });
    return panel('Xuất dữ liệu YOLO','Mỗi gói chỉ chứa một tập, byte ảnh gốc, nhãn đã xác nhận và manifest nguồn.',
      h('div',{class:'panel-body form-grid'},field('Tập cần xuất',split),download,status));
  }
  function weightTools(config){
    const entries=Object.entries(weights).map(([key,name])=>[key,field(name,h('input',{type:'number',min:0,max:1,step:.01,value:config[key],required:true}))]);
    const status=h('p',{role:'status'});
    const save=btn('Lưu trọng số','check',async()=>{
      const values=entries.map(([key,control])=>[key,control.querySelector('input')]);
      if(!values.every(([,input])=>input.reportValidity()))return;
      save.disabled=true;
      try{await send('priority-weights',Object.fromEntries(values.map(([key,input])=>[key,input.valueAsNumber])));
        status.textContent='Đã lưu trọng số cho hàng đợi.';}
      catch(error){status.textContent=error.message;}finally{save.disabled=false;}
    });
    return panel('Trọng số Active Learning','Chuẩn hóa lại theo các thành phần có dữ liệu thực tế.',
      h('div',{class:'panel-body form-grid'},...entries.map(([,control])=>control),save,status));
  }
  load();
}
