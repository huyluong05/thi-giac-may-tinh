import {api,endpoint} from './api.mjs';
import {number,percent} from './helpers.mjs';
import {sessionPanel} from './learning-session.mjs';
import {btn,field,h,heading,kpi,label,link,loading,panel,pill,placeholder,refreshError,select,shortId,table} from './ui.mjs';

const path=suffix=>endpoint('continual-learning/'+suffix);
const resourceReasons={gpu_unavailable:'GPU chưa rảnh hoặc chưa xác định',vram_below_policy:'Thiếu VRAM trống',
  external_training:'Có tiến trình huấn luyện khác',inference_on_gpu:'Backend nhận diện đang dùng GPU',
  ram_below_policy:'Thiếu RAM trống',disk_below_policy:'Ổ đĩa trống dưới ngưỡng',cpu_above_policy:'CPU vượt ngưỡng hoặc chưa có số đo'};
const stateNames={DISABLED:'Đang tắt',PAUSED:'Đã tạm dừng',WAITING_FOR_DATA:'Chờ dữ liệu',WAITING_FOR_REVIEW:'Chờ duyệt nhãn',
  OBSERVING:'Chỉ quan sát',EMERGENCY_STOP:'Đã dừng khẩn cấp',WAITING_FOR_AUTHORIZATION:'Chờ cấp phép phiên',
  WAITING_FOR_VALIDATION:'Chờ validation',WAITING_FOR_HOLDOUT:'Chờ holdout',DATASET_BUILDING:'Đang chuẩn bị dataset',
  DATASET_AUDITING:'Đang audit dataset',DATASET_REJECTED:'Dataset bị chặn',WAITING_FOR_GPU:'Chờ GPU hoặc tài nguyên',
  READY_FOR_TRAINING:'Sẵn sàng train',TRAINING:'Đang huấn luyện',EVALUATING:'Đang đánh giá',QUALITY_GATE_CHECKING:'Kiểm tra quality gate',
  PROMOTING:'Đang phát hành',RELOADING:'Đang nạp model',COMPLETED:'Đã hoàn tất',PROMOTION_REJECTED:'Từ chối phát hành',
  FAILED:'Thất bại',ROLLING_BACK:'Đang khôi phục',ROLLED_BACK:'Đã khôi phục',CANCELLED:'Đã hủy'};
const reasons={auto_learning_off:'Auto Learning đang tắt',paused_by_operator:'Đã tạm dừng các bước mới',
  authorization_missing:'Chưa có phiên tự học được cấp phép',authorization_expired:'Phiên tự học đã hết hạn',
  session_checking_readiness:'Đang kiểm tra tài nguyên và dữ liệu của phiên mới',
  stopped_by_admin:'Admin đã kết thúc phiên',paused_by_admin:'Admin đã tạm dừng phiên',
  session_round_budget:'Đã hết ngân sách số vòng hoặc thử nghiệm',session_time_budget:'Thời gian còn lại không đủ cho một epoch',
  session_gpu_budget_exhausted:'Đã hết ngân sách GPU của phiên',session_storage_budget:'Đã hết ngân sách lưu trữ của phiên',
  emergency_stop:'Các tác vụ tự học đang bị khóa',observation_only:'Hệ thống đang ở chế độ chỉ quan sát',
  runtime_permission_revoked:'Quyền của tác vụ đã thay đổi',learning_action_disabled:'Chính sách đang chặn tác vụ',
  outside_learning_schedule:'Đang ngoài khung giờ tự học',daily_gpu_budget_exhausted:'Đã hết ngân sách GPU trong ngày',
  weekly_round_budget:'Đã dùng hết số vòng được phép trong 7 ngày',
  training_consent_withdrawn:'Đã thu hồi quyền dùng ảnh của vòng học',
  approved_camera_train_target:'Thiếu ảnh camera train đã duyệt',collection_goals_train:'Train thiếu ảnh hoặc nguồn theo lớp',
  collection_goals_real_validation:'Validation chưa đủ ảnh hoặc nguồn theo lớp',collection_goals_final_holdout:'Holdout chưa đủ ảnh hoặc nguồn theo lớp',
  confirmed_training_negatives:'Chưa có ảnh nền đã xác nhận trong train',independent_validation_class_coverage:'Validation chưa phủ 10 lớp',
  holdout_class_coverage:'Holdout chưa phủ 10 lớp',real_validation_benchmark_diversity:'Validation thiếu ground truth hoặc nhóm nguồn',
  final_holdout_benchmark_diversity:'Holdout thiếu ground truth hoặc nhóm nguồn',independent_training_groups:'Thiếu nhóm ảnh train độc lập',
  new_reviewed_images:'Chưa đạt ngưỡng ảnh mới đã duyệt',gpu_vram_ram_or_disk:'Vượt giới hạn tài nguyên khả dụng',
  registered_dataset_unavailable:'Nguồn dataset trên máy chưa sẵn sàng',automatic_promotion_off_holdout_preserved:'Chờ bật phát hành để mở holdout',
  final_holdout_already_used:'Holdout đã được dùng cho một candidate khác',phase03_builder_requested:'Đã gửi yêu cầu dựng snapshot',
  previous_holdout_source_reused:'Một nguồn holdout đã mở đang xuất hiện trong train hoặc tập chọn candidate',
  adaptive_new_sources_required:'Cần nhóm nguồn mới sau regression mạnh hoặc hai vòng liên tiếp dưới mức tăng validation',
  snapshot_readiness:'Snapshot chưa đủ điều kiện cho vòng học',
  phase03_builder_is_verifying_bytes:'Đang xác minh ảnh, nhãn và giao nguồn',candidate_promoted:'Candidate đã qua gate và đang phục vụ',
  baseline_invalid:'Model chính hoặc registry không hợp lệ',verified_candidate_and_holdout:'Candidate và holdout đã qua gate',
  verified_snapshot_and_gpu:'Snapshot và GPU đã được xác minh',activate_verified_handle:'Đang chuyển sang model đã kiểm tra',
  fit:'Fine-tuning từ model chính',evaluate:'Đo hai model trên cùng benchmark',confirm:'Kiểm định trên final holdout',
  cancelled_by_operator:'Đã hủy vòng học',selection_gate_failed:'Candidate chưa qua kiểm tra validation hoặc hồi quy',
  confirmation_gate_failed:'Candidate chưa qua final holdout',stable_model_restored:'Đã khôi phục model ổn định'};
const showReason=key=>reasons[key]||key||'—';
const blockerActions={
  adaptive_new_sources_required:['Thu từ nhóm độc lập mới','coverage'],
  confirmed_training_negatives:['Xác nhận ảnh nền','background'],
  new_reviewed_images:['Duyệt ảnh camera','review'],
  approved_camera_train_target:['Thu thêm ảnh train','coverage'],
  independent_training_groups:['Xem độ phủ nguồn','coverage'],
  collection_goals_train:['Xem lớp thiếu ảnh train','coverage'],
  collection_goals_real_validation:['Xem lớp thiếu validation','coverage'],
  collection_goals_final_holdout:['Xem lớp thiếu holdout','coverage'],
  independent_validation_class_coverage:['Xem lớp thiếu validation','coverage'],
  holdout_class_coverage:['Xem lớp thiếu holdout','coverage'],
  real_validation_benchmark_diversity:['Xem số box và nguồn còn thiếu','coverage'],
  final_holdout_benchmark_diversity:['Xem số box và nguồn còn thiếu','coverage'],
  final_holdout_already_used:['Thu holdout độc lập mới','coverage'],
  previous_holdout_source_reused:['Kiểm tra nguồn và hàng duyệt','audit'],
  passed_dataset_audit:['Mở kết quả audit','audit'],
  leakage_detected:['Mở nhóm giao tập','audit'],
  dataset_rejected:['Mở kết quả audit','audit']
};
const date=value=>value?new Date(value).toLocaleString('vi-VN'):'—';
const ms=value=>Number.isFinite(value)?number(value)+' ms':'—';
const minutes=value=>Number.isFinite(value)?number(Math.round(value/60))+' phút':'—';
const pp=value=>Number.isFinite(value)?(value>0?'+':'')+value.toFixed(2)+' đpt':'—';
const adaptationLabels={initial_or_insufficient_paired_evidence:'Giữ cấu hình ban đầu trong khi chờ bằng chứng ghép cặp',
  keep_parameters_after_validation_review:'Giữ cấu hình sau khi rà kết quả validation',
  observed_historical_regression:'Ưu tiên replay theo lớp hoặc nguồn đã suy giảm',
  bounded_lr_trial_already_used:'Đã dùng lượt thử learning rate cho checkpoint này. Cần thêm nguồn mới để kiểm tra giả thuyết dữ liệu.',
  two_rounds_below_validation_gain:'Đề xuất giảm learning rate 25% khi đủ nguồn mới'};
const decisionCopy={...adaptationLabels,
  validation_class_gap:'Ưu tiên các lớp có điểm thấp trên tập đánh giá.',
  uniform_replay_until_evidence:'Giữ dữ liệu cũ phân bố theo lớp trong lúc tích lũy thêm kết quả.',
  experiment_already_attempted:'Đang chờ dữ liệu hoặc cấu hình khác vì kế hoạch này đã từng chạy.',
  source_authorization_changed:'Quyền sử dụng nguồn đã thay đổi. Vòng liên quan được dừng.',
};
const sourceState={available:'Sẵn sàng để kiểm tra',empty:'Chưa có ảnh đủ điều kiện',rejected:'Đã cách ly nguồn'};
const autonomyModes={FULLY_AUTONOMOUS:'Tự chủ hoàn toàn',SUPERVISED_AUTONOMY:'Tự chủ có giám sát',
  OBSERVATION_ONLY:'Chỉ quan sát',PAUSED:'Tạm dừng',EMERGENCY_STOP:'Dừng khẩn cấp'};

const activityCopy={
  PENDING:'Đã chọn ảnh đóng góp để kiểm tra',
  AUTO_ACCEPTED_PSEUDO_LABEL:'Đã chọn nhãn tự sinh đủ điều kiện bổ sung vào tập huấn luyện',
  QUARANTINED_SAMPLE:'Đã cách ly ảnh chưa đủ bằng chứng',
  REVOKED:'Đã thu hồi quyền sử dụng ảnh',
  EXPIRED:'Đã hết hạn lưu ảnh trong hàng chọn',
};
const sampleReasons={
  independent_teacher_missing:'Thiếu checkpoint đối chứng đã hiệu chuẩn',
  matched_independent_teacher:'Hai checkpoint đồng thuận và đạt ngưỡng đã hiệu chuẩn',
  selected:'Chờ đối chiếu dự đoán',
  matched_calibrated_views:'Các vùng nhận diện khớp qua hai góc xử lý và đạt ngưỡng theo lớp',
  independent_calibration_missing:'Thiếu dữ liệu hiệu chỉnh độc lập cho lớp được nhận diện',
  unconfirmed_background:'Chưa thể xác nhận đây là ảnh nền',
  possible_missed_object:'Hai lần nhận diện đưa ra số lượng khác nhau',
  prediction_disagreement:'Loại tài sản, vùng nhận diện hoặc điểm tin cậy chưa nhất quán',
  box_too_small_for_pseudo_label:'Vùng nhận diện quá nhỏ để tự gán nhãn an toàn',
  invalid_prediction:'Dữ liệu phát hiện chưa hợp lệ',
  consent_revoked:'Người dùng đã tắt đóng góp',
  retention_elapsed:'Đã hết thời gian lưu 30 ngày',
};

export function autonomousPage(host,ctx){
  let timer,busy=false,loadRevision=0;
  const body=h('div',{class:'page-stack'},loading());
  const status=h('p',{role:'status',class:'builder-status'});
  const sessions=sessionPanel(ctx.signal,()=>load(true));
  host.replaceChildren(heading('Trung tâm AI tự chủ','Theo dõi công việc AI đang làm, điều kiện còn thiếu và các lần thay đổi model.',
    [link('Công cụ nâng cao','settings','#continual-learning')]),status,h('div',{class:'page-stack'},sessions.root,body));
  async function send(action,extra={},revision){
    if(busy)return;
    const confirmation=action==='emergency_pause'?'Khóa tự học và yêu cầu dừng vòng đang do Asset Studio quản lý?':
      action==='recover_emergency'?'Mở khóa điều khiển và giữ AI ở chế độ tạm dừng?':
      action==='approve_promotion'?'Cho phép kiểm định cuối và phát hành ứng viên này nếu vượt kiểm định?':null;
    if(confirmation&&!window.confirm(confirmation))return;
    busy=true;status.textContent='Đang cập nhật…';
    try{
      const headers={'Content-Type':'application/json'};
      if(revision!==undefined)headers['X-Asset-Policy-Revision']=String(revision);
      await api(path(action==='policy'?'policy':'commands'),{method:'POST',headers,
        body:JSON.stringify(action==='policy'?extra:{action,...extra}),signal:ctx.signal});
      status.textContent='Đã lưu lựa chọn vận hành.';
    }catch(error){if(!ctx.signal.aborted)status.textContent=error.message;}
    finally{busy=false;if(!ctx.signal.aborted)load(true);}
  }
  async function load(force=false){
    clearTimeout(timer);
    const revision=++loadRevision;
    try{
      const data=await api(path('status'),{signal:ctx.signal,timeoutMs:60000});
      if(!ctx.signal.aborted&&revision===loadRevision){
        sessions.update(data);
        if(!busy&&(force||!body.querySelector('form:focus-within')))render(data);
        timer=setTimeout(load,data.active||data.learning_sessions?.current?.state==='ACTIVE'?8000:20000);
      }
    }catch(error){
      if(!ctx.signal.aborted&&revision===loadRevision)body.replaceChildren(refreshError(error,load));
    }
  }
  function render(data){
    const {state,policy,readiness,passive,decision,control,agents,resources}=data;
    const mode=control?.mode||'OBSERVATION_ONLY';
    const stopped=mode==='EMERGENCY_STOP';
    const choices=select(Object.entries(autonomyModes).filter(([key])=>key!=='EMERGENCY_STOP'||stopped),
      {disabled:stopped||!data.managed,'aria-label':'Chế độ tự chủ'},mode);
    const permissions=[
      ['acquisition_enabled','Cho phép dùng nguồn công khai'],['external_discovery','Tìm kiếm nguồn'],
      ['external_download','Tải ảnh'],['user_learning','Học từ ảnh người dùng'],['camera_learning','Học từ camera và video'],
      ['collect_outside_sessions','Giữ ảnh có đồng ý đóng góp ngoài phiên để duyệt sau'],
      ['automatic_labeling','Tự gán nhãn'],['dataset_building','Tự dựng dataset'],['automatic_training','Tự huấn luyện'],
      ['experiments_enabled','Tự lập vòng thử nghiệm'],['evaluation_enabled','Tự đánh giá'],
      ['publication_enabled','Cho phép phát hành khi đạt kiểm định'],['auto_promote','Tự phát hành trong chế độ tự chủ hoàn toàn'],
    ].map(([key,name])=>({key,name,input:h('input',{type:'checkbox',checked:policy[key],disabled:stopped||!data.managed})}));
    const budgets=[
      ['daily_gpu_hours','GPU mỗi ngày (giờ)',.1,24,.1],['min_free_disk_mib','Ổ đĩa trống tối thiểu (MiB)',1024,1048576,1],
      ['min_ram_mib','RAM trống tối thiểu (MiB)',1024,1048576,1],['cpu_idle_below','Ngưỡng CPU để khởi chạy (%)',5,100,1],
      ['source_cache_mib','Giới hạn kho ảnh tải (MiB)',16,2048,1],['source_image_limit','Ảnh tối đa mỗi nguồn/lượt',1,20,1],
      ['daily_user_samples','Ảnh tối đa mỗi tài khoản/ngày',1,20,1],['acquisition_budget_mib','Ngân sách tải mỗi lượt (MiB)',8,128,1],
    ].map(([key,name,min,max,step])=>({key,name,input:h('input',{type:'number',min,max,step,value:policy[key]??'',
      required:!['daily_gpu_hours','cpu_idle_below'].includes(key),disabled:stopped||!data.managed})}));
    const clockText=value=>Number.isInteger(value)?String(Math.floor(value/60)).padStart(2,'0')+':'+String(value%60).padStart(2,'0'):'';
    const minutesOf=input=>input.value?input.value.split(':').reduce((hours,part)=>hours*60+Number(part),0):null;
    const start=h('input',{type:'time',value:clockText(policy.schedule_start_minute),disabled:stopped||!data.managed});
    const end=h('input',{type:'time',value:clockText(policy.schedule_end_minute),disabled:stopped||!data.managed});
    const expanded=body.querySelector('[data-autonomy-policy]')?.open;
    const form=h('form',{class:'form-grid',onsubmit:event=>{
      event.preventDefault();
      const entries=[...permissions.map(({key,input})=>[key,input.checked]),
        ...budgets.map(({key,input})=>[key,input.value===''?null:input.valueAsNumber])];
      send('policy',{...policy,...Object.fromEntries(entries),schedule_start_minute:minutesOf(start),
        schedule_end_minute:minutesOf(end)},control?.revision);
    }},h('div',{class:'builder-inputs'},permissions.map(({name,input})=>h('label',{class:'check'},input,name))),
      h('div',{class:'builder-inputs'},budgets.map(({name,input})=>field(name,input))),
      h('div',{class:'builder-inputs'},field('Bắt đầu theo múi giờ cấu hình',start),field('Kết thúc theo múi giờ cấu hình',end)),
      h('p',{class:'subtle'},'Để trống cả hai mốc nếu cho phép chạy mọi giờ. Ngưỡng CPU dùng khi lập lịch.'),
      h('button',{type:'submit',class:'button',disabled:stopped||!data.managed},'Lưu quyền và ngân sách'));
    const settings=h('details',{'data-autonomy-policy':true},h('summary',{},'Quyền, ngân sách và lịch học'),form);
    settings.open=expanded||false;
    const samples=passive?.states||{};
    const current=stateNames[state.status]||'Đang kiểm tra';
    const blockers=[...new Set([...(state.missing||[]),...(readiness?.blockers||[])])];
    const recent=(passive?.events||[]).map(item=>({stamp:(item.decided||item.selected)*1000,
      title:activityCopy[item.state],copy:sampleReasons[item.reason]}));
    for(const round of data.rounds){
      for(const event of round.events||[])recent.push({stamp:Date.parse(event.started_at),title:stateNames[event.status],
        copy:reasons[event.reason]||'Vòng '+shortId(round.id)});
    }
    const rows=recent.filter(item=>item.title&&Number.isFinite(item.stamp)).sort((a,b)=>b.stamp-a.stamp).slice(0,12);
    const latest=data.releases.find(item=>item.action==='promotion');
    const currentMetrics=ctx.model?.evaluation;
    const gpu=resources?.gpu;
    const resourceText=(value,divisor=1)=>Number.isFinite(value)?number(Math.round(value/divisor))+' MiB':'Chưa đo';
    const capacity=h('p',{class:'subtle'},'CPU '+(Number.isFinite(resources?.cpu_utilization)?number(resources.cpu_utilization)+'%':'chưa đo')+
      ' · RAM trống '+resourceText(resources?.ram_available_bytes,1048576)+' · VRAM trống '+resourceText(gpu?.free_mib)+
      ' · Ổ đĩa trống '+resourceText(resources?.disk_free_bytes,1048576));
    const work=agents?[
      ['Điều phối',current],
      ['Thu thập',agents.collection.permitted?'Được phép':'Đang khóa quyền'],
      ['Gán nhãn tự động',number(agents.auto_label.accepted)+' đã chấp nhận · '+number(agents.auto_label.quarantined)+' cách ly · '+
        (agents.auto_label.teachers.length?number(agents.auto_label.teachers.length)+' checkpoint đối chứng khả dụng':'Chờ checkpoint đối chứng')],
      ['Chọn mẫu',agents.selection.eligible==null?'Chưa tính':number(agents.selection.eligible)+' mẫu đủ điều kiện xét'],
      ['Huấn luyện',agents.training.running?('Đang chạy'+(data.active?.progress?.epoch?
        ' · epoch '+number(data.active.progress.epoch)+' / '+number(data.active.progress.maximum):'')):
        agents.training.resource_ready?'Đang nghỉ':'Chờ tài nguyên'],
      ['Đánh giá',agents.evaluation.running?'Đang chạy':'Đang nghỉ'],
      ['Phát hành',agents.deployment.running?'Đang chạy':agents.deployment.permitted?'Được phép khi đạt cổng chất lượng':'Đang khóa quyền'],
    ]:null;
    body.replaceChildren(
      h('div',{class:'portal-grid four'},
        kpi('AI đang làm gì',current,'activity',reasons[state.reason]||'Kiểm tra trạng thái vòng học'),
        kpi('Model đang phục vụ',shortId(ctx.model?.model_id),'scan',currentMetrics?'mAP50 '+percent(currentMetrics.value):'Chưa có điểm test khớp model','cyan'),
        kpi('Đã chọn để kiểm tra',number(passive?.selected??0),'image',number(samples.AUTO_ACCEPTED_PSEUDO_LABEL||0)+' mẫu nhãn tự sinh đủ điều kiện','mint'),
        kpi('Vòng đã huấn luyện',number(data.totals?.trained??0),'history',number(samples.QUARANTINED_SAMPLE||0)+' mẫu đang cách ly','amber')),
      ...(work?[panel('Tác vụ và tài nguyên',null,h('div',{class:'panel-body form-grid'},capacity,
        resources?.blockers?.length?h('p',{class:'subtle'},resources.blockers.map(key=>resourceReasons[key]||key).join(' · ')):null,
        table(['Tác vụ','Trạng thái'],work,'Trạng thái tác vụ')))]:[]),
      panel('Điều khiển','Chế độ hiện tại · '+autonomyModes[mode],h('div',{class:'panel-body form-grid'},
        field('Chế độ tự chủ',choices),
        h('div',{class:'actions'},
          stopped?btn('Mở khóa điều khiển','play',()=>send('recover_emergency'),{disabled:!data.managed}):
            btn('Áp dụng chế độ','play',()=>send('set_mode',{mode:choices.value}),{className:'button primary',disabled:!data.managed}),
          btn('Tạm dừng','pause',()=>send('set_mode',{mode:'PAUSED'}),{disabled:!data.managed||stopped||mode==='PAUSED'}),
          btn('Dừng khẩn cấp','close',()=>send('emergency_pause'),{disabled:!data.managed||stopped}),
          data.commands?.approve_promotion?btn('Xác nhận ứng viên','check',()=>send('approve_promotion'),{disabled:!data.managed}):null,
          link('Xem lịch sử học','history','#learning-history')),
        h('p',{class:'subtle'},'Đã dùng '+number(control?.gpu_hours_used_today??0)+' giờ GPU do hệ thống quản lý trong ngày.'),
        settings,
        data.managed?null:h('p',{class:'subtle'},'Phiên máy chủ này chỉ quan sát trạng thái.'))),
      h('div',{class:'portal-grid two'},
        panel('Điều kiện đang chờ',null,h('div',{class:'panel-body form-grid'},
          blockers.length?h('ul',{},blockers.map(key=>h('li',{},reasons[key]||'Xem điều kiện trong công cụ nâng cao'))):
            h('p',{},'Chưa ghi nhận điều kiện chặn từ lần kiểm tra gần nhất.'),
          h('p',{class:'subtle'},'AI kiểm tra lại các nguồn được phép và tự tiếp tục khi đủ dữ liệu đã xác minh.'),
          link('Xem dữ liệu và tập đánh giá','database','#data-completion'),
          link('Nguồn kiến thức','database','#knowledge'))),
        panel('Lịch sử phiên bản',null,h('div',{class:'panel-body form-grid'},
          h('p',{},'Đã phát hành '+number(data.totals?.promotions??0)+' lần.'),
          h('p',{},'Đã khôi phục '+number(data.totals?.rollbacks??0)+' lần.'),
          latest?h('p',{},'Lần phát hành gần nhất '+date(latest.time)):h('p',{},'Chưa có lần phát hành tự động.'),
          link('Xem các phiên bản','layers','#registry')))),
      h('div',{class:'portal-grid two'},
        panel('Kế hoạch cải thiện',null,h('div',{class:'panel-body form-grid'},
          h('p',{},decisionCopy[decision?.diagnosis?.reason]||'Đang chờ kết quả đánh giá phù hợp.'),
          decision?.diagnosis?.weak_classes?.length?h('ul',{},decision.diagnosis.weak_classes.map(row=>
            h('li',{},label(row.name)+' · AP50 '+percent(row.map50)))):null,
          decision?.last_plan?.at?h('small',{},'Quyết định gần nhất '+date(decision.last_plan.at)):null,
          decision?.history?.length?h('details',{},h('summary',{},'Nhật ký quyết định tự động'),
            h('ul',{},decision.history.slice(0,10).map(item=>h('li',{},date(item.at)+' · '+
              (stateNames[item.state]||item.state)+' · '+number(item.new_verified)+' ảnh mới đã xác minh')))):null)),
        panel('Nguồn được phép',null,h('div',{class:'panel-body form-grid'},
          decision?.sources?.length?h('ul',{},decision.sources.map(source=>
            h('li',{},source.id+' · '+sourceState[source.status]+' · '+number(source.images)+' ảnh'))):
            h('p',{},'Chưa có gói dữ liệu được cấp phép trong danh mục. AI tiếp tục theo dõi ảnh đóng góp và các nguồn hiện có.'),
          readiness?.opened_holdouts_excluded?h('small',{},number(readiness.opened_holdouts_excluded)+' ảnh kiểm định đã dùng được giữ ngoài vòng mới.'):null))),
      panel('Hoạt động gần đây',null,rows.length?h('div',{class:'portal-list'},rows.map(row=>h('article',{},
        h('span',{},h('strong',{},row.title),h('small',{},row.copy||'')),h('small',{},date(row.stamp))))):
        placeholder('Chưa có hoạt động tự học đã ghi','Hoạt động xuất hiện khi hệ thống chọn ảnh hoặc bắt đầu một vòng học.')));
  }
  ctx.signal.addEventListener('abort',()=>clearTimeout(timer),{once:true});
  load();
}

async function readSummary(host,ctx,title,description,render){
  const body=h('div',{class:'page-stack'},loading());
  host.replaceChildren(heading(title,description,[link('Trung tâm AI tự chủ','back','#autonomous')]),body);
  async function load(){
    body.replaceChildren(loading());
    try{
      const data=await api(path('status'),{signal:ctx.signal,timeoutMs:60000});
      if(!ctx.signal.aborted)body.replaceChildren(...render(data));
    }catch(error){
      if(!ctx.signal.aborted)body.replaceChildren(refreshError(error,load));
    }
  }
  await load();
}

export function learningHistoryPage(host,ctx){
  readSummary(host,ctx,'Lịch sử học hỏi','Kết quả từng vòng và lý do AI chọn hướng tiếp theo.',data=>[
    panel('Vòng học đã ghi',null,data.rounds.length?table(
      ['Bắt đầu','Vòng học','Phương án','Thay đổi mAP50 thực địa','Kết quả','Thời gian'],
      data.rounds.map(round=>{
        const gain=round.selection_gate?.benchmarks?.real_validation?.mAP50_gain;
        return [date(round.created_at),shortId(round.id),
          decisionCopy[round.research?.reason]||'Vòng theo chính sách đã lưu',pp(Number.isFinite(gain)?gain*100:null),
          stateNames[round.state]||'Đang theo dõi',minutes(round.training_seconds)];
      }),'Lịch sử học'):
      placeholder('Chưa có vòng học đã ghi','AI sẽ ghi kết quả sau khi có đủ điều kiện.')),
    panel('Quyết định gần nhất',null,data.decision?.last_plan?h('div',{class:'panel-body form-grid'},
      h('p',{},decisionCopy[data.decision.last_plan.diagnosis?.reason]||'Kiểm tra lại các điều kiện để lập vòng.'),
      h('small',{},date(data.decision.last_plan.at))):placeholder('Chưa có quyết định theo lịch','Các bước theo lịch xuất hiện khi chế độ tự học chạy.')),
    panel('Thay đổi quyền vận hành',null,data.control?.history?.length?table(['Phiên bản','Chế độ','Thời điểm'],
      data.control.history.map(row=>[number(row.revision),autonomyModes[row.mode],date(row.at)]),'Lịch sử chính sách'):
      placeholder('Chưa có thay đổi chính sách')),
  ]);
}

export function resourcePage(host,ctx){
  readSummary(host,ctx,'Tài nguyên hệ thống','Tình trạng máy và giới hạn cho mỗi vòng học.',data=>{
    const {gpu,disk_free_bytes:disk,ram_available_bytes:ram,ready,external_training_pids:jobs}=data.resources;
    const gib=bytes=>Number.isFinite(bytes)?(bytes/1024**3).toFixed(1)+' GiB':'Chưa đo được';
    return [
      h('div',{class:'portal-grid four'},kpi('Tình trạng',ready?'Sẵn sàng':'Đang chờ','activity'),
        kpi('Bộ nhớ GPU còn trống',Number.isFinite(gpu.free_mib)?number(gpu.free_mib)+' MiB':'Chưa đo được','pulse',gpu.name),
        kpi('RAM còn trống',gib(ram),'settings'),kpi('Ổ đĩa còn trống',gib(disk),'database')),
      panel('Giới hạn và bảo vệ',null,h('div',{class:'panel-body form-grid'},
        h('p',{},number(data.policy.hours)+' giờ mỗi vòng, tối đa '+number(data.policy.weekly_rounds)+' vòng trong bảy ngày.'),
        h('p',{},jobs?.length?'Có tiến trình huấn luyện bên ngoài. AI sẽ chờ tài nguyên.':'Chưa thấy tiến trình huấn luyện bên ngoài.'),
        link('Mở chính sách tài nguyên','settings','#continual-learning'))),
    ];
  });
}

export function continualPage(host,ctx){
  const body=h('div',{class:'page-stack continual-content'},loading());
  const detail=h('div',{class:'page-stack'});
  const notice=h('p',{role:'status',class:'builder-status'});
  let data=null,busy=false,poll=null,settingsNode=null,settingsKey=null;
  host.replaceChildren(heading('Auto Learning Center','Theo dõi vòng học từ dữ liệu đã duyệt đến kiểm định và phát hành model.',
    [link('Hoàn thiện dữ liệu','check','#data-completion')]),notice,body,detail);

  async function load(){
    clearTimeout(poll);
    try{
      data=await api(path('status'),{signal:ctx.signal,timeoutMs:60000});
      if(!ctx.signal.aborted&&!busy&&!settingsNode?.contains(document.activeElement))render();
    }catch(error){
      if(!ctx.signal.aborted&&!data)body.replaceChildren(refreshError(error,load));
    }finally{
      if(!ctx.signal.aborted)poll=setTimeout(load,data?.active?7500:20000);
    }
  }

  async function submit(suffix,payload){
    if(busy||ctx.signal.aborted)return;
    busy=true;
    notice.textContent='Đang gửi yêu cầu…';
    try{
      const headers={'Content-Type':'application/json'};
      if(suffix==='policy'&&data?.control)headers['X-Asset-Policy-Revision']=String(data.control.revision);
      const answer=await api(path(suffix),{method:'POST',headers,body:JSON.stringify(payload),
        signal:AbortSignal.any([ctx.signal,AbortSignal.timeout(60000)])});
      notice.textContent='Đã ghi nhận.';
      if(payload.action==='check')data=answer;
    }catch(error){if(!ctx.signal.aborted)notice.textContent=error.message;}
    finally{
      busy=false;
      if(!ctx.signal.aborted)await load();
    }
  }

  function command(action,text,glyph,disabled=false){
    const confirm=action==='rollback'?'Khôi phục checkpoint ổn định gần nhất?':action==='cancel'?'Hủy vòng học do ứng dụng quản lý?':null;
    return btn(text,glyph,()=>{if(!confirm||window.confirm(confirm))submit('commands',{action});},
      {disabled:disabled||busy,title:disabled?'Điều kiện hiện tại: '+showReason(data.state.reason):text});
  }

  function settings(){
    const draft=data.policy;
    const key=JSON.stringify(draft);
    if(settingsNode&&settingsKey===key)return settingsNode;
    const promotion=h('input',{type:'checkbox',checked:draft.auto_promote});
    const acquisition=h('input',{type:'checkbox',checked:draft.acquisition_enabled});
    const mode=select([['fast','Nhanh'],['balanced','Cân bằng'],['max_quality','Chất lượng tối đa']],{},draft.mode);
    const fields=[
      ['minimum_new','Ngưỡng ảnh mới (bỏ trống để dùng theo chế độ)',100,1800,1],
      ['minimum_groups','Nhóm nguồn train',2,30,1],['benchmark_objects','Box tối thiểu / lớp / benchmark',10,200,1],
      ['benchmark_groups','Nhóm nguồn / lớp / benchmark',2,30,1],
      ['hours','Ngân sách giờ mỗi vòng',1,168,1],['replay_budget','Giới hạn ảnh replay',100,40000,1],
      ['weekly_rounds','Số vòng tối đa trong 7 ngày',1,14,1],['pseudo_fraction','Tỷ lệ tối đa ảnh có nhãn tự sinh',0,.15,.01],
      ['acquisition_budget_mib','Ngân sách tải mỗi lượt (MiB)',8,128,1],
      ['vram_mib','VRAM trống tối thiểu (MiB)',2048,49152,1],
      ['min_gain','Mức tăng mAP50 validation',.001,.1,.001],['max_ap_drop','Giảm AP50 tối đa mỗi lớp',0,.025,.001],
      ['max_map_drop','Giảm mAP tối đa',0,.02,.001],['max_recall_drop','Giảm recall tối đa',0,.025,.001],
      ['max_precision_drop','Giảm precision tối đa',0,.025,.001]
    ].map(([key,title,min,max,step])=>({key,title,input:h('input',{type:'number',min,max,step,value:draft[key]??'',required:key!=='minimum_new'})}));
    const form=h('form',{class:'form-grid',onsubmit:event=>{
      event.preventDefault();
      const changes=Object.fromEntries(fields.map(({key,input})=>[key,input.value===''?null:input.valueAsNumber]));
      submit('policy',{...draft,...changes,mode:mode.value,auto_promote:promotion.checked,acquisition_enabled:acquisition.checked});
    }},h('label',{class:'check'},promotion,'Tự xác nhận holdout và phát hành khi qua quality gate'),
      h('label',{class:'check'},acquisition,'Tự tìm và tải dữ liệu công khai có giấy phép'),
      h('div',{class:'builder-inputs'},field('Chế độ học',mode),fields.map(({title,input})=>field(title,input))),
      h('button',{type:'submit',class:'button',disabled:!data.managed},'Lưu chính sách học'));
    const advanced=h('details',{},h('summary',{},'Chính sách tự động và quality gate'),form);
    advanced.open=settingsNode?.open||false;
    settingsNode=advanced;settingsKey=key;
    return settingsNode;
  }

  async function evaluation(job,kind){
    detail.replaceChildren(loading());
    try{
      const reports=await api(path('rounds/'+job.id+'/'+kind),{signal:ctx.signal});
      if(ctx.signal.aborted)return;
      const cards=Object.entries(reports).map(([role,pair])=>{
        const before=pair.baseline||pair.report, after=pair.candidate;
        const evidence=pair.comparison;
        const metrics=[['mAP50','metrics/mAP50(B)'],['mAP50–95','metrics/mAP50-95(B)'],
          ['Recall','metrics/recall(B)'],['Precision','metrics/precision(B)']];
        const observed=after||before;
        const rows=Object.entries(observed.ground_truth).map(([name,truth])=>{
          const value=after?.per_class[name], prior=before.per_class[name], change=evidence?.classes?.find(row=>row.name===name);
          const base=[name,number(truth.objects),number(truth.groups),percent(prior?.map50),percent(prior?.recall)];
          return after?[...base,percent(value?.map50),percent(value?.recall),pp(change?.ap50_delta_pp),pp(change?.recall_delta_pp),
            change?.false_positive_delta??'—',change?.false_negative_delta??'—']:base;
        });
        return panel(role,null,h('div',{class:'panel-body form-grid'},h('div',{class:'actions'},
          ...metrics.map(([label,key])=>pill(label+' '+percent(before.metrics[key])+(after?' → '+percent(after.metrics[key]):''))),
          pill('Inference '+ms(observed.speed_ms.inference)),
          evidence?pill('AP50 thấp nhất '+percent(evidence.minimum_candidate_ap50)+' · '+evidence.classes_at_least_98+' / 10 lớp đạt 98%'):null),
          evidence?.source_stability?h('p',{},'Bootstrap theo nguồn · '+evidence.source_stability.groups+' nhóm · '+
            evidence.source_stability.valid_draws+' / '+evidence.source_stability.draws+' lượt đủ 10 lớp · khoảng '+
            pp(evidence.source_stability.lower_p05==null?null:evidence.source_stability.lower_p05*100)+' đến '+
            pp(evidence.source_stability.upper_p95==null?null:evidence.source_stability.upper_p95*100)):null,
          table(['Lớp','GT','Nguồn','AP50 baseline','Recall baseline',...(after?['AP50 candidate','Recall candidate','Δ AP50','Δ Recall','Δ FP','Δ FN']:[])],rows),
          observed.confusion_matrix?h('details',{},h('summary',{},'Ma trận nhầm lẫn'),
            table(['Dự đoán / Ground truth',...Object.keys(observed.ground_truth),'Nền'],observed.confusion_matrix.map((values,index)=>
              [[...Object.keys(observed.ground_truth),'Nền'][index],...values.map(number)]))):null,
          evidence?.calibration?h('details',{},h('summary',{},'Ngưỡng confidence đề xuất trên validation'),
            table(['Lớp','Ngưỡng đề xuất','Precision','Recall','Phát hiện'],Object.entries(evidence.calibration.classes).map(([name,row])=>[
              name,percent(row.validation_candidate.confidence),percent(row.validation_candidate.precision),
              percent(row.validation_candidate.recall),number(row.validation_candidate.detections)]))):null));
      });
      detail.replaceChildren(heading('Đánh giá '+job.id,null,
        [link('Tải báo cáo JSON','download',path('rounds/'+job.id+'/'+kind)),btn('Đóng','close',()=>detail.replaceChildren())]),...cards);
      detail.scrollIntoView({block:'start'});
    }catch(error){if(!ctx.signal.aborted)detail.replaceChildren(refreshError(error,()=>evaluation(job,kind)));}
  }

  function activeRound(job){
    if(!job)return placeholder('Chưa có vòng học đang chạy');
    const metrics=job.metrics||{}, last=metrics.latest||{};
    const rows=Object.entries(last).filter(([key])=>key.includes('loss')||key.includes('metrics')||key.startsWith('lr/'))
      .map(([key,val])=>[key,key.includes('metrics')?percent(val):val.toPrecision(5)]);
    return h('div',{class:'form-grid'},h('div',{class:'actions'},
      pill(job.id),pill(stateNames[data.state.status]||job.state),
      pill('Epoch '+(job.progress?.epoch??last.epoch??'—')+' / '+(job.progress?.maximum??job.training.epochs)),
      job.process?pill('PID '+job.process.pid):null,pill('Candidate '+shortId(job.candidate_sha)),
      Number.isFinite(last.time)?pill('Đã chạy '+minutes(last.time)):null,
      Number.isFinite(metrics.remaining_seconds)?pill('Còn khoảng '+minutes(metrics.remaining_seconds)):null),
      rows.length?table(['Chỉ số từ results.csv','Giá trị'],rows):null);
  }

  function render(){
    const {state,policy,readiness,resources,commands,active,rounds,releases}=data;
    const gpu=resources.gpu, camera=readiness.camera||{};
    const enabled=policy.enabled&&!policy.paused;
    const configured=data.managed;
    const missing=[...new Set([...(state.missing||[]),...(readiness.blockers||[])])];
    const measured=rounds.filter(job=>job.learning_metrics?.scope==='real_validation').slice().reverse();
    const metricCell=value=>Number.isFinite(value)?h('div',{class:'form-grid'},percent(value),
      h('progress',{max:1,value,'aria-label':percent(value)})):'—';
    const series=measured.map(job=>{
      const evidence=job.learning_metrics, result=evidence.metrics;
      const aps=Object.values(evidence.per_class_ap50).filter(Number.isFinite);
      return [job.id,shortId(evidence.split_fingerprint),stateNames[job.state]||job.state,
        ...['metrics/mAP50(B)','metrics/mAP50-95(B)','metrics/precision(B)','metrics/recall(B)'].map(key=>metricCell(result[key])),
        metricCell(aps.length?Math.min(...aps):null),evidence.false_positive??'—',evidence.false_negative??'—',
        ms(evidence.inference_ms),aps.filter(value=>value>=.98).length+' / '+aps.length];
    });
    const roundRows=rounds.map(job=>{
      const score=job.selection_gate?.benchmarks?.real_validation;
      const actions=h('div',{class:'actions'},
        job.attempt||job.training_seconds!=null?link('Log','download',path('rounds/'+job.id+'/log')):null,
        job.has_baseline_report?btn('Baseline',null,()=>evaluation(job,'baseline')):null,
        job.has_validation_report?btn('Validation',null,()=>evaluation(job,'validation')):null,
        job.has_confirmation_report?btn('Holdout',null,()=>evaluation(job,'confirmation')):null);
      return [job.id,date(job.created_at),pill(stateNames[job.state]||job.state),job.dataset_version,shortId(job.parent_sha),shortId(job.candidate_sha),
        number(job.stats?.new_images||0),number(job.stats?.replay||0),number(job.stats?.source_groups||0),minutes(job.training_seconds),
        score?pp(score.mAP50_gain*100):'—',job.promotion?'Đã phát hành':showReason(job.reason),actions];
    });
    const adaptive=data.adaptive;
    const samples=data.passive?.events||[];
    const inspected=h('div',{class:'panel-body form-grid'});
    async function inspect(id){
      inspected.replaceChildren(loading());
      try{
        const sample=await api(path('samples/'+id),{signal:ctx.signal});
        if(!ctx.signal.aborted)inspected.replaceChildren(h('p',{},activityCopy[sample.state]),
          h('p',{},sampleReasons[sample.reason]||sample.reason),h('code',{},sample.teacher||'—'),
          sample.label?h('pre',{},sample.label):null);
      }catch(error){if(!ctx.signal.aborted)inspected.replaceChildren(refreshError(error,()=>inspect(id)));}
    }
    body.replaceChildren(
      h('div',{class:'kpi-grid four'},kpi('Model chính',shortId(readiness.baseline?.checksum),'layers',readiness.baseline?.architecture),
        kpi('Auto Learning',stateNames[state.status]||state.status,'activity',showReason(state.reason),enabled?'blue':'amber'),
        kpi('Ảnh mới đã duyệt',number(readiness.new_images||0)+' / '+number(data.target_new),'image',
          number(camera.collected||0)+' thu thập · '+number(camera.pending||0)+' chờ · '+number(camera.confirmed_negatives||0)+' nền'),
        kpi('GPU',resources.ready?'Sẵn sàng':'Đang chờ','pulse',(gpu.name||'Chưa đo')+' · '+number(gpu.free_mib||0)+' / '+number(gpu.total_mib||0)+' MiB')),
      panel('Điều kiện chạy vòng học',null,h('div',{class:'panel-body form-grid'},
        h('div',{class:'actions'},command('enable','Bật Auto Learning','check',!configured||enabled),
          command('pause','Tạm dừng','pause',!configured||!enabled),command('disable','Tắt tự động','close',!configured||!policy.enabled),
          command('check','Kiểm tra readiness','refresh')),
        h('div',{class:'actions'},command('build','Build dataset','database',!configured||!commands.build),
          command('experimental','Train thử nghiệm','pulse',!configured||!commands.experimental),
          command('cancel','Hủy vòng đang chạy','close',!configured||!commands.cancel),
          command('rollback','Khôi phục model','back',!configured||!commands.rollback)),
        h('div',{class:'actions'},pill('Snapshot '+number(readiness.versions?.length||0)),
          ...[['real_validation','Validation'],['final_holdout','Holdout']].map(([role,title])=>{
            const classes=readiness.collection?.classes||[];
            const enough=classes.filter(row=>row.splits[role].ground_truth>=policy.benchmark_objects&&
              row.splits[role].source_groups>=policy.benchmark_groups).length;
            return pill(title+' '+enough+' / '+(classes.length||10)+' lớp đủ nguồn',enough===10?'green':'amber');
          })),
        h('p',{class:'subtle'},'GPU '+number(gpu.utilization??0)+'% · CPU '+number(resources.cpu_utilization??0)+'% · RAM trống '+
          number((resources.ram_available_bytes||0)/1024**3)+' GiB · Đĩa trống '+number(resources.disk_free_bytes/1024**3)+' GiB'+
          (gpu.compute_pids?.length?' · PID GPU '+gpu.compute_pids.join(', '):'')+
          (resources.external_training_pids?.length?' · PID train '+resources.external_training_pids.join(', '):'')),
        missing.length?h('ul',{},missing.map(key=>{
          const next=blockerActions[key];
          return h('li',{},showReason(key),next?h('a',{href:'#data-completion?focus='+next[1]},' · '+next[0]):null);
        })):h('p',{},'Các mục kiểm tra nhanh đã đạt.'),
        settings())),
      panel('Huấn luyện và đánh giá',active?showReason(state.reason):null,h('div',{class:'panel-body'},activeRound(active))),
      panel('Tối ưu theo kết quả vòng học',adaptive?adaptationLabels[adaptive.reason]:null,
        h('div',{class:'panel-body form-grid'},adaptive?.focus_classes?.length?h('p',{},'Lớp cần củng cố: '+adaptive.focus_classes.join(', ')):null,
          adaptive?.evidence_rounds?.length?h('p',{},'Bằng chứng từ '+adaptive.evidence_rounds.join(', ')):null,
          link('Điểm yếu và xác nhận mục tiêu 98%','activity','#learning'))),
      panel('Mẫu có nhãn tự sinh và mẫu cách ly',null,samples.length?h('div',{},
        table(['Mẫu','Nguồn','Kết quả','Lý do','Chi tiết'],samples.map(item=>[shortId(item.id),item.source,
          activityCopy[item.state],sampleReasons[item.reason]||item.reason,btn('Xem bằng chứng','image',()=>inspect(item.id))]),'Mẫu học'),
        inspected):placeholder('Chưa có mẫu tự động','Mẫu xuất hiện khi có đóng góp phù hợp.',[],'image')),
      panel('Kết quả validation theo vòng', 'Các hàng thuộc benchmark khác fingerprint có phạm vi đánh giá khác nhau.',
        series.length?table(['Vòng','Fingerprint','Trạng thái','mAP50','mAP50–95','Precision','Recall','AP50 thấp nhất','FP','FN',
          'Inference','Lớp ≥ 98% trên validation'],series):placeholder('Chưa có phép đo validation của vòng học thực tế')),
      panel('Lịch sử vòng học',null,roundRows.length?table(['Vòng','Bắt đầu','Trạng thái','Dataset','Parent','Candidate','Ảnh mới','Replay',
        'Nguồn','Thời gian train','Δ AP50 validation','Kết quả','Báo cáo'],roundRows):placeholder('Chưa có vòng học')),
      panel('Lịch sử phát hành và khôi phục',null,releases.length?table(['Thời điểm','Vòng','Thao tác','Trước','Sau'],
        releases.map(event=>[date(event.time),event.job_id,event.action,shortId(event.before_sha),shortId(event.after_sha||event.restored_sha)])):
        placeholder('Chưa có lần phát hành tự động')));
  }
  ctx.signal.addEventListener('abort',()=>clearTimeout(poll),{once:true});
  load();
}
