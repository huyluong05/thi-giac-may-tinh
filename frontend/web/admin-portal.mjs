import {api,endpoint} from './api.mjs';
import {number,percent} from './helpers.mjs';
import {loadPage,startPortal,toolbox} from './portal-shell.mjs';
import {apChart,btn,heading,h,kpi,label,link,loading,panel,pill,placeholder,refreshError,shortId} from './ui.mjs';

const pipeline=['Thu thập','Kiểm duyệt','Dataset','Huấn luyện','Đánh giá','Phát hành'];
function stage(state){
  if(state==='WAITING_FOR_REVIEW')return 1;
  if(/^DATASET_/.test(state))return 2;
  if(['WAITING_FOR_GPU','READY_FOR_TRAINING','TRAINING'].includes(state))return 3;
  if(['EVALUATING','QUALITY_GATE_CHECKING','PROMOTION_REJECTED'].includes(state))return 4;
  if(['PROMOTING','RELOADING','COMPLETED','ROLLING_BACK','ROLLED_BACK'].includes(state))return 5;
  return 0;
}
function overview(host,ctx){
  const stats=h('div',{class:'portal-grid four'},loading());
  const actions=h('div',{class:'portal-list admin-actions'},loading());
  const performance=h('div',{},loading());
  const progress=h('div',{},loading());
  const activities=h('div',{class:'portal-list'},loading());
  const refresh=btn('Làm mới','refresh',()=>{refresh.disabled=true;ctx.refreshMetadata().then(load);});
  host.replaceChildren(
    h('section',{class:'admin-hero'},
      h('div',{},h('span',{class:'portal-kicker'},'Quản trị AI'),h('h1',{},'Trung tâm vận hành'),
        h('p',{},'Kiểm tra công việc đang chờ, hiệu suất model và tiến độ các vòng học.')),
      h('div',{class:'actions'},link('Mở Trung tâm AI tự chủ','activity','#autonomous','button primary'),refresh)),
    stats,
    h('div',{class:'portal-grid admin-detail'},panel('Cần bạn xử lý',null,actions),
      panel('Tiến độ học liên tục',null,progress,[link('Xem vòng học','arrow','#autonomous')])),
    h('div',{class:'portal-grid admin-detail'},panel('Hiệu suất model hiện hành',null,performance,[link('Đánh giá','activity','#performance')]),
      panel('Hoạt động gần đây',null,activities,[link('Xem nhật ký','history','#audit')])));
  async function load(){
    refresh.disabled=true;
    const paths=['continual-learning/status','annotations/readiness','admin/feedback/inbox','workspace/performance','admin/audit','camera/stats'];
    const data=await Promise.allSettled(paths.map(path=>api(endpoint(path),{signal:ctx.signal,timeoutMs:60000})));
    if(ctx.signal.aborted)return;
    refresh.disabled=false;
    const [automation,readiness,feedback,metrics,audit,camera]=data.map(item=>item.status==='fulfilled'?item.value:null);
    const session=automation?.learning_sessions?.current;
    const learningStatus=automation?.control?.mode==='EMERGENCY_STOP'?'Dừng khẩn cấp':
      session?.state==='PAUSED'?'Tạm dừng':session?.state==='ACTIVE'?'Đã cấp phép':'Chờ cấp phép';
    stats.replaceChildren(
      kpi('Model đang dùng',shortId(ctx.model?.model_id),'scan',ctx.model?.name||'Chưa tải được thông tin'),
      kpi('Phiên tự học',automation?learningStatus:'—','activity',session?.state==='ACTIVE'?'Xem tác vụ và ngân sách trong Trung tâm AI':'Quản lý quyền trong Trung tâm AI','cyan'),
      kpi('Huấn luyện',automation?(automation.active?.state==='TRAINING'?'Đang chạy':'Đang nghỉ'):'—','pulse','Vòng học do hệ thống quản lý','purple'),
      kpi('Tài nguyên',automation?(automation.resources.ready?'Sẵn sàng':'Chưa sẵn sàng'):'—','settings',automation?'GPU, RAM và dung lượng đĩa':'Chưa tải được trạng thái','amber'));
    const work=[];
    const pending=camera?.images_pending;
    if(pending)work.push(['Cao',pending+' ảnh camera chờ kiểm duyệt','Xác minh nhãn trước khi chuyển sang xây dựng dữ liệu.','Kiểm duyệt ảnh','#annotation']);
    if(readiness?.missing?.length)work.push(['Cao','Dữ liệu còn thiếu','Xem những nhóm nguồn, ảnh nền hoặc tập đánh giá còn thiếu.','Xem độ phủ','#data-completion']);
    const unread=feedback?.pending;
    if(unread)work.push(['Thường',unread+' phản hồi trong hàng đợi','Đối chiếu ảnh và nội dung người dùng gửi.','Mở phản hồi','#feedback']);
    if(automation?.state.status==='DATASET_REJECTED')work.push(['Cao','Dataset bị chặn','Xem kết quả kiểm tra nhãn, ảnh trùng hoặc giao nguồn.','Xem kiểm tra','#dataset-builder']);
    if(automation?.state.status==='PROMOTION_REJECTED')work.push(['Cao','Candidate chưa qua quality gate','Mở vòng học để đối chiếu bằng chứng đánh giá.','Xem vòng học','#continual-learning']);
    actions.replaceChildren(...work.map(([priority,title,copy,cta,url])=>h('article',{},
      h('div',{},pill(priority,priority==='Cao'?'amber':'blue'),h('h3',{},title),h('p',{},copy)),link(cta,'arrow',url))));
    if(!data.slice(0,3).every(item=>item.status==='fulfilled')||!camera)actions.append(h('p',{class:'panel-body subtle'},'Một số nguồn trạng thái chưa tải được. Bấm Làm mới để thử lại.'));
    if(!actions.childElementCount)actions.append(placeholder('Không có việc đang chờ','Hệ thống đã tải dữ liệu kiểm duyệt, tiến độ học và phản hồi.',[],'check'));
    const step=automation&&session?.state==='ACTIVE'?stage(automation.state.status):-1;
    progress.replaceChildren(h('ol',{class:'portal-pipeline'},pipeline.map((name,index)=>
      h('li',{'aria-current':step===index?'step':null},h('span',{},index+1),name))),
      h('p',{class:'panel-body subtle'},automation?.active?'Đang theo dõi vòng '+shortId(automation.active.id)+'.':
        session?.state==='ACTIVE'?'Mở Trung tâm AI tự chủ để xem điều kiện của vòng tiếp theo.':
          automation?'Cấp phép phiên để hệ thống có thể bắt đầu vòng học.':'Chưa tải được trạng thái học.'));
    const record=metrics?.records.find(row=>row.role==='serving'&&row.model_id===metrics.model_id&&row.split==='test');
    if(record){
      const values=Object.fromEntries(Object.entries(record.per_class).map(([name,entry])=>[name,entry.map50]));
      const measured=ctx.classes.filter(c=>Number.isFinite(values[c.name])).sort((a,b)=>values[a.name]-values[b.name]);
      const low=measured[0];
      performance.replaceChildren(h('div',{class:'portal-metric-summary'},
        pill('mAP50 '+percent(record.metrics.map50),'blue'),pill('Recall '+percent(record.metrics.recall),'blue'),
        pill(measured.filter(c=>values[c.name]>=metrics.target).length+'/'+ctx.classes.length+' lớp đạt '+percent(metrics.target)),
        low?pill(label(low.name)+' · thấp nhất '+percent(values[low.name]),'amber'):null),
        apChart(ctx.classes,values,metrics.target));
    }else performance.replaceChildren(metrics?placeholder('Chưa có kết quả test khớp model hiện hành','Kiểm tra báo cáo trong trang Đánh giá.',[],'activity'):
      refreshError(data[3].reason,load));
    activities.replaceChildren(...(audit?.items?.length?audit.items.slice(0,6).map(row=>h('article',{},
      h('span',{},h('strong',{},row.action),h('small',{},row.username||'Hệ thống')),
      h('small',{},new Date(row.timestamp*1000).toLocaleString('vi-VN')))):
      [audit?placeholder('Chưa có hoạt động ghi nhận','Các thao tác tài khoản và quản trị xuất hiện tại đây.',[],'history'):refreshError(data[4].reason,load)]));
  }
  load();
}

function guide(host){
  const items=[
    ['camera','camera','Thu thập dữ liệu','Mở camera, chọn tập dữ liệu và ghi nhận nhóm nguồn.'],
    ['annotation','scan','Kiểm duyệt','Xác minh nhãn và ảnh nền trước khi xây dựng dataset.'],
    ['autonomous','activity','Vận hành vòng học','Xem tiến độ, điều kiện cần và các thao tác tạm dừng.'],
    ['registry','layers','Quản lý phiên bản','Xác định model đang phục vụ, candidate và lịch sử phát hành.'],
  ];
  host.replaceChildren(heading('Hướng dẫn quản trị','Theo dõi thứ tự từ thu thập đến phát hành model.'),
    h('div',{class:'portal-grid two'},items.map(([route,glyph,title,copy])=>panel(title,null,
      h('div',{class:'form-grid panel-body'},h('p',{},copy),link(title,glyph,'#'+route))))));
}

const records=name=>loadPage(()=>import('./records.mjs'),name);
const ops=name=>loadPage(()=>import('./admin-operations.mjs'),name);
const monitor=name=>loadPage(()=>import('./monitoring.mjs'),name);
const cameraRecords=name=>loadPage(()=>import('./camera-records.mjs'),name);
const system=name=>loadPage(()=>import('./system.mjs'),name);
const builder=loadPage(()=>import('./dataset-builder.mjs'),'datasetBuilderPage');
const completion=loadPage(()=>import('./data-completion.mjs'),'dataCompletionPage');
const learning=loadPage(()=>import('./learning.mjs'),'learningPage');
const continual=loadPage(()=>import('./continual.mjs'),'continualPage');
const autonomous=loadPage(()=>import('./continual.mjs'),'autonomousPage');
const grouped=options=>async()=>(host,ctx)=>toolbox(host,ctx,options);
function advanced(host){
  const tools=[
    ['camera','camera','Thu thập qua camera'],['annotation','scan','Kiểm duyệt ảnh'],['learning','activity','Phân tích dữ liệu học'],
    ['datasets','database','Quản lý dataset'],['training','pulse','Huấn luyện'],['continual-learning','settings','Chính sách, kiểm định và khôi phục'],
    ['registry','layers','Phiên bản model'],
  ];
  host.replaceChildren(heading('Công cụ nâng cao','Mở trang kỹ thuật khi cần kiểm tra hoặc can thiệp.',
    [link('Trung tâm AI tự chủ','back','#autonomous')]),h('div',{class:'portal-grid two'},tools.map(([route,glyph,title])=>
    panel(title,null,h('div',{class:'panel-body'},link('Mở '+title,glyph,'#'+route))))));
}
startPortal({kind:'admin',sections:[
  ['Tổng quan',[['overview','Bảng điều khiển','grid',async()=>overview],
    ['autonomous','Trung tâm AI tự chủ','activity',autonomous],
    ['knowledge','Nguồn kiến thức','database',loadPage(()=>import('./knowledge.mjs'),'knowledgePage')]]],
  ['Quản lý',[
    ['accounts','Người dùng','settings',ops('accountsPage')],
    ['classes','Danh mục tài sản','tags',records('classesPage')],
    ['history','Lịch sử kiểm kê','history',records('historyPage')],
    ['feedback','Phản hồi','message',ops('adminFeedbackPage')],
  ]],
  ['Chất lượng AI',[
    ['performance','Chất lượng nhận diện','activity',monitor('performancePage')],
    ['learning-history','Lịch sử học hỏi','history',loadPage(()=>import('./continual.mjs'),'learningHistoryPage')],
    ['registry','Phiên bản AI','layers',ops('registryPage')],
  ]],
  ['Hệ thống',[
    ['resources','Tài nguyên hệ thống','pulse',loadPage(()=>import('./continual.mjs'),'resourcePage')],
    ['audit','Nhật ký hoạt động','history',ops('auditPage')],
    ['settings','Cài đặt','settings',system('settingsPage')],
    ['guide','Hướng dẫn quản trị','guide',async()=>guide],
  ]],
  ['Vận hành',[['advanced','Công cụ nâng cao','settings',async()=>advanced]]],
],extra:{
  camera:['Thu thập dữ liệu','camera',loadPage(()=>import('./camera.mjs'),'cameraPage')],
  annotation:['Kiểm duyệt ảnh','scan',loadPage(()=>import('./annotation-studio.mjs'),'annotationPage')],
  datasets:['Quản lý dataset','database',grouped({title:'Quản lý dataset',description:'Xem nguồn, tiến độ và phiên bản dữ liệu.',
    tabs:[['builder','Xây dựng dataset',builder],['completion','Độ phủ và benchmark',completion],
      ['camera','Tiến độ camera',cameraRecords('cameraDataPage')],['overview','Dữ liệu hiện hành',monitor('datasetPage')]]})],
  'continual-learning':['Công cụ học liên tục','activity',continual],
  training:['Huấn luyện','pulse',monitor('trainingPage')],
  result:['Chi tiết phiên','image',records('resultPage')],
  learning:['Phân tích dữ liệu học','activity',learning],
  'dataset-builder':['Xây dựng dataset','database',builder],
  dataset:['Dữ liệu hiện hành','database',monitor('datasetPage')],
  'data-completion':['Độ phủ và benchmark','check',completion],
  'camera-data':['Tiến độ camera','database',cameraRecords('cameraDataPage')],
  'camera-review':['Hàng đợi camera','list',cameraRecords('cameraReviewPage')],
}});
