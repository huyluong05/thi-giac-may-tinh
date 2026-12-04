import {api,endpoint} from './api.mjs';
import {number} from './helpers.mjs';
import {btn,dateText,h,heading,kpi,label,link,loading,panel,placeholder,refreshError,table} from './ui.mjs';

const statuses={not_checked:'Chưa kiểm tra',authorization_required:'Cần quyền nguồn',ingested:'Đã lưu ảnh',
  discovered:'Đã tìm thấy ứng viên',checked:'Đã kiểm tra',waiting:'Đang chờ'};
const reasons={
  academic_terms_and_authorization_required:'Điều khoản chỉ cho mục đích học thuật',
  bounded_annotation_index_missing:'Thiếu chỉ mục nhãn trong giới hạn tải',
  annotation_index_over_budget:'Chỉ mục vượt giới hạn dung lượng',
  photo_attribution_or_mapping_missing:'Thiếu ảnh tương thích có tác giả và giấy phép',
  official_validation_reserved:'Giữ tập validation chính thức ngoài dữ liệu train',
  license_or_attribution_unverified:'Chưa xác minh được giấy phép hoặc tác giả',
  photo_or_annotations_unverified:'Chưa xác minh được ảnh hoặc nhãn',
  origin_not_verified:'Chưa đối chiếu được nguồn ảnh gốc',
  metadata_only:'Đã kiểm tra danh mục dataset',
  rate_limited:'Đang chờ theo giới hạn của nguồn',
  download_budget_exhausted:'Đã dùng hết ngân sách tải cho lượt này',
  network_unavailable:'Chưa kết nối được đến nguồn',
  source_metadata_invalid:'Metadata nguồn không đạt kiểm tra',
  learning_paused:'Đã tạm dừng',
};
const contributions={detection:'Nhận diện ảnh',upload:'Kiểm kê nhiều ảnh',camera:'Camera và kiểm kê từ camera',
  video:'Video',feedback:'Phản hồi'};
const bytes=value=>Number.isFinite(value)?(value/1024**2).toLocaleString('vi-VN',{maximumFractionDigits:2})+' MiB':'—';
const measured=(row,key)=>row.last_checked?number(row[key]??0):'—';

export function knowledgePage(host,ctx){
  const body=h('div',{class:'page-stack'},loading());
  const feedback=h('p',{role:'status',class:'builder-status'});
  let submitting=false;
  host.replaceChildren(heading('Nguồn kiến thức','Theo dõi ảnh tìm thấy, giấy phép và mức độ sẵn sàng đưa vào tập huấn luyện.',
    [link('Trung tâm AI tự chủ','activity','#autonomous')]),feedback,body);

  async function changeSource(source,enabled){
    if(submitting)return;
    submitting=true;
    try{
      await api(endpoint('continual-learning/commands'),{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({action:'set_source',source,source_enabled:enabled}),signal:ctx.signal});
      feedback.textContent=enabled?'Đã cho phép nguồn.':'Đã chặn nguồn.';
      await load();
    }catch(error){
      if(!ctx.signal.aborted)feedback.textContent=error.message;
    }finally{submitting=false;}
  }

  async function load(){
    body.replaceChildren(loading());
    try{
      const data=await api(endpoint('continual-learning/knowledge'),{signal:ctx.signal});
      if(ctx.signal.aborted)return;
      const sources=data.sources||[];
      const total=key=>sources.reduce((sum,source)=>sum+(source[key]||0),0);
      const eligible=sources.reduce((sum,source)=>sum+(source.label_states?.SOURCE_ANNOTATED_LABEL||0)+
        (source.label_states?.EXTERNAL_PSEUDO_LABEL||0),0);
      const mode=data.policy?.download_allowed?'Có quyền tải':data.policy?.discovery_allowed?'Chỉ tìm kiếm':'Đang tắt';
      const owned=Object.entries(data.user_contributions||{});
      const allowed=new Set(data.policy?.sources||[]);
      body.replaceChildren(
        h('div',{class:'portal-grid four'},
          kpi('Thu thập tự động',mode,'activity',number(data.policy?.budget_mib??0)+' MiB mỗi lượt'),
          kpi('Ảnh đã tải',number(total('downloaded')),'download',bytes(total('downloaded_bytes'))+' đã nhận'),
          kpi('Ảnh lưu trong kho',number(total('pool')),'image',bytes(total('storage_bytes'))),
          kpi('Ảnh có nhãn qua kiểm tra nguồn',number(eligible),'check','Tiếp tục kiểm tra trùng và kiểm định dataset')),
        panel('Nguồn công khai',null,sources.length?table(
          ['Nguồn','Tình trạng','Tìm thấy','Đã tải','Đã lưu','Giấy phép ảnh đã lưu','Lần kiểm tra','Quyền sử dụng'],
          sources.map(row=>[
            h('div',{},h('strong',{},row.name),row.reason?h('p',{class:'subtle'},reasons[row.reason]||'Xem chi tiết nhật ký nguồn'):null),
            statuses[row.status]||'Đang kiểm tra',measured(row,'found'),measured(row,'downloaded'),measured(row,'accepted'),
            Object.keys(row.licenses||{}).join(', ')||'—',dateText(row.last_checked),
            row.status==='authorization_required'?'Cần quyền bên ngoài':
              btn(allowed.has(row.id)?'Chặn nguồn':'Cho phép','settings',()=>changeSource(row.id,!allowed.has(row.id)),
                {disabled:!data.policy?.managed||data.policy.mode==='EMERGENCY_STOP','aria-label':(allowed.has(row.id)?'Chặn ':'Cho phép ')+row.name})]),
          'Nguồn dữ liệu công khai'):
          placeholder('Chưa có danh mục','Các nguồn xuất hiện khi backend có cấu hình thu thập.')),
        panel('Hoạt động thu thập',null,data.events?.length?table(
          ['Thời điểm','Nguồn','Lớp ưu tiên','Ảnh đã tải','Ảnh giữ lại','Đã lọc'],
          data.events.slice(0,12).map(event=>[dateText(event.at),sources.find(s=>s.id===event.source)?.name||event.source,
            label(event.class),number(event.downloaded),number(event.accepted),
            number(Object.values(event.filtered||{}).reduce((sum,count)=>sum+count,0))]),'Hoạt động thu thập gần nhất'):
          placeholder('Chưa có lượt thu thập','Kết quả truy vấn hoặc tải sẽ được ghi tại đây.')),
        ...(data.source_experiments?.length?[panel('Nguồn đã tham gia thí nghiệm',null,table(
          ['Vòng','Ảnh theo nguồn','Thay đổi mAP50 của cả vòng'],
          data.source_experiments.map(row=>[row.round,Object.entries(row.source_mix).map(([source,count])=>source+' · '+number(count)).join(', '),
            Number.isFinite(row.validation_map50_gain)?(row.validation_map50_gain*100).toFixed(2)+' điểm %':'—']),
          'Kết quả các vòng có dữ liệu công khai'))]:[]),
        panel('Đóng góp từ người dùng',null,owned.length?table(['Luồng','Đang chờ','Nhãn đủ điều kiện','Đã cách ly'],
          owned.map(([source,counts])=>[contributions[source]||source,number(counts.PENDING||0),
            number(counts.AUTO_ACCEPTED_PSEUDO_LABEL||0),number(counts.QUARANTINED_SAMPLE||0)]),'Mẫu học từ người dùng'):
          placeholder('Chưa ghi nhận ảnh đóng góp','Ảnh từ người dùng xuất hiện theo quyền đóng góp của mỗi tài khoản.'))
      );
    }catch(error){
      if(!ctx.signal.aborted)body.replaceChildren(refreshError(error,load));
    }
  }
  load();
}
