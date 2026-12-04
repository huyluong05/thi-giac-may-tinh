import {defaults} from './preferences.mjs';
import {btn, check, field, h, heading, link, megabytes, panel, pill, select, shortId, toast} from './ui.mjs';

const command='.\\.venv\\Scripts\\python.exe -X utf8 -m scripts.run_ui';

export function settingsPage(host,ctx){
  const status=h('div',{class:'panel-body form-grid model-facts'});
  let themeControl,collapsedControl;
  document.addEventListener('asset:preferences',()=>{
    if(themeControl)themeControl.value=ctx.preferences.theme;
    if(collapsedControl)collapsedControl.checked=ctx.preferences.collapsed;
  },{signal:ctx.signal});
  function renderStatus(){
    status.replaceChildren(
      h('div',{},h('small',{},'API'),pill(ctx.online===null?'Đang kết nối':ctx.online?'Đã kết nối':'Mất kết nối',ctx.online?'green':'amber')),
      h('div',{},h('small',{},'Model'),h('strong',{title:ctx.model?.model_id},ctx.model?ctx.model.name+' · '+shortId(ctx.model.model_id):'Chưa có thông tin')),
      h('div',{},h('small',{},'Phiên bản'),h('strong',{},ctx.settings?.version||'—')),
      link('Tài liệu API','guide','/docs'));
  }
  document.addEventListener('asset:metadata',renderStatus,{signal:ctx.signal});
  function render(){
    const pref=ctx.preferences;
    themeControl=select([['system','Theo hệ thống'],['light','Sáng'],['dark','Tối']],{onchange:e=>ctx.save({theme:e.target.value})},pref.theme);
    const collapsed=check('Thu gọn thanh điều hướng',pref.collapsed,e=>ctx.save({collapsed:e.target.checked}));
    collapsedControl=collapsed.querySelector('input');
    const density=select([['comfortable','Thoáng'],['compact','Gọn']],{onchange:e=>ctx.save({density:e.target.value})},pref.density);
    const confidence=h('input',{type:'number',min:0,max:100,value:Math.round(pref.confidence*100),onchange:e=>{
      if(e.target.checkValidity()&&Number.isFinite(e.target.valueAsNumber))ctx.save({confidence:e.target.valueAsNumber/100});
      else e.target.value=Math.round(ctx.preferences.confidence*100);
    }});
    const iou=h('input',{type:'number',min:0,max:100,value:Math.round(pref.iou*100),onchange:e=>{
      if(e.target.checkValidity()&&Number.isFinite(e.target.valueAsNumber))ctx.save({iou:e.target.valueAsNumber/100});
      else e.target.value=Math.round(ctx.preferences.iou*100);
    }});
    const line=select(Array.from({length:6},(_,i)=>[i+1,(i+1)+' px']),
      {onchange:e=>ctx.save({lineWidth:Number(e.target.value)})},pref.lineWidth);
    const zoom=select([['1','Vừa khung'],['1.25','125%'],['1.5','150%'],['2','200%']],
      {onchange:e=>ctx.save({zoom:Number(e.target.value)})},pref.zoom||1);
    host.replaceChildren(heading('Cài đặt','Tùy chỉnh không gian làm việc trên trình duyệt này.',
      [btn('Khôi phục mặc định','refresh',()=>{ctx.save(defaults);render();toast('Đã khôi phục cài đặt mặc định.');})]),
      h('div',{class:'settings-grid'},
        panel('Giao diện',null,h('div',{class:'panel-body form-grid'},field('Chủ đề',themeControl),field('Mật độ bảng',density),collapsed)),
        panel('Nhận diện mặc định',null,h('div',{class:'panel-body form-grid'},h('div',{class:'form-columns'},field('Tin cậy (%)',confidence),field('IoU (%)',iou)),
          check('Dò thêm đối tượng nhỏ',pref.detail,e=>ctx.save({detail:e.target.checked})),
          check('Gộp đối tượng trùng trong kiểm kê',pref.deduplicate,e=>ctx.save({deduplicate:e.target.checked})))),
        panel('Khung xem ảnh',null,h('div',{class:'panel-body form-grid'},h('div',{class:'form-columns'},field('Độ dày box',line),field('Zoom mặc định',zoom)),
          check('Hiện tên lớp',pref.labels,e=>ctx.save({labels:e.target.checked})),
          check('Hiện điểm tin cậy',pref.scores,e=>ctx.save({scores:e.target.checked})))),
        panel('Hệ thống',null,status,[btn('Kiểm tra lại','refresh',async event=>{
          const button=event.currentTarget;button.disabled=true;
          try{await ctx.refreshMetadata();}finally{button.disabled=false;}
        })])));
  }
  renderStatus();
  render();
}
export function guidePage(host,ctx){
  const items=[
    ['Nhận diện một ảnh','Mở Nhận diện ảnh, chọn ảnh của bạn hoặc ảnh mẫu, chọn ngưỡng và nhấn Nhận diện ảnh. Khi có kết quả, chọn box hoặc hàng đối tượng để đối chiếu.','#detect','scan'],
    ['Kiểm kê nhiều ảnh','Thêm ảnh vào hàng đợi. Chọn gộp trùng nếu các ảnh có góc chụp chồng lặp. Tổng phát hiện là số box, số kiểm kê là số đối tượng sau bước tổng hợp.','#batch','layers'],
    ['Xem lại và xuất dữ liệu','Mở Lịch sử, tìm theo tên tệp hoặc mã phiên, rồi mở kết quả. Tải ảnh, CSV, JSON hoặc in báo cáo từ thanh công cụ.','#history','history'],
    ['Gửi phản hồi','Chọn biểu tượng phản hồi cạnh một đối tượng để báo nhầm lớp hoặc phát hiện nhầm. Chọn Phản hồi ảnh để ghi nhận đối tượng bị bỏ sót.','#feedback','message'],
    ['Đọc chỉ số mô hình','Độ tin cậy đi kèm từng dự đoán. AP50 được tính trên dữ liệu có nhãn ở IoU 0,5. Xem nguồn và tập chia trước khi so sánh kết quả.','#performance','activity']
  ];
  host.replaceChildren(heading('Hướng dẫn sử dụng','Các thao tác từ tải ảnh đến kiểm tra kết quả và báo cáo mô hình.'),
    panel('Khởi chạy Asset Studio',null,h('div',{class:'panel-body form-grid'},
      h('p',{},'Chạy từ PowerShell tại thư mục dự án.'),h('pre',{},command),
      link('Mở Asset Studio','arrow','#overview'),
      h('p',{class:'subtle'},'Giới hạn hiện tại: '+(ctx.settings?ctx.settings.max_images+' ảnh mỗi lô, '+megabytes(ctx.settings.max_file_bytes)+' mỗi ảnh.':'xem trong trang tải ảnh.')))),
    h('div',{class:'guide-grid'},items.map(([title,description,href,glyph])=>panel(title,null,
      h('div',{class:'panel-body guide-item'},h('p',{},description),link('Mở trang',glyph,href))))));
}
