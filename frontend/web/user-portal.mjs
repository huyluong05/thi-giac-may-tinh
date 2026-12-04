import {api,endpoint,json} from './api.mjs';
import {number} from './helpers.mjs';
import {loadPage,startPortal} from './portal-shell.mjs';
import {btn,dateText,h,heading,icon,imageAsset,kpi,kindText,label,link,loading,panel,placeholder,progress,refreshError,resultLink} from './ui.mjs';

function overview(host,ctx){
  const stats=h('div',{class:'portal-grid four'},loading());
  const recent=h('div',{class:'portal-list'},loading());
  const distribution=h('div',{class:'portal-distribution'},loading());
  const openImage=link('Nhận diện ảnh','scan','#detect','button primary');
  const tasks=[
    ['detect','scan','Nhận diện ảnh','Tải một ảnh và xem vùng AI phát hiện.'],
    ['camera','camera','Mở camera','Xem nhận diện trực tiếp và chụp ảnh kiểm kê.'],
    ['batch','layers','Kiểm kê nhiều ảnh','Đặt tên lượt kiểm kê và tổng hợp kết quả.'],
  ];
  host.replaceChildren(
    h('section',{class:'user-hero'},
      h('div',{class:'user-hero-copy'},h('span',{class:'portal-kicker'},'Không gian kiểm kê'),
        h('h1',{},'Xin chào, '+ctx.actor.display_name),h('p',{},'Bạn muốn kiểm tra ảnh nào hôm nay?'),
        h('div',{class:'actions'},openImage,link('Xem hướng dẫn','guide','#guide'))),
      h('figure',{},h('img',{src:'/studio-static/assets/sample.jpg',alt:'Ảnh mẫu không gian làm việc',decoding:'async'}),h('figcaption',{},'Ảnh mẫu'))),
    h('section',{class:'portal-grid', 'aria-label':'Công cụ nhận diện'},tasks.map(([route,glyph,title,detail])=>
      h('a',{class:'portal-action panel',href:'#'+route},h('span',{class:'portal-action-icon'},icon(glyph)),
        h('div',{},h('h2',{},title),h('p',{},detail)),icon('arrow',16)))),
    stats,
    h('div',{class:'portal-grid two user-bottom'},panel('Gần đây',null,recent,[link('Xem lịch sử','arrow','#history')]),
      panel('Tài sản thường phát hiện','Lượt phát hiện từ các ảnh đã lưu.',distribution)));
  async function load(){
    const [counts,jobs]=await Promise.allSettled(['results/stats','results'].map((path,index)=>
      api(endpoint(path,index?{limit:5}:{}),{signal:ctx.signal})));
    if(ctx.signal.aborted)return;
    if(counts.status==='fulfilled'){
      const data=counts.value;
      stats.replaceChildren(kpi('Lượt nhận diện',number(data.jobs-data.inventories),'scan','Ảnh nhận diện riêng'),
        kpi('Lượt kiểm kê',number(data.inventories),'layers','Phiên kiểm kê đã lưu','cyan'),
        kpi('Lượt phát hiện',number(data.detections),'tags','Tính trên từng ảnh','purple'),
        kpi('Báo cáo kiểm kê',number(data.inventories),'download','Có thể xuất từ lịch sử','mint'));
      const ranked=Object.entries(data.counts).filter(([,count])=>count>0).sort((a,b)=>b[1]-a[1]).slice(0,5);
      distribution.replaceChildren(...(ranked.length?ranked.map(([name,count])=>h('div',{},
        h('div',{},h('span',{},label(name)),h('strong',{},number(count))),progress(count,ranked[0][1],label(name)))):
        [placeholder('Chưa có lượt phát hiện','Kết quả mới sẽ xuất hiện ở đây.',[],'tags')]));
    }else{
      stats.replaceChildren(refreshError(counts.reason,load));
      distribution.replaceChildren(refreshError(counts.reason,load));
    }
    if(jobs.status==='rejected'){recent.replaceChildren(refreshError(jobs.reason,load));return;}
    recent.replaceChildren(...(jobs.value.items.length?jobs.value.items.map(item=>
      h('a',{href:resultLink(item.id)},item.thumbnail_url?imageAsset(item.thumbnail_url,{alt:'',loading:'lazy'}):icon('image'),
        h('span',{},h('strong',{},item.title||item.files[0]||kindText(item.kind)),
          h('small',{},dateText(item.created_at)+' · '+number(item.raw_total)+' lượt phát hiện')),icon('arrow',16))):
      [placeholder('Bạn chưa có kết quả','Thử nhận diện một ảnh để bắt đầu.',[link('Chọn ảnh','upload','#detect')],'image')]));
  }
  load();
}

function privacyPage(host,ctx){
  const path=endpoint('auth/learning-consent');
  const content=h('div',{class:'panel-body form-grid'},loading());
  const status=h('p',{role:'status'});
  host.replaceChildren(heading('Quyền riêng tư','Bạn quyết định có đóng góp ảnh để cải thiện nhận diện hay không.'),
    panel('Đóng góp để cải thiện AI',null,content));
  async function load(){
    try{
      const preference=await api(path,{signal:ctx.signal});
      if(ctx.signal.aborted)return;
      const toggle=h('input',{type:'checkbox',checked:preference.enabled});
      const save=h('button',{class:'button primary',type:'submit'},'Lưu lựa chọn');
      const form=h('form',{class:'form-grid',onsubmit:async event=>{
        event.preventDefault();save.disabled=toggle.disabled=true;
        try{
          const result=await api(path,{...json({enabled:toggle.checked}),signal:ctx.signal});
          status.textContent=result.enabled?'Đã bật đóng góp ảnh.':'Đã tắt đóng góp và thu hồi mẫu còn trong hàng học.';
        }catch(error){if(!ctx.signal.aborted)status.textContent=error.message;}
        finally{save.disabled=toggle.disabled=false;}
      }},h('label',{class:'check'},toggle,'Cho phép chọn một số ảnh và khung camera tôi sử dụng để cải thiện AI'),save,status);
      content.replaceChildren(
        h('p',{},'Khi bạn bật, Asset Studio có thể chọn ảnh đã tải lên và một số khung từ camera đang mở. Bạn vẫn sử dụng đầy đủ tính năng kiểm kê khi tắt.'),
        h('p',{class:'subtle'},'Hệ thống giữ mẫu học tối đa 30 ngày trong hàng chọn. Tắt đóng góp sẽ thu hồi mẫu còn trong hàng và chặn vòng mới sử dụng mẫu đó. Các báo cáo kiểm kê được lưu theo lịch sử tài khoản.'),
        form);
    }catch(error){if(!ctx.signal.aborted)content.replaceChildren(refreshError(error,load));}
  }
  load();
}

export function userGuide(host){
  const guides=[
    ['Nhận diện ảnh','Tải ảnh, chọn Nhận diện ảnh rồi bấm vào một đối tượng để kiểm tra vùng khoanh.','detect','scan'],
    ['Nhận diện camera','Cấp quyền camera. Di chuyển chậm, đưa máy đến gần nếu vật thể nhỏ và chụp những khung cần lưu.','camera','camera'],
    ['Kiểm kê và báo cáo','Đặt tên lượt kiểm kê, thêm ảnh và xuất CSV hoặc JSON từ kết quả. Nếu chụp nhiều góc, đối chiếu tài sản xuất hiện lặp lại.','batch','layers'],
    ['Phản hồi kết quả','Mở kết quả, chọn Phản hồi ảnh hoặc đối tượng. Bạn có thể đồng ý cho dùng ảnh để quản trị viên kiểm duyệt.','feedback','message'],
  ];
  host.replaceChildren(heading('Hướng dẫn sử dụng','Chọn tác vụ bạn muốn thực hiện.'),
    h('div',{class:'portal-grid two'},guides.map(([title,copy,route,glyph])=>panel(title,null,
      h('div',{class:'panel-body form-grid'},h('p',{},copy),link(title,glyph,'#'+route))))));
}

const records=name=>loadPage(()=>import('./records.mjs'),name);
const detection=batch=>async()=>{
  const {detectionPage}=await import('./detection.mjs');
  return (host,ctx)=>detectionPage(host,ctx,batch);
};
startPortal({kind:'user',sections:[
  ['Tổng quan',[['overview','Trang chủ','grid',async()=>overview]]],
  ['Công cụ AI',[
    ['detect','Nhận diện ảnh','scan',detection(false)],
    ['camera','Nhận diện camera','camera',loadPage(()=>import('./user-camera.mjs'),'userCamera')],
    ['batch','Kiểm kê tài sản','layers',detection(true)],
  ]],
  ['Quản lý cá nhân',[
    ['history','Lịch sử và báo cáo','history',records('historyPage')],
    ['classes','Danh mục tài sản','tags',records('classesPage')],
    ['privacy','Quyền riêng tư','settings',async()=>privacyPage],
  ]],
  ['Hỗ trợ',[
    ['feedback','Phản hồi AI','message',records('feedbackPage')],
    ['guide','Hướng dẫn sử dụng','guide',async()=>userGuide],
  ]],
],extra:{result:['Chi tiết phiên','image',records('resultPage')]}});
