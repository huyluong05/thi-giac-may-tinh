import {api,endpoint} from './api.mjs';
import {number} from './helpers.mjs';
import {btn,dateText,field,h,panel,pill,select,shortId} from './ui.mjs';

const profileNames={ACCELERATED:'Tăng tốc',BALANCED:'Cân bằng',MAXIMUM_QUALITY:'Ưu tiên chất lượng'};
const stateNames={ACTIVE:'Đang được cấp phép',PAUSED:'Đã tạm dừng',EXPIRED:'Đã hết hạn',STOPPED:'Đã kết thúc'};
const operationNames={collect:'Nhận ảnh đã đồng ý đóng góp',discover:'Tìm nguồn công khai',download:'Tải ảnh công khai',
  label:'Tạo nhãn tự động',build:'Tạo dataset',train:'Huấn luyện ứng viên',evaluate:'Đánh giá ứng viên',publish:'Phát hành sau kiểm định'};
const sourceNames={wikimedia:'Wikimedia Commons',openverse:'Openverse','openimages-v7':'Open Images V7',
  coco:'COCO',lvis:'LVIS',objects365:'Objects365','dataset-discovery':'Danh mục dataset'};
const reasons={paused_by_admin:'Admin đã tạm dừng',stopped_by_admin:'Admin đã kết thúc',
  authorization_expired:'Đã đến thời điểm hết hạn',emergency_stop:'Đã dừng khẩn cấp'};

export function sessionPanel(signal,reload){
  const root=h('div');
  const feedback=h('p',{class:'builder-status','aria-live':'polite'});
  const content=h('div',{class:'panel-body form-grid'},feedback);
  root.append(panel('Phiên tự học','Cấp quyền theo thời gian, nguồn dữ liệu và ngân sách cho từng lần chạy.',content));
  let busy=false,lastKey='',lastState='',clock,received,remaining=0;

  function tick(){
    if(!clock)return;
    const seconds=Math.max(0,Math.ceil(remaining-(performance.now()-received)/1000));
    const parts=[Math.floor(seconds/3600),Math.floor(seconds%3600/60),seconds%60];
    clock.textContent=parts.map(part=>String(part).padStart(2,'0')).join(':');
  }
  const ticker=setInterval(tick,1000);
  signal.addEventListener('abort',()=>clearInterval(ticker),{once:true});

  async function send(suffix,value){
    if(busy)return;
    busy=true;
    const enabled=[...content.querySelectorAll('button:not([disabled])')];
    enabled.forEach(button=>{button.disabled=true;});
    feedback.textContent='Đang lưu…';
    try{
      await api(endpoint('continual-learning/sessions'+suffix),{method:'POST',
        headers:{'Content-Type':'application/json'},body:JSON.stringify(value),signal});
      feedback.textContent='Đã cập nhật phiên tự học.';
      await reload();
    }catch(error){
      if(!signal.aborted)feedback.textContent=error.message;
    }finally{
      enabled.forEach(button=>{button.disabled=false;});
      busy=false;
    }
  }

  function createForm(available){
    const profile=select(Object.entries(profileNames),{name:'profile','aria-label':'Hồ sơ tự học'},'BALANCED');
    const bounds=[
      ['minutes','Thời hạn phiên (phút)',60,1,10080],['gpu_minutes','Ngân sách GPU (phút)',30,0,10080],
      ['download_mib','Ngân sách truyền dữ liệu (MiB)',32,0,2048],['storage_mib','Ngân sách lưu trữ (MiB)',1024,0,262144],
      ['samples_per_source','Lượt tải tối đa mỗi nguồn',4,1,200],['max_rounds','Số vòng tối đa',1,1,14],
      ['max_experiments','Số thử nghiệm tối đa',0,0,14],
    ].map(([key,name,value,min,max])=>({key,name,input:h('input',{type:'number',name:key,value,min,max,required:true})}));
    const operations=Object.entries(operationNames).map(([key,name])=>({key,name,
      input:h('input',{type:'checkbox',name:key,checked:key==='collect'})}));
    const sources=Object.entries(sourceNames).map(([key,name])=>({key,name,
      input:h('input',{type:'checkbox',name:'source-'+key,disabled:!available.includes(key)})}));
    const auto=h('input',{type:'checkbox',name:'auto-promote'});
    const group=(legend,items)=>h('fieldset',{class:'session-fields'},h('legend',{},legend),
      h('div',{class:'session-checks'},items.map(({input,name})=>h('label',{class:'check'},input,name))));
    return h('details',{class:'session-setup'},h('summary',{},'Thiết lập phiên mới'),
      h('form',{class:'form-grid',autocomplete:'off',onsubmit:event=>{
        event.preventDefault();
        const ops=operations.filter(item=>item.input.checked).map(item=>item.key);
        const picked=sources.filter(item=>item.input.checked).map(item=>item.key);
        if(!ops.length){feedback.textContent='Chọn ít nhất một thao tác để cấp phép.';return;}
        if(!window.confirm('Cấp phép phiên tự học theo các giới hạn đã chọn?'))return;
        send('',{profile:profile.value,operations:ops,sources:picked,auto_promote:auto.checked,
          ...Object.fromEntries(bounds.map(({key,input})=>[key,input.valueAsNumber]))});
      }},
      h('div',{class:'builder-inputs'},field('Hồ sơ tự học',profile),bounds.map(({name,input})=>field(name,input))),
      group('Thao tác được phép',operations),group('Nguồn công khai còn được chính sách cho phép',sources),
      h('label',{class:'check'},auto,'Tự phát hành khi qua kiểm định và chính sách cho phép'),
      h('button',{type:'submit',class:'button primary'},'Cấp phép và bắt đầu')));
  }

  const formatMiB=bytes=>number(Math.round(bytes/1048576*10)/10);
  function update(data){
    const ledger=data.learning_sessions;
    if(!ledger){root.hidden=true;return;}
    const row=ledger.current;
    const open=row?.state==='ACTIVE'||row?.state==='PAUSED';
    const enabled=data.managed&&data.control?.mode!=='EMERGENCY_STOP';
    const sources=data.policy.acquisition_enabled?data.policy.acquisition_sources:[];
    remaining=row?.seconds_remaining??0;
    received=performance.now();
    const key=JSON.stringify([row,enabled,sources]);
    const stateKey=JSON.stringify([row?.id,row?.state,enabled,sources]);
    if(key===lastKey||(stateKey===lastState&&content.matches(':focus-within'))){tick();return;}
    lastKey=key;
    lastState=stateKey;
    clock=open?h('time',{class:'session-clock','aria-label':'Thời gian còn lại'}):null;
    const control=action=>send('/'+row.id+'/control',{action});
    const children=[
      h('div',{class:'session-header'},
        h('div',{},pill(stateNames[row?.state]||'Chưa có phiên được cấp phép',open?'cyan':''),
          row?h('p',{class:'subtle'},profileNames[row.spec.profile]+' · '+shortId(row.id)+' · Hết hạn '+dateText(row.expires_at)):null),
        clock),
      row?.stop_reason?h('p',{class:'subtle'},reasons[row.stop_reason]||row.stop_reason):null,
      open?h('dl',{class:'session-budget'},
        h('div',{},h('dt',{},'GPU đã dùng'),h('dd',{},number(Math.round(row.gpu_seconds/6)/10)+' / '+number(row.spec.gpu_minutes)+' phút')),
        h('div',{},h('dt',{},'Truyền dữ liệu đã dự trù'),h('dd',{},formatMiB(row.reserved_transfer_bytes)+' / '+number(row.spec.download_mib)+' MiB')),
        h('div',{},h('dt',{},'Dung lượng đã dự trù'),h('dd',{},formatMiB(row.reserved_storage_bytes)+' / '+number(row.spec.storage_mib)+' MiB')),
        h('div',{},h('dt',{},'Vòng đã tạo'),h('dd',{},number(row.rounds.length)+' / '+number(row.spec.max_rounds)))):null,
      open?h('p',{},'Được phép '+row.spec.operations.map(op=>operationNames[op]).join(', ')+'.'):null,
      open&&row.spec.sources.length?h('p',{},'Nguồn '+row.spec.sources.map(source=>sourceNames[source]).join(', ')+'.'):null,
      open?h('div',{class:'actions'},
        row.state==='ACTIVE'?btn('Tạm dừng phiên','pause',()=>control('pause')):
          btn('Tiếp tục phiên','play',()=>control('resume'),{disabled:!enabled}),
        btn('Kết thúc phiên','close',()=>{if(window.confirm('Kết thúc phiên và yêu cầu dừng tác vụ đang chạy?'))control('stop');})):null,
      !open&&enabled?createForm(sources):null,
      !enabled?h('p',{class:'subtle'},'Điều khiển phiên chỉ mở trên máy chủ có quyền quản lý và đã mở khóa chế độ khẩn cấp.'):null,
      ledger.history.length?h('details',{},h('summary',{},'Lịch sử cấp phép'),h('ul',{class:'session-history'},
        ledger.history.map(item=>h('li',{},dateText(item.started_at)+' · '+profileNames[item.spec.profile]+' · '+stateNames[item.state]+' · '+item.rounds.length+' vòng')))):null,
      feedback];
    content.replaceChildren(...children.filter(Boolean));
    tick();
  }
  return {root,update};
}
