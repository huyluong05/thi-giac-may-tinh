import {api} from './api.mjs';
import {defaultLimits, highConfidenceHint, number, requestOptions, validateFiles} from './helpers.mjs';
import {btn, check, field, h, heading, icon, iconBtn, link, megabytes, panel, pill, placeholder, resultLink, select, toast} from './ui.mjs';
import {renderResult} from './viewer.mjs';

const fileType='.jpg,.jpeg,.png,.webp,.bmp';
const sampleUrl='/studio-static/assets/sample.jpg';

export function detectionPage(host,ctx,batch){
  let entries=[], loadingFiles=false, sampling=false, sending=null, disposed=false, disposeResult=null,
    retryButton=null, message='', mode=ctx.preferences.listMode;
  const limits=ctx.settings||defaultLimits;
  const maximum=batch?limits.max_images:1;
  const fileInput=h('input',{type:'file',class:'sr-only',accept:fileType,multiple:batch,tabindex:'-1',
    'aria-label':batch?'Chọn nhiều ảnh':'Chọn ảnh',onchange:e=>{const files=[...e.target.files];e.target.value='';add(files);}});
  const output=h('div',{class:'result-output'});
  const queue=h('div',{class:'upload-queue'});
  const feedback=h('p',{class:'operation-message',role:'status','aria-live':'polite'});
  const processing=h('div',{class:'processing',hidden:true},h('span',{class:'spinner'}),h('span',{},'Đang chờ máy chủ xử lý ảnh…'));
  const uploadButton=btn('Chọn ảnh','upload',()=>fileInput.click(),{id:'choose-images',className:'button primary'});
  const sampleButton=btn('Dùng ảnh mẫu','image',async()=>{
    if(loadingFiles||sampling||sending)return;
    sampling=true;refresh();
    try{
      const response=await fetch(sampleUrl,{signal:ctx.signal});
      if(!response.ok)throw new Error('Không tải được ảnh mẫu.');
      const file=new File([await response.blob()],'asset-studio-sample.jpg',{type:'image/jpeg'});
      await add([file]);
    }catch(error){if(!disposed){message=error.message;refresh();}}
    finally{sampling=false;if(!disposed)refresh();}
  });
  const browse=h('div',{class:'dropzone'},h('span',{class:'drop-icon'},icon('upload',25)),
    h('strong',{},batch?'Kéo và thả nhiều ảnh vào đây':'Kéo và thả ảnh vào đây'),
    h('p',{},'JPG, PNG, WebP hoặc BMP · tối đa '+megabytes(limits.max_file_bytes)+' mỗi ảnh'),
    h('div',{class:'actions'},uploadButton,sampleButton));
  const listToggle=select([['grid','Lưới'],['list','Danh sách']],{'aria-label':'Kiểu hiển thị ảnh',
    onchange:e=>{mode=e.target.value;ctx.save({listMode:mode});refresh();}},mode);
  const confidence=h('input',{id:'confidence',type:'number',min:0,max:100,step:1,value:Math.round(ctx.preferences.confidence*100)});
  const iou=h('input',{type:'number',min:0,max:100,step:1,value:Math.round(ctx.preferences.iou*100)});
  const profile=select([['fast','Nhanh'],['balanced','Cân bằng'],['accuracy','Kiểm tra kỹ']],
    {name:'profile'},ctx.preferences.detail?'accuracy':'fast');
  const dedup=check('Gộp đối tượng trùng giữa các ảnh',ctx.preferences.deduplicate);
  const hint=h('p',{class:'subtle'},'Điểm tin cậy áp dụng cho từng dự đoán.');
  const title=h('input',{maxlength:100,placeholder:'Ví dụ: Phòng làm việc tầng 2'});
  const note=h('textarea',{maxlength:500,rows:2,placeholder:'Vị trí, thời gian hoặc điều cần kiểm tra'});
  confidence.addEventListener('input',()=>{hint.textContent=highConfidenceHint(confidence.valueAsNumber/100)||'Điểm tin cậy áp dụng cho từng dự đoán.';});
  const submit=h('button',{type:'submit',class:'button primary run-button'},icon('scan',18),batch?'Chạy kiểm kê':'Nhận diện ảnh');
  const cancel=btn('Ngừng chờ','close',()=>{sending?.abort();},{hidden:true});
  const clear=btn('Bỏ tất cả',null,()=>{
    release(entries);entries=[];message='';queueChanged();uploadButton.focus();
  });
  const info=h('div',{class:'queue-summary','aria-live':'polite'});
  const controls=h('div',{class:'queue-toolbar'},info,h('div',{class:'actions'},listToggle,clear));
  const advanced=h('div',{class:'form-grid'},
    h('div',{class:'form-columns'},field('Ngưỡng tin cậy (%)',confidence),field('Ngưỡng IoU (%)',iou)),
    hint,h('div',{class:'option-stack'},field('Chế độ nhận diện',profile),
      h('p',{class:'subtle'},'Cân bằng kiểm tra ảnh có dấu hiệu không chắc chắn. Kiểm tra kỹ dò thêm vùng ảnh nhỏ và có thể mất nhiều thời gian.'),
      batch?dedup:null,
      batch?h('p',{class:'subtle'},'Gộp trùng ước lượng đối tượng xuất hiện ở nhiều góc chụp. Đối chiếu lại khi có tài sản giống nhau.'):null),
    ctx.kind!=='user'?h('p',{class:'subtle'},'Cỡ suy luận cấu hình '+(Number.isFinite(ctx.settings?.image_size)?ctx.settings.image_size+' px':'chưa tải được')+
      (ctx.settings?.device?' · '+ctx.settings.device.toUpperCase():'')):null);
  const form=h('form',{id:'upload-form',class:'form-grid',onsubmit:run},
    batch?h('div',{class:'form-grid'},field('Tên lượt kiểm kê',title),field('Ghi chú',note)):null,
    ctx.kind==='user'?h('details',{class:'portal-details'},h('summary',{},'Tùy chọn nhận diện'),advanced):advanced,
    h('div',{class:'actions'},submit,cancel),processing,feedback);
  const intake=panel(batch?'Ảnh kiểm kê':'Ảnh đầu vào',
    batch?'Tối đa '+maximum+' ảnh trong một yêu cầu. Tổng dung lượng '+megabytes(limits.max_request_bytes)+'.':'Thêm ảnh để kiểm tra từng đối tượng.',
    h('div',{class:'upload-body'},fileInput,browse,controls,queue));
  const config=panel('Cấu hình nhận diện','Điều chỉnh trước khi chạy.',h('div',{class:'form-body'},form));
  host.replaceChildren(heading(batch?'Kiểm kê tài sản':'Nhận diện ảnh',
    batch?'Nhận diện trên nhiều ảnh và tổng hợp số lượng theo lớp.':'Kiểm tra nhận diện 10 lớp đối tượng trên một ảnh.',
    [link('Lịch sử','history','#history'),batch&&ctx.kind==='user'?link('Dùng camera','camera','#camera'):null].filter(Boolean)),
    ctx.kind==='user'?h('ol',{class:'portal-steps'},(batch?['Tạo lượt kiểm kê','Thêm ảnh','Nhận diện','Đối chiếu và xuất']:['Chọn ảnh','Nhận diện','Xem kết quả']).map(step=>h('li',{},step))):null,
    h('div',{class:'intake-grid'},intake,config),output);
  output.replaceChildren(panel('Kết quả nhận diện',null,placeholder('Chưa có kết quả','Chọn ảnh và chạy nhận diện để xem các vùng phát hiện.',[],'scan')));

  for(const type of ['dragover','dragenter','dragleave','drop'])browse.addEventListener(type,event=>{
    event.preventDefault();
    if(type==='dragleave'&&browse.contains(event.relatedTarget))return;
    browse.classList.toggle('dragging',type==='dragover'||type==='dragenter');
    if(type==='drop'&&!sending&&!sampling)add([...event.dataTransfer.files]);
  });
  async function add(files){
    if(disposed||!files.length||sending||loadingFiles)return;
    const added=[];
    try{
      validateFiles(batch?[...entries.map(item=>item.file),...files]:files,limits,maximum);
      loadingFiles=true;message='Đang đọc thông tin ảnh…';refresh();
      for(const file of files){
        if(disposed)break;
        const url=URL.createObjectURL(file);
        const metadata=new Image();metadata.src=url;
        try{
          await metadata.decode();
          const width=metadata.naturalWidth,height=metadata.naturalHeight;
          if(!width||!height||width*height>limits.max_pixels)throw new Error('Kích thước vượt giới hạn');
          added.push({file,url,width,height});
        }catch{
          URL.revokeObjectURL(url);
          throw new Error('Không thể thêm '+file.name+'. Hãy kiểm tra định dạng và giới hạn '+number(limits.max_pixels)+' pixel.');
        }
      }
      if(disposed){release(added);return;}
      if(!batch)release(entries);
      entries=batch?[...entries,...added]:added;
      message='';
      queueChanged();
    }catch(error){release(added);message=error.message;}
    finally{loadingFiles=false;if(!disposed)refresh();}
  }
  function release(items){items.forEach(item=>URL.revokeObjectURL(item.url));}
  function queueChanged(){
    if(retryButton){
      retryButton.closest('section')?.remove();retryButton=null;
    }
    queue.replaceChildren(...entries.map((item,index)=>h('article',{class:'upload-item'},
      h('img',{src:item.url,alt:'',loading:'lazy',draggable:'false'}),
      h('div',{class:'upload-title'},h('strong',{title:item.file.name},item.file.name),
        h('small',{},item.width+' × '+item.height+' · '+megabytes(item.file.size))),
      iconBtn('Bỏ '+item.file.name,'close',()=>{
        release(entries.splice(index,1));message='';queueChanged();uploadButton.focus();
      }))));
    refresh();
  }
  function refresh(){
    const busy=Boolean(sending), waiting=busy||loadingFiles||sampling;
    confidence.disabled=iou.disabled=title.disabled=note.disabled=busy;
    fileInput.disabled=uploadButton.disabled=sampleButton.disabled=waiting;
    profile.disabled=dedup.querySelector('input').disabled=busy;
    submit.disabled=waiting||entries.length===0;
    if(retryButton)retryButton.disabled=submit.disabled;
    cancel.hidden=!busy;processing.hidden=!busy;
    controls.hidden=!entries.length;clear.disabled=waiting;
    for(const button of queue.querySelectorAll('button'))button.disabled=waiting;
    form.setAttribute('aria-busy',String(busy));
    feedback.textContent=message;
    feedback.classList.toggle('error-text',Boolean(message)&&!busy&&!loadingFiles);
    info.textContent=number(entries.length)+' / '+maximum+' ảnh · '+megabytes(entries.reduce((total,item)=>total+item.file.size,0));
    queue.classList.toggle('list-mode',mode==='list');
  }
  async function run(event){
    event.preventDefault();
    if(sending||loadingFiles||sampling||!entries.length)return;
    message='';
    try{
      const options={confidence:confidence.valueAsNumber/100,iou:iou.valueAsNumber/100,
        profile:profile.value,deduplicate:batch&&dedup.querySelector('input').checked,
        kind:batch?'inventory':'detection',limits};
      const request=requestOptions(entries.map(item=>item.file),options);
      if(batch){request.body.append('title',title.value.trim());request.body.append('note',note.value.trim());}
      sending=new AbortController();refresh();
      const job=await api(request.url,{method:'POST',body:request.body,signal:sending.signal});
      if(disposed)return;
      disposeResult?.();retryButton=null;
      disposeResult=renderResult(output,job,ctx);
      output.prepend(h('div',{class:'saved-result'},pill('Đã lưu vào lịch sử','green'),link('Mở chi tiết','arrow',resultLink(job.id))));
      if(job.raw_total===0&&job.options.confidence>.25){
        retryButton=btn('Thử lại ở 25%','refresh',()=>{confidence.value=25;confidence.dispatchEvent(new Event('input'));form.requestSubmit();});
        output.prepend(panel('Chưa phát hiện ở ngưỡng '+Math.round(job.options.confidence*100)+'%',null,
          h('p',{class:'panel-body'},'Thử lại với ngưỡng tin cậy 25% nếu ảnh có đối tượng cần tìm.'),
          [retryButton]));
      }
      ctx.refreshMetadata();
      toast((batch?'Đã kiểm kê':'Đã nhận diện')+' '+number(job.number_of_images)+' ảnh.');
      output.scrollIntoView({block:'start'});
    }catch(error){
      if(!disposed)message=error.name==='AbortError'?'Đã ngừng chờ trên trình duyệt. Nếu xử lý xong, kết quả sẽ xuất hiện trong Lịch sử.':error.message;
    }finally{sending=null;if(!disposed)refresh();}
  }
  refresh();
  if(ctx.params.get('sample')==='1')sampleButton.click();
  return ()=>{disposed=true;sending?.abort();disposeResult?.();release(entries);entries=[];};
}
