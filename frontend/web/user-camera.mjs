import {api,endpoint} from './api.mjs';
import {cameraError,frameForm,paintFrame,releaseStream,sameFrame,snapshot,validateVideoFile,videoSource} from './camera-media.mjs';
import {defaultLimits,requestOptions} from './helpers.mjs';
import {btn,field,h,heading,label,link,panel,resultLink,select} from './ui.mjs';

export function userCamera(host,ctx){
  const devices=navigator.mediaDevices;
  const limits=ctx.settings||defaultLimits;
  let stream, interval, controller, videoURL, videoRef, generation=0, opening=false, saving=false, savedFrames=[], latest=null;
  const video=h('video',{autoplay:true,muted:true,playsinline:true,'aria-label':'Camera trực tiếp'});
  video.muted=true;
  const canvas=h('canvas',{hidden:true,'aria-label':'Khung camera và vùng nhận diện',role:'img'});
  const message=h('p',{role:'status'},'Camera đang tắt.');
  const response=h('div',{role:'status',class:'camera-detected'});
  const queue=h('p',{role:'status'},'Chưa chụp ảnh.');
  const issued=h('div',{class:'actions'});
  const choices=select([['','Camera mặc định']],{'aria-label':'Chọn camera'});
  const title=h('input',{maxlength:100,placeholder:'Tên lượt kiểm kê'});
  const note=h('textarea',{maxlength:500,rows:3});
  const open=btn('Mở camera','camera',start,{className:'button primary',disabled:!devices?.getUserMedia});
  const clip=h('input',{type:'file',accept:'.mp4,.m4v,.webm,.ogv,.mov',onchange:playClip});
  const close=btn('Tắt camera','close',()=>reset('Camera đang tắt.'),{disabled:true});
  const capture=btn('Chụp ảnh','image',take,{disabled:true});
  const save=btn('Kiểm kê ảnh đã chụp','scan',inventory,{className:'button primary',disabled:true});
  const clear=btn('Bỏ ảnh đã chụp','close',()=>{savedFrames=[];sync();},{disabled:true});
  const stage=h('div',{class:'user-video'},video,canvas);
  host.replaceChildren(heading('Nhận diện camera','Di chuyển chậm và đưa camera đến gần khi vật thể quá nhỏ.',
    [link('Dùng ảnh có sẵn','upload','#detect'),link('Quyền riêng tư','settings','#privacy')]),
    h('div',{class:'portal-grid camera-layout'},
      panel('Khung camera',null,h('div',{},stage,h('div',{class:'panel-body form-grid'},field('Camera',choices),
        field('Video lưu trên máy',clip),h('div',{class:'actions'},open,close,capture),message,response))),
      panel('Lượt kiểm kê','Ảnh chụp sẽ được lưu khi bạn chọn kiểm kê.',h('div',{class:'panel-body form-grid'},
        field('Tên lượt kiểm kê',title),field('Ghi chú',note),queue,h('div',{class:'actions'},save,clear),issued))));
  if(!devices?.getUserMedia)message.textContent='Hãy mở Asset Studio bằng HTTPS hoặc địa chỉ localhost để sử dụng camera.';
  function sync(){
    const playing=Boolean(stream||videoURL);
    open.disabled=opening||playing||!devices?.getUserMedia;
    close.disabled=!opening&&!playing;
    const stopLabel=videoURL?'Dừng video':'Tắt camera';
    close.lastChild.textContent=stopLabel;
    close.title=stopLabel;
    choices.disabled=opening||playing;
    clip.disabled=opening||playing;
    capture.disabled=!playing||!latest||saving||savedFrames.length>=limits.max_images;
    save.disabled=!savedFrames.length||saving;
    clear.disabled=save.disabled;
    queue.textContent=savedFrames.length?savedFrames.length+' / '+limits.max_images+' ảnh đã chụp':'Chưa chụp ảnh.';
  }
  function reset(reason){
    generation++;clearTimeout(interval);controller?.abort();controller=null;opening=false;
    releaseStream(stream);stream=null;video.srcObject=null;latest=null;
    video.pause();
    if(videoURL){
      video.removeAttribute('src');video.load();URL.revokeObjectURL(videoURL);
      videoURL=null;videoRef=null;
    }
    clip.value='';
    canvas.width=0;canvas.height=0;canvas.hidden=true;video.hidden=false;
    response.replaceChildren();message.textContent=reason;sync();
  }
  async function playClip(){
    const file=clip.files?.[0];
    if(!file)return;
    const version=++generation;
    opening=true;message.textContent='Đang mở video…';sync();
    try{
      const chosen=validateVideoFile(file);
      const source=await videoSource(chosen);
      if(ctx.signal.aborted||generation!==version)return;
      videoRef=source;videoURL=URL.createObjectURL(chosen);video.src=videoURL;
      video.addEventListener('ended',()=>{if(version===generation)reset('Đã xem hết video.');},{once:true,signal:ctx.signal});
      await video.play();
      if(generation===version&&!ctx.signal.aborted){
        opening=false;message.textContent='Đang đọc khung hình từ video.';sync();scan(version);
      }
    }catch(error){if(generation===version&&!ctx.signal.aborted)reset(cameraError(error));}
  }
  async function listDevices(){
    try{
      const selected=choices.value;
      const cameras=(await devices.enumerateDevices()).filter(item=>item.kind==='videoinput'&&item.deviceId);
      if(ctx.signal.aborted)return;
      choices.replaceChildren(new Option('Camera mặc định',''),...cameras.map((item,i)=>new Option(item.label||'Camera '+(i+1),item.deviceId)));
      if([...choices.options].some(option=>option.value===selected))choices.value=selected;
    }catch{ /* The default camera can still work if device enumeration fails. */ }
  }
  async function start(){
    const version=++generation;
    opening=true;message.textContent='Đang mở camera…';sync();
    try{
      const next=await devices.getUserMedia({video:choices.value?{deviceId:{exact:choices.value}}:{facingMode:{ideal:'environment'}},audio:false});
      if(ctx.signal.aborted||generation!==version){releaseStream(next);return;}
      stream=next;
      for(const track of next.getVideoTracks())track.addEventListener('ended',()=>reset('Camera đã ngắt kết nối.'),{once:true});
      video.srcObject=next;await video.play();
      if(ctx.signal.aborted||generation!==version)return;
      opening=false;message.textContent='Camera đang hoạt động.';sync();listDevices();scan(version);
    }catch(error){if(generation===version&&!ctx.signal.aborted)reset(cameraError(error));}
  }
  async function scan(version){
    let delay=videoURL?2000:1000;
    let frame;
    try{
      frame=await snapshot(video,version,limits.max_pixels);
      if(frame&&generation===version){
        controller=new AbortController();
        const body=frameForm(frame);
        if(videoRef)body.append('video_ref',videoRef);
        body.append('confidence',String(ctx.preferences.confidence));
        const result=await api(endpoint('camera/frames'),{method:'POST',body,
          signal:AbortSignal.any([controller.signal,ctx.signal,AbortSignal.timeout(12000)])});
        if(!sameFrame(result,frame,generation)||ctx.signal.aborted)return;
        const list=Object.entries(result.detections.reduce((counts,hit)=>{
          counts[hit.class_name]=(counts[hit.class_name]||0)+1;return counts;
        },{}));
        paintFrame(canvas,frame,result.detections);
        canvas.hidden=false;video.hidden=true;latest=frame.blob;
        response.replaceChildren(h('span',{},list.length?list.map(([name,count])=>label(name)+' '+count).join(' · '):'Chưa thấy tài sản trong khung.'));
        message.textContent=videoRef?'Đang nhận diện khung hình video.':'Camera đang nhận diện.';
        delay=Math.max(delay,result.min_delay_ms||0);
        sync();
      }
    }catch(error){
      if(generation===version&&!ctx.signal.aborted){
        message.textContent=error.code==='camera_cpu_required'?'Bạn có thể chụp ảnh rồi chạy kiểm kê. Nhận diện trực tiếp cần chế độ CPU.':
          error.name==='TimeoutError'?'Nhận diện khung hình quá lâu. Đang thử lại.':error.message;
        canvas.hidden=true;video.hidden=false;latest=frame?.blob||null;response.replaceChildren();sync();
        delay=3000;
      }
    }finally{
      if(generation===version&&!ctx.signal.aborted&&(stream||videoURL))interval=setTimeout(()=>scan(version),delay);
    }
  }
  function take(){
    if(!latest||savedFrames.length>=limits.max_images)return;
    savedFrames.push(new File([latest],'camera-'+Date.now()+'.jpg',{type:'image/jpeg'}));
    message.textContent='Đã chụp ảnh vào lượt kiểm kê.';
    sync();
  }
  async function inventory(){
    if(saving||!savedFrames.length)return;
    saving=true;sync();issued.replaceChildren(h('p',{role:'status'},'Đang kiểm kê ảnh…'));
    try{
      const request=requestOptions(savedFrames,{kind:'inventory',confidence:ctx.preferences.confidence,
        deduplicate:ctx.preferences.deduplicate,limits});
      request.body.append('source','camera');request.body.append('title',title.value.trim());request.body.append('note',note.value.trim());
      const result=await api(request.url,{method:'POST',body:request.body,signal:ctx.signal});
      if(ctx.signal.aborted)return;
      savedFrames=[];
      issued.replaceChildren(h('p',{role:'status'},'Đã lưu '+result.number_of_images+' ảnh.'),link('Xem kết quả','arrow',resultLink(result.id)));
    }catch(error){if(!ctx.signal.aborted)issued.replaceChildren(h('p',{class:'error-text',role:'status'},error.message));}
    finally{saving=false;sync();}
  }
  if(devices)listDevices();
  window.addEventListener('pagehide',()=>reset('Camera đang tắt.'),{signal:ctx.signal});
  document.addEventListener('visibilitychange',()=>{if(document.hidden&&(stream||videoURL))reset('Đã dừng nguồn khi chuyển tab.');},{signal:ctx.signal});
  return ()=>reset('Camera đang tắt.');
}
