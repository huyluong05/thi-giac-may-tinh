import {api,ApiError,endpoint} from './api.mjs';
import {number,percent} from './helpers.mjs';
import {btn,check,field,h,heading,icon,label,link,megabytes,panel,pill,select,tag} from './ui.mjs';
import {cameraError,cameraID,cameraSource,frameForm,paintFrame,releaseStream,sameFrame,snapshot,validateVideoFile,videoSource} from './camera-media.mjs';
import {collectionActions,conditionLabel,conditions,purposeLabels,reasonLabel,sessionLabel} from './camera-labels.mjs';

const path=(suffix)=>endpoint('camera/'+suffix);
const post=(path,body,options={})=>api(path,{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify(body),signal:AbortSignal.timeout(12000),...options});
const messageText=key=>reasonLabel[key]||key;
const uncertain=error=>['TimeoutError','SyntaxError','TypeError'].includes(error.name)||
  (error instanceof ApiError&&(error.status===0||[500,502,503,504].includes(error.status)));
const collectionLimits=new Set(['camera_attempt_limit','camera_storage_limit','camera_low_disk']);

export function cameraPage(host,ctx){
  let config=null,stream=null,source='',session=null,timer=null,request=null;
  let clip=null,clipUrl=null,mediaTime=null,lastSampledPosition=null;
  let generation=0,started=false,opening=false,acting=false,busy=false,alive=true,paused=false;
  let manual=null,startRequest=null,sessionRevision=0,autoBlocked=false;
  let nextCapture=0,nextInference=0,videoCallback=null,lastAnalysis=0,previewRate=null,analysisRate=null,latency=null;
  let pipelineLatency=null,apiLatency=null,byPurpose=null,versionBlocked=null;
  const completed=new Set(),skipped=new Set();
  const device=select([['','Camera mặc định']],{'aria-label':'Thiết bị camera'});
  const facing=select([['environment','Ưu tiên camera sau'],['user','Ưu tiên camera trước']],{'aria-label':'Hướng camera'},'environment');
  const sourceType=select([['camera','Webcam hoặc camera thiết bị'],['video','Video cục bộ']],{onchange:sourceChanged},'camera');
  const localFile=h('input',{type:'file',accept:'.mp4,.m4v,.webm,.ogv,.mov,video/*',onchange:chooseVideo});
  const videoPicker=field('Tệp video',localFile);
  const deviceField=field('Thiết bị',device);
  const facingField=field('Hướng camera khi chọn mặc định',facing);
  const video=h('video',{autoplay:true,muted:true,playsinline:true,'aria-label':'Luồng camera trực tiếp'});video.muted=true;
  const output=h('canvas',{hidden:true,'aria-label':'Frame đã phân tích với bounding box'});
  const empty=h('div',{class:'camera-empty'},icon('scan',27),h('span',{},'Kết quả xuất hiện sau khi xử lý một frame.'));
  const videoEmptyText=h('span',{},'Camera đang tắt.');
  const videoEmpty=h('div',{class:'camera-empty'},icon('image',28),videoEmptyText);
  const feedTitle=h('figcaption',{},'Trực tiếp');
  const status=h('p',{class:'camera-status',role:'status'},'Đang tải cấu hình camera…');
  const resultText=h('div',{class:'camera-objects',role:'status'});
  const metrics=h('div',{class:'camera-metrics'});
  const sessionSummary=h('div',{class:'camera-session-summary',role:'status'});
  const sessionNotice=h('p',{class:'camera-session-notice',role:'status'});
  const sampleReport=h('div',{class:'camera-sample-report',role:'status'});
  const setup=h('div',{class:'camera-setup'});
  const limits=h('p',{class:'subtle'});
  const info=h('p',{class:'subtle'});
  const mode=select([['normal','Nhận diện trực tiếp'],['guided','Thu thập có hướng dẫn'],['smart','Thu thập thông minh']],{onchange:()=>refresh()},'normal');
  const target=select([['','Chọn lớp mục tiêu'],...ctx.classes.map(c=>[c.id,label(c.name)])],{onchange:resetGuidance});
  const condition=select([['','Chưa xác nhận'],...conditions.map(([key,title])=>[key,title])],{onchange:updateGuidance});
  const hint=select([['object','Quan sát tài sản'],['missed','Tôi xác nhận model bỏ sót'],['wrong_class','Tôi xác nhận model nhầm lớp'],['background','Ứng viên ảnh nền']]);
  const name=h('input',{maxlength:80,placeholder:'Ví dụ Khu làm việc A'});
  const asset=h('input',{maxlength:80,placeholder:'Ví dụ TU-PHONG-A-01'});
  const split=select(Object.entries(purposeLabels),{onchange:resetGuidance});
  const location=h('input',{maxlength:100,placeholder:'Ví dụ phòng A, khu 2'});
  const recommendations=h('div',{class:'form-grid',hidden:true});
  const adaptiveTip=h('p',{class:'subtle',hidden:true,role:'status'});
  const consent=check('Tôi có quyền ghi hình và lưu ảnh cho phiên này',false,()=>refresh());
  const captureOnly=check('Chỉ chụp ảnh · xử lý nhãn sau',false,()=>{
    if(captureOnly.querySelector('input').checked)request?.abort();
    updateMetrics();refresh();schedule();
  });
  const confidence=h('input',{type:'number',min:0,max:100,step:1,value:Math.round(ctx.preferences.confidence*100)});
  const tips=h('div',{class:'camera-tips'});
  const guidance=h('div',{class:'camera-guidance'},field('Góc hoặc điều kiện đã xác nhận',condition),tips);
  const tuning=h('details',{class:'viewer-options'},h('summary',{},'Ngưỡng chất lượng, tốc độ lấy mẫu và trọng số'));
  const configFields=h('div',{class:'camera-config-fields'});
  tuning.append(configFields);
  const configInputs=new Map();
  const start=btn('Bật camera','image',()=>sourceType.value==='video'?openVideo():openCamera(),{className:'button primary'});
  const stop=btn('Tắt camera','close',()=>stopCamera(sourceType.value==='video'?'Đã đóng video.':'Đã tắt camera.'));
  const pause=btn('Tạm dừng nhận diện','pulse',()=>{
    paused=!paused;
    if(paused)request?.abort();
    refresh();
    schedule();
  });
  const begin=btn('Bắt đầu phiên','plus',startSession,{className:'button primary'});
  const end=btn('Kết thúc phiên','close',()=>control('end'));
  const hold=btn('Tạm dừng phiên','pause',()=>control(session?.state==='paused'?'resume':'pause'));
  const capture=btn('Chụp và lưu ảnh','image',()=>{
    if(!active()||session.state!=='active'||acting)return;
    manual={sessionId:session.id,condition:condition.value,hint:hint.value};
    refresh();schedule(0);
  },{className:'button primary'});
  const auto=btn('Bắt đầu lấy mẫu tự động','pulse',()=>control(session?.auto_enabled&&!autoBlocked?'disable_auto':'enable_auto'));

  video.hidden=true;
  setup.append(h('div',{class:'form-columns'},field('Tên phiên',name),field('Mã tài sản vật lý',asset),field('Lớp mục tiêu',target),
    field('Tình huống',hint),field('Tập thu thập',split),field('Địa điểm',location)),guidance,tuning,consent,
    h('div',{class:'actions camera-controls'},begin,hold,end,capture,auto),sessionSummary,sessionNotice,sampleReport);
  const view=panel('Khung hình đầu vào','Xem nguồn trực tiếp hoặc video và frame đã phân tích.',
    h('div',{class:'camera-panel-body'},h('div',{class:'camera-pictures'},
      h('figure',{},feedTitle,h('div',{class:'camera-surface'},video,videoEmpty)),
      h('figure',{},h('figcaption',{},'Frame đã phân tích'),h('div',{class:'camera-surface'},output,empty))),
      resultText,metrics,status));
  const controlPanel=panel('Thiết lập nguồn',null,h('div',{class:'panel-body form-grid'},
    field('Nguồn hình ảnh',sourceType),deviceField,facingField,videoPicker,h('div',{class:'actions'},start,stop),
    field('Chế độ',mode),field('Tin cậy (%)',confidence),captureOnly,pause,info));
  host.replaceChildren(heading('Camera Learning Studio','Nhận diện qua camera và thu thập mẫu thực tế để kiểm duyệt.',
    [link('Tiến độ thu thập','database','#camera-data'),link('Gán nhãn ảnh','scan','#annotation')]),
    h('div',{class:'camera-grid'},view,controlPanel),
    panel('Phiên thu thập','Ghi ảnh gốc vào kho mẫu khi bạn tạo phiên và chụp hoặc bật lấy mẫu tự động.',
      h('div',{class:'panel-body form-grid'},recommendations,limits,setup)));

  const active=()=>session&&session.state!=='ended';
  const running=()=>Boolean((stream||clipUrl)&&started&&alive);
  const inferAllowed=()=>config?.cpu_inference&&!captureOnly.querySelector('input').checked&&!paused&&
    (!versionBlocked||versionBlocked!==session?.id||session?.state!=='active');
  function refresh(){
    const live=running(), collecting=active(), autoActive=Boolean(collecting&&session.auto_enabled&&!autoBlocked);
    const isFile=sourceType.value==='video';
    mode.disabled=Boolean(collecting)||acting;
    setup.hidden=mode.value==='normal';
    sourceType.disabled=live||opening||acting||Boolean(collecting);
    device.disabled=sourceType.disabled;
    facing.disabled=device.disabled;
    deviceField.hidden=facingField.hidden=isFile;
    videoPicker.hidden=!isFile;localFile.disabled=sourceType.disabled;
    const startText=isFile?'Mở video':'Bật camera',stopText=isFile?'Đóng video':'Tắt camera';
    if(start.textContent!==startText)start.replaceChildren(icon('image',17),startText);
    if(stop.textContent!==stopText)stop.replaceChildren(icon('close',17),stopText);
    start.disabled=live||opening||acting||Boolean(collecting)||!config||(isFile&&!clip);
    stop.disabled=!live&&!opening;
    pause.disabled=!live||!config?.cpu_inference||captureOnly.querySelector('input').checked;
    pause.textContent=paused?'Tiếp tục nhận diện':'Tạm dừng nhận diện';
    pause.setAttribute('aria-pressed',String(paused));
    captureOnly.querySelector('input').disabled=Boolean(config&&!config.cpu_inference);
    begin.hidden=Boolean(collecting);
    begin.disabled=!live||acting||!consent.querySelector('input').checked;
    for(const input of [name,asset,target,split,location,consent.querySelector('input'),...configInputs.values()])input.disabled=Boolean(collecting)||acting;
    for(const button of recommendations.querySelectorAll('button'))button.disabled=Boolean(collecting)||acting;
    guidance.hidden=mode.value==='normal';
    hold.hidden=end.hidden=capture.hidden=!collecting;
    hold.disabled=acting;
    hold.textContent=session?.state==='paused'?'Tiếp tục phiên':'Tạm dừng phiên';
    end.disabled=acting;
    capture.disabled=!live||session?.state!=='active'||manual||acting;
    auto.hidden=mode.value!=='smart'||!collecting;
    auto.disabled=!live||acting||session?.state!=='active';
    auto.textContent=autoActive?'Dừng lấy mẫu tự động':'Bắt đầu lấy mẫu tự động';
    auto.setAttribute('aria-pressed',String(autoActive));
    info.textContent=config?.cpu_inference?
      (captureOnly.querySelector('input').checked?'Chỉ lưu ảnh đã chọn. Các ảnh được đưa vào hàng đợi chưa gán nhãn.':'Suy luận CPU, một frame mỗi lần. Luồng tự giảm tốc khi suy luận chậm.'):
      'Máy chủ hiện chưa chạy ở chế độ CPU. Bạn vẫn có thể thu thập ảnh để xử lý nhãn sau.';
    if(session){
      const autoState=!autoActive?'Lấy mẫu tự động tắt':clipUrl&&video.paused?'Chờ phát video':'Đang lấy mẫu và lưu ảnh';
      const parts=[h('strong',{},session.name),pill(sessionLabel[session.state],session.state==='active'?'green':''),
        session.collection_split?pill(purposeLabels[session.collection_split]):null,
        pill(autoState),pill(number(session.frames_processed)+' frame đã xử lý'),
        pill(number(session.saved)+' ảnh đã lưu'),pill(number(session.rejected_attempts)+' lần loại'),
        pill(number(session.near_duplicates)+' gần trùng'),pill(number(session.exact_duplicates)+' trùng hoàn toàn'),
        pill(number(session.pending)+' chờ duyệt')];
      sessionSummary.replaceChildren(...parts.filter(Boolean));
    }else sessionSummary.replaceChildren();
  }
  function sourceChanged(){
    const isFile=sourceType.value==='video';
    feedTitle.textContent=isFile?'Video cục bộ':'Trực tiếp';
    video.setAttribute('aria-label',isFile?'Video cục bộ đã chọn':'Luồng camera trực tiếp');
    videoEmptyText.textContent=isFile?'Chọn video để bắt đầu.':'Camera đang tắt.';
    status.textContent=isFile?'Tệp video được mở tại trình duyệt. Chỉ frame lấy mẫu được gửi tới API.':'Camera đang tắt.';
    updateMetrics();refresh();
  }
  function chooseVideo(){
    clip=null;
    const file=localFile.files[0];
    if(file){
      try{clip=validateVideoFile(file);status.textContent='Đã chọn '+clip.name+'.';}
      catch(error){localFile.value='';status.textContent=error.message;}
    }
    refresh();
  }
  function updateMetrics(){
    const resolution=video.videoWidth?video.videoWidth+' × '+video.videoHeight:'—';
    const rate=value=>Number.isFinite(value)?value.toFixed(1)+' FPS':'—';
    const timing=value=>inferAllowed()&&Number.isFinite(value)?number(Math.round(value))+' ms':'—';
    const playback=video.getVideoPlaybackQuality?.();
    const dropped=playback?.totalVideoFrames>0?percent(playback.droppedVideoFrames/playback.totalVideoFrames):'—';
    metrics.replaceChildren(...[
      ['Độ phân giải',resolution],[sourceType.value==='video'?'Video':'Camera',rate(previewRate)],['Phân tích',inferAllowed()?rate(analysisRate):'—'],
      ['Suy luận máy chủ',timing(latency)],['Yêu cầu API',timing(apiLatency)],
      ['Frame đến kết quả',timing(pipelineLatency)],['Frame trình duyệt bỏ',dropped]
    ].map(([key,value])=>h('div',{},h('small',{},key),h('strong',{class:'numeric'},value))));
  }
  function resetGuidance(){
    completed.clear();skipped.clear();condition.value='';updateGuidance();
  }
  function updateGuidance(){
    const step=conditions.find(([key])=>key===condition.value);
    const record=target.value===''?null:byPurpose?.[split.value]?.[target.value];
    const observed=new Set([...(record?.conditions||[]),...completed]);
    const suggested=conditions.find(([key])=>!observed.has(key)&&!skipped.has(key));
    tips.replaceChildren(step?h('p',{},step[2]):mode.value==='guided'&&suggested?
      h('p',{},suggested[1]+' · '+suggested[2]+' Chọn mục này khi bạn đã kiểm tra góc chụp.'):
      h('p',{},'Chọn điều kiện khi bạn có thể xác nhận trực tiếp.'));
    if(mode.value!=='guided')return;
    const next=btn('Bỏ qua điều kiện','arrow',()=>{
      const skippedKey=condition.value||suggested?.[0];
      if(skippedKey)skipped.add(skippedKey);
      condition.value='';
      updateGuidance();
    },{disabled:!condition.value&&!suggested});
    tips.append(h('div',{class:'actions'},pill(observed.size+' / '+conditions.length+' điều kiện đã khai báo','blue'),
      skipped.size?pill(skipped.size+' đã bỏ qua'):null,next));
    if(record)tips.append(h('p',{class:'subtle'},number(record.useful)+' ảnh đại diện · '+number(record.approved)+' đã duyệt · '+
      number(record.physical_assets)+' tài sản có mã · '+number(record.near_duplicates)+' lượt gần trùng'),
    h('p',{class:'subtle'},observed.size?'Đã thu: '+[...observed].map(key=>conditionLabel[key]||key).join(', '):
      'Chưa có góc được ghi nhận cho lớp này trong tập đã chọn.'));
  }
  function buildSettings(){
    configInputs.clear();configFields.replaceChildren();
    for(const [key,title,min,max,step] of [
      ['min_side','Cạnh ngắn tối thiểu (px)',64,720,1],['blur_floor','Ngưỡng mờ nặng',0,150,1],
      ['brightness_floor','Độ sáng tối thiểu',0,65,1],['near_distance','Khoảng cách hash gần trùng',0,16,1],
      ['min_priority','Ngưỡng ưu tiên',0,1,.01],['attempt_interval_s','Chu kỳ thử lưu (giây)',2,60,1],
      ['periodic_interval_s','Chu kỳ lấy mẫu định kỳ (giây)',5,300,1],
      ['weights.uncertainty','Trọng số bất định',0,1,.01],['weights.novelty','Trọng số khác biệt',0,1,.01],
      ['weights.class_weakness','Trọng số lớp yếu/thiếu',0,1,.01],['weights.hardness','Trọng số độ khó',0,1,.01]
    ]){
      const value=key.startsWith('weights.')?config.defaults.weights[key.split('.')[1]]:config.defaults[key];
      const control=h('input',{type:'number',required:true,min,max,step,value});
      configInputs.set(key,control);configFields.append(field(title,control));
    }
  }
  async function listDevices(){
    if(!navigator.mediaDevices?.enumerateDevices)return;
    try{
      const devices=(await navigator.mediaDevices.enumerateDevices()).filter(item=>item.kind==='videoinput'&&item.deviceId);
      if(!alive)return;
      const prior=stream?.getVideoTracks()[0]?.getSettings().deviceId||device.value;
      device.replaceChildren(new Option('Camera mặc định',''),...devices.map((item,index)=>{
        const name=item.label.trim();
        return new Option(name&&!/[\\/]/.test(name)?name:'Camera '+(index+1),item.deviceId);
      }));
      device.value=devices.some(item=>item.deviceId===prior)?prior:'';
    }catch{}
  }
  function trackRate(){
    if(!video.requestVideoFrameCallback)return;
    let first=null;
    function update(_,sample){
      if(!running())return;
      mediaTime=sample.mediaTime;
      if(first===null||sample.mediaTime<first.mediaTime)first=sample;
      else if(sample.mediaTime-first.mediaTime>=.75){
        previewRate=(sample.presentedFrames-first.presentedFrames)/(sample.mediaTime-first.mediaTime);
        first=sample;updateMetrics();
      }
      videoCallback=video.requestVideoFrameCallback(update);
    }
    videoCallback=video.requestVideoFrameCallback(update);
  }
  async function openCamera(){
    if(!navigator.mediaDevices?.getUserMedia){
      status.textContent='Camera cần localhost hoặc một địa chỉ HTTPS được trình duyệt tin cậy.';
      return;
    }
    const token=++generation;
    opening=true;status.textContent='Đang chờ trình duyệt cấp quyền camera…';refresh();
    try{
      const dimensions={width:{ideal:1280},height:{ideal:720},frameRate:{ideal:20,max:30}};
      const offered=await navigator.mediaDevices.getUserMedia({audio:false,video:{...dimensions,
        ...(device.value?{deviceId:{exact:device.value}}:{facingMode:{ideal:facing.value}})}});
      if(!alive||token!==generation){releaseStream(offered);return;}
      stream=offered;
      for(const track of offered.getVideoTracks())track.addEventListener('ended',()=>{
        if(stream===offered)stopCamera('Camera đã bị ngắt kết nối.');
      },{once:true});
      const identity=await cameraSource(offered);
      if(!alive||token!==generation)return;
      source=identity;
      video.srcObject=offered;
      await video.play();
      if(!alive||token!==generation)return;
      video.hidden=false;videoEmpty.hidden=true;started=true;
      status.textContent='Camera đang bật.';
      updateMetrics();trackRate();listDevices();schedule();
    }catch(error){
      if(alive&&token===generation){releaseStream(stream);stream=null;video.srcObject=null;status.textContent=cameraError(error);}
    }finally{if(token===generation){opening=false;refresh();}}
  }
  async function openVideo(){
    if(!clip||!alive||opening||running()||active())return;
    const token=++generation,file=clip;
    opening=true;status.textContent='Đang mở video…';refresh();
    try{
      const identity=await videoSource(file);
      if(!alive||token!==generation)return;
      source=identity;
      clipUrl=URL.createObjectURL(file);
      video.controls=true;video.muted=true;video.src=clipUrl;
      await video.play();
      if(!alive||token!==generation)return;
      video.hidden=false;videoEmpty.hidden=true;started=true;
      status.textContent='Đang phát video cục bộ.';
      updateMetrics();trackRate();schedule(0);
    }catch{
      if(alive&&token===generation){
        releaseCamera();
        status.textContent='Không mở được video. Hãy thử MP4 hoặc WebM mà trình duyệt hỗ trợ.';
        refresh();
      }
    }finally{if(token===generation){opening=false;refresh();}}
  }
  function releaseCamera(){
    ++generation;opening=false;started=false;manual=null;startRequest=null;
    clearTimeout(timer);request?.abort();
    if(videoCallback!==null)video.cancelVideoFrameCallback?.(videoCallback);
    videoCallback=null;
    video.pause();video.controls=false;
    releaseStream(stream);stream=null;video.srcObject=null;video.hidden=true;videoEmpty.hidden=false;
    if(clipUrl){const url=clipUrl;clipUrl=null;video.removeAttribute('src');video.load();URL.revokeObjectURL(url);}
    output.width=0;output.height=0;output.hidden=true;empty.hidden=false;
    previewRate=analysisRate=latency=apiLatency=pipelineLatency=mediaTime=lastSampledPosition=null;lastAnalysis=0;resultText.replaceChildren();
    updateMetrics();
  }
  function stopCamera(message){
    releaseCamera();status.textContent=message;
    refresh();
    if(active())control('end');
  }
  async function startSession(){
    if(!running()||acting||active())return;
    const values={weights:{}};
    if(!name.value.trim()){name.focus();sessionNotice.textContent='Nhập tên phiên thu thập.';return;}
    if(split.value!=='train'&&!location.value.trim()){
      location.focus();sessionNotice.textContent='Nhập mã địa điểm hoặc nguồn để kiểm tra tính độc lập.';return;
    }
    if(mode.value==='guided'&&target.value===''){target.focus();sessionNotice.textContent='Chọn lớp mục tiêu cho phiên hướng dẫn.';return;}
    for(const [key,input] of configInputs){
      if(!input.reportValidity())return;
      if(key.startsWith('weights.'))values.weights[key.split('.')[1]]=input.valueAsNumber;
      else values[key]=input.valueAsNumber;
    }
    const token=generation;
    const fields={name:name.value.trim(),mode:mode.value,source,asset_code:asset.value.trim(),collection_split:split.value,
      location:location.value.trim(),
      target_class_id:target.value===''?null:Number(target.value),config:values,consent:consent.querySelector('input').checked};
    const key=JSON.stringify(fields);
    if(startRequest?.key!==key)startRequest={key,id:cameraID()};
    const requestId=startRequest.id;
    acting=true;refresh();
    try{
      let result;
      try{
        result=await post(path('sessions'),{...fields,request_id:requestId});
      }catch(error){
        if(!uncertain(error))throw error;
        result=await api(path('sessions/'+requestId)).catch(()=>null);
        if(!result)throw new Error('Chưa xác nhận được phiên. Bấm lại với cùng thiết lập để kiểm tra.');
      }
      if(!alive||token!==generation){await finishLater(result.id);return;}
      startRequest=null;sessionRevision++;session=result;autoBlocked=false;
      if(session.state==='ended')consent.querySelector('input').checked=false;
      completed.clear();skipped.clear();
      condition.value='';
      updateGuidance();sampleReport.replaceChildren();
      sessionNotice.textContent=session.state==='ended'?'Phiên này đã kết thúc. Hãy xác nhận để bắt đầu phiên mới.':
        'Phiên đã mở. Chọn Chụp và lưu ảnh để ghi mẫu.';
    }catch(error){if(alive&&token===generation)sessionNotice.textContent=error.message;}
    finally{acting=false;if(alive){refresh();schedule(0);}}
  }
  function finishLater(id){
    return post(path('sessions/'+id+'/control'),{action:'end'},{keepalive:true}).catch(()=>{});
  }
  async function control(action){
    if(!active()||acting)return;
    const id=session.id;
    sessionRevision++;
    clearTimeout(timer);
    if(['end','pause','disable_auto'].includes(action))manual=null;
    acting=true;refresh();
    try{
      let result,confirmed=true;
      try{
        result=await post(path('sessions/'+id+'/control'),{action});
      }catch(error){
        if(!uncertain(error)||!alive)throw error;
        result=await api(path('sessions/'+id),{signal:ctx.signal}).catch(()=>null);
        if(!result)throw new Error('Chưa xác nhận được trạng thái phiên. Hãy thử lại hoặc kiểm tra trang tiến độ.');
        confirmed=false;
      }
      if(!alive)return;
      if(!running()&&result.state!=='ended'){
        await finishLater(id);
        session=await api(path('sessions/'+id),{signal:ctx.signal});
      }else session=result;
      if(action==='enable_auto'&&session.auto_enabled){nextCapture=0;autoBlocked=false;}
      if(session.state==='ended')consent.querySelector('input').checked=false;
      sessionNotice.textContent=session.state==='ended'?'Đã kết thúc phiên. Mẫu đã lưu có trong hàng đợi.':
        !confirmed?'Đã tải lại trạng thái phiên từ máy chủ.':
        session.auto_enabled&&!autoBlocked?'Đang lấy mẫu tự động.':'Trạng thái phiên đã cập nhật.';
    }catch(error){if(alive)sessionNotice.textContent=error.message;}
    finally{acting=false;if(alive){refresh();schedule(0);}}
  }
  function schedule(delay=config?.min_delay_ms||350){
    clearTimeout(timer);
    if(!running()||document.hidden||busy||acting)return;
    if(clipUrl&&(video.seeking||(!manual&&video.paused)))return;
    const automatic=active()&&session.state==='active'&&session.auto_enabled&&!autoBlocked;
    if(!manual&&!inferAllowed()&&!automatic)return;
    if(automatic&&!inferAllowed()&&!manual)delay=Math.max(160,nextCapture-performance.now());
    if(inferAllowed())delay=Math.max(delay,nextInference-performance.now());
    timer=setTimeout(tick,delay);
  }
  async function tick(){
    if(!running()||busy||acting||document.hidden)return;
    busy=true;
    const token=generation;
    const sessionId=active()&&session.state==='active'?session.id:null;
    const revision=sessionRevision;
    const shot=manual?.sessionId===sessionId?manual:null;
    const context=shot||{condition:condition.value,hint:hint.value};
    const controller=new AbortController();request=controller;
    const lifetime=AbortSignal.any([ctx.signal,controller.signal]);
    const currentSession=()=>alive&&token===generation&&revision===sessionRevision&&!acting&&
      !lifetime.aborted&&session?.id===sessionId&&session.state==='active';
    let frame=null,delay=config.min_delay_ms,savingFrame=false;
    const frameStarted=performance.now();
    try{
      const position=clipUrl?Math.round((mediaTime??video.currentTime)*1000):null;
      if(clipUrl&&(video.seeking||(!shot&&(video.paused||position===lastSampledPosition))))return;
      frame=await snapshot(video,token,config.max_pixels,position);
      if(!frame||!alive||token!==generation||lifetime.aborted)return;
      lastSampledPosition=position;
      if(inferAllowed()){
        const body=frameForm(frame);
        const value=confidence.valueAsNumber/100;
        body.append('confidence',Number.isFinite(value)&&value>=0&&value<=1?value:ctx.preferences.confidence);
        if(sessionId)body.append('session_id',sessionId);
        try{
          const requestStarted=performance.now();
          const result=await api(path('frames'),{method:'POST',body,signal:AbortSignal.any([lifetime,AbortSignal.timeout(16000)])});
          if(!sameFrame(result,frame,generation)||!alive||lifetime.aborted)return;
          frame.response=result;
          const now=performance.now();
          apiLatency=now-requestStarted;pipelineLatency=now-frameStarted;
          analysisRate=lastAnalysis?1000/(now-lastAnalysis):null;
          lastAnalysis=now;latency=result.inference_ms;delay=result.min_delay_ms;
          nextInference=now+delay;
          paintFrame(output,frame,result.detections);output.hidden=false;empty.hidden=true;
          const counts=new Map();
          for(const detection of result.detections){
            const prev=counts.get(detection.class_id)||{count:0,score:0,name:detection.class_name};
            prev.count++;prev.score=Math.max(prev.score,detection.confidence);counts.set(detection.class_id,prev);
          }
          resultText.replaceChildren(result.detections.length?
            h('div',{class:'actions'},...Array.from(counts,([cid,item])=>h('span',{class:'pill'},tag(item.name,cid),
              number(item.count)+' · '+percent(item.score)))):h('span',{class:'subtle'},'Frame này chưa có dự đoán.'));
          if(currentSession()){session.frames_processed++;session.model_id=result.model_id;}
          status.textContent=(clipUrl?'Video cục bộ':'Camera đang bật')+' · Model '+result.model_id.slice(0,10)+'.';
          updateMetrics();
        }catch(error){
          if(!alive||token!==generation||controller.signal.aborted)return;
          status.textContent=error.name==='TimeoutError'?'Suy luận quá thời gian chờ. Mẫu được yêu cầu vẫn có thể lưu chưa gán nhãn.':error.message;
          if(error.code==='camera_model_changed'){versionBlocked=sessionId;updateMetrics();}
          delay=Math.max(delay,1000);
          nextInference=performance.now()+delay;
        }
      }
      const requestedManually=shot!==null&&manual===shot;
      const autoNow=!manual&&session?.auto_enabled&&!autoBlocked&&(!clipUrl||!video.paused)&&performance.now()>=nextCapture;
      if(currentSession()&&(requestedManually||autoNow)){
        savingFrame=true;
        manual=null;
        if(!requestedManually)nextCapture=performance.now()+session.config.attempt_interval_s*1000+100;
        const body=frameForm(frame);
        body.append('trigger',requestedManually?'manual':'smart');
        if(frame.response)body.append('prediction_id',frame.response.prediction_id);
        if(frame.position!==null)body.append('video_offset_ms',frame.position);
        if(context.condition)body.append('condition',context.condition);
        body.append('hint',context.hint);
        let saved;
        try{
          saved=await api(path('sessions/'+sessionId+'/capture'),{method:'POST',body,
            signal:AbortSignal.any([lifetime,AbortSignal.timeout(12000)])});
        }catch(error){
          if(!currentSession()||!uncertain(error))throw error;
          saved=await captureReceipt(sessionId,frame.id,lifetime).catch(()=>null);
          if(!saved)throw new Error('Chưa xác nhận được lượt chụp. Hãy kiểm tra nhật ký phiên trước khi chụp lại.');
        }
        if(!currentSession())return;
        session=saved.session;
        showCapture(saved);
      }
    }catch(error){
      if(savingFrame&&currentSession()){
        if(collectionLimits.has(error.code))autoBlocked=true;
        sessionNotice.textContent=error.message;
      }else if(!savingFrame&&!lifetime.aborted&&alive&&token===generation){
        status.textContent=error.name==='TimeoutError'?'Yêu cầu camera quá thời gian chờ.':error.message;
      }
      delay=Math.max(delay,1000);
    }finally{
      if(frame){frame.canvas.width=0;frame.canvas.height=0;}
      busy=false;request=null;if(alive){refresh();schedule(manual?0:delay);}
    }
  }
  async function captureReceipt(id,frameId,signal){
    const {items}=await api(endpoint('camera/sessions/'+id+'/attempts',{frame_id:frameId,limit:1}),{signal});
    const attempt=items[0];
    if(!attempt)return null;
    const [current,sample]=await Promise.all([
      api(path('sessions/'+id),{signal}),
      attempt.sample_id?api(path('samples/'+attempt.sample_id),{signal}):null
    ]);
    return {...attempt,session:current,sample};
  }
  function showCapture(result){
    sessionNotice.textContent='';
    const image=result.sample;
    const warnings=result.quality?.warnings||[];
    if(image?.condition&&session.mode==='guided'){
      completed.add(image.condition);
      if(condition.value===image.condition)condition.value='';
      updateGuidance();
    }
    sampleReport.replaceChildren(pill(image?'Đã lưu · chờ duyệt':'Chưa lưu',image?'green':'amber'),
      h('span',{},messageText(result.reason)),pill('Chất lượng '+percent(result.quality?.score)),
      pill('Ưu tiên '+percent(result.priority?.score)),
      ...warnings.map(reason=>pill(messageText(reason),'amber')),
      ...(result.priority?.reasons||[]).filter(reason=>!warnings.includes(reason)).map(reason=>pill(messageText(reason))),
      ...(image?[link('Gán nhãn mẫu','arrow','#annotation?sample='+image.id)]:[]));
  }
  async function loadConfig(){
    try{
      config=await api(path('config'),{signal:ctx.signal});
      if(!alive)return;
      if(!config.cpu_inference)captureOnly.querySelector('input').checked=true;
      limits.textContent='Tối đa '+number(config.max_samples_session)+' ảnh mỗi phiên · '+number(config.max_samples_total)+
        ' ảnh trong kho · '+megabytes(config.max_store_bytes)+' dung lượng ảnh gốc.';
      buildSettings();status.textContent='Camera đang tắt.';listDevices();refresh();
    }catch(error){if(alive)status.replaceChildren(error.message+' ',btn('Thử lại','refresh',loadConfig));}
  }
  async function showRecommendations(){
    try{
      const learning=await api(endpoint('annotations/learning'),{signal:ctx.signal});
      if(alive){byPurpose=learning.guidance;updateGuidance();}
      if(!alive||!learning.recommendations.length)return;
      const classes=learning.recommendations.map(id=>learning.classes.find(item=>item.id===id)).filter(Boolean);
      recommendations.replaceChildren(h('div',{class:'actions'},h('strong',{},'Lớp nên thu thập'),...classes.map(item=>
        btn(label(item.name)+' · '+percent(item.learning_priority),'plus',()=>{
          mode.value='guided';target.value=String(item.id);updateGuidance();refresh();
          const missing=item.next_conditions.map(key=>conditionLabel[key]||key).join(', ');
          const evidence=item.ap50==null?'Chưa có AP50 đủ bằng chứng.':'AP50 '+percent(item.ap50)+' · Recall '+percent(item.recall)+'.';
          const pairs=item.benchmark_confusions.map(pair=>label(pair.with)+' ('+pair.count+')').join(', ');
          const actions=item.collection_actions.map(key=>collectionActions[key]).join('. ');
          adaptiveTip.textContent=[evidence,pairs?'Nhầm trên benchmark với '+pairs+'.':'',
            missing?'Điều kiện train chưa có ảnh duyệt: '+missing+'.':'',split.value==='train'?actions:'Giữ nguồn đánh giá độc lập.'].filter(Boolean).join(' ');
          adaptiveTip.hidden=false;
        }))),adaptiveTip);
      recommendations.hidden=false;refresh();
    }catch{}
  }
  function visibility(){
    if(document.hidden){clearTimeout(timer);manual=null;request?.abort();refresh();}
    else schedule(0);
  }
  function dispose(){
    if(!alive)return;
    alive=false;
    releaseCamera();
    if(active())finishLater(session.id);
  }
  mode.addEventListener('change',()=>{
    if(!active()){completed.clear();skipped.clear();condition.value='';}
    updateGuidance();
  });
  video.addEventListener('play',()=>{if(clipUrl){refresh();schedule(0);}});
  video.addEventListener('pause',()=>{if(clipUrl){refresh();schedule();}});
  video.addEventListener('seeking',()=>{
    if(!clipUrl)return;
    request?.abort();manual=null;mediaTime=lastSampledPosition=null;output.hidden=true;empty.hidden=false;
    resultText.replaceChildren();
    refresh();
  });
  video.addEventListener('seeked',()=>{if(clipUrl)schedule(0);});
  video.addEventListener('ended',()=>{
    if(!clipUrl)return;
    clearTimeout(timer);
    if(active()&&session.auto_enabled)control('disable_auto');
    status.textContent='Đã phát hết video. Có thể tua để xem lại.';
  });
  document.addEventListener('visibilitychange',visibility,{signal:ctx.signal});
  navigator.mediaDevices?.addEventListener?.('devicechange',listDevices,{signal:ctx.signal});
  window.addEventListener('pagehide',dispose,{signal:ctx.signal});
  const requestedTarget=ctx.params.get('target');
  const requestedPurpose=ctx.params.get('purpose');
  if(Object.hasOwn(purposeLabels,requestedPurpose)){
    split.value=requestedPurpose;mode.value='smart';
  }
  if(ctx.params.get('source')==='video'){sourceType.value='video';sourceChanged();}
  if(ctx.classes.some(c=>String(c.id)===requestedTarget)){mode.value='guided';target.value=requestedTarget;}
  updateMetrics();updateGuidance();refresh();loadConfig();showRecommendations();
  return dispose;
}
