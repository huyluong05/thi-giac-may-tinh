import {api,endpoint} from './api.mjs';
import {cameraID} from './camera-media.mjs';
import {conditions,purposeLabels,reasonLabel} from './camera-labels.mjs';
import {btn,field,h,link,panel,select} from './ui.mjs';

const supported=/\.(jpe?g|png|webp)$/i;
const maximumOriginalBytes=32*1024**2;
const capturePath=(suffix)=>endpoint('camera/'+suffix);

export function photoDimensions(width,height,maxPixels){
  const scale=Math.min(1,Math.sqrt(maxPixels/(width*height)));
  return [Math.max(1,Math.floor(width*scale)),Math.max(1,Math.floor(height*scale))];
}

async function prepare(file,normalize,config,signal){
  if(!supported.test(file.name)||!file.size||file.size>(normalize?maximumOriginalBytes:config.max_frame_bytes)){
    throw new Error(normalize?'Cần ảnh JPEG, PNG hoặc WebP dưới 32 MiB.':'Ảnh sai định dạng hoặc vượt dung lượng tiếp nhận.');
  }
  if(!globalThis.crypto?.subtle)throw new Error('Hãy mở Asset Studio qua localhost hoặc HTTPS để kiểm tra checksum ảnh.');
  const digest=new Uint8Array(await crypto.subtle.digest('SHA-256',await file.arrayBuffer()));
  signal.throwIfAborted();
  const id=Array.from(digest,byte=>byte.toString(16).padStart(2,'0')).join('');
  if(!normalize)return {id,blob:file,name:file.name};
  const image=await createImageBitmap(file,{imageOrientation:'from-image'});
  const canvas=document.createElement('canvas');
  try{
    [canvas.width,canvas.height]=photoDimensions(image.width,image.height,config.max_pixels);
    const ctx=canvas.getContext('2d',{alpha:false});
    ctx.fillStyle='#fff';ctx.fillRect(0,0,canvas.width,canvas.height);
    ctx.drawImage(image,0,0,canvas.width,canvas.height);
    let blob=null;
    for(const quality of [.90,.78,.62]){
      signal.throwIfAborted();
      blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',quality));
      if(blob&&blob.size<=config.max_frame_bytes)break;
    }
    if(!blob||blob.size>config.max_frame_bytes)throw new Error('Bản JPEG còn vượt dung lượng tiếp nhận.');
    return {id,blob,name:file.name.replace(supported,'.jpg')};
  }finally{
    image.close();canvas.width=canvas.height=0;
  }
}

export function photoIntake(signal,onComplete,{purpose='',open=false}={}){
  const name=h('input',{required:true,maxlength:80,placeholder:'Ví dụ Phòng A nhìn từ cửa'});
  const location=h('input',{required:true,maxlength:100,placeholder:'Ví dụ ma-nguon-phong-a'});
  const split=select([['','Chọn tập'],...Object.entries(purposeLabels)],{required:true},Object.hasOwn(purposeLabels,purpose)?purpose:'');
  const asset=h('input',{maxlength:80,placeholder:'Dùng cùng mã cho các ảnh của cùng tài sản'});
  const condition=select([['','Chưa ghi nhận'],...conditions.map(([key,title])=>[key,title])]);
  const hint=select([['object','Quan sát tài sản'],['background','Ứng viên ảnh nền'],['wrong_class','Tài sản dễ bị nhầm']]);
  const files=h('input',{type:'file',multiple:true,accept:'.jpg,.jpeg,.png,.webp',required:true});
  const normalize=h('input',{type:'checkbox'});
  const consent=h('input',{type:'checkbox',required:true});
  const feedback=h('div',{role:'status',class:'form-grid'});
  const submit=h('button',{class:'button primary',type:'submit'},'Nhập ảnh để duyệt');
  const form=h('form',{class:'panel-body form-grid',onsubmit:event=>{event.preventDefault();run();}},
    h('div',{class:'builder-inputs'},field('Tên phiên ảnh',name),field('Mã địa điểm hoặc nguồn',location),field('Tập dữ liệu',split),
      field('Mã tài sản vật lý (nếu có)',asset),field('Điều kiện chung của lô ảnh',condition),field('Loại ảnh',hint)),
    field('Ảnh JPEG, PNG hoặc WebP',files),
    h('label',{class:'check'},normalize,'Tạo bản JPEG vừa giới hạn tiếp nhận. Chọn khi ảnh gốc quá lớn.'),
    h('label',{class:'check'},consent,'Tôi có quyền sử dụng ảnh và đã đối chiếu các ảnh với mã nguồn và tập đã chọn.'),
    h('div',{class:'actions'},submit),feedback);
  let busy=false,attempt=null;
  const inputs=[name,location,split,asset,condition,hint,files,normalize,consent];
  for(const input of inputs)input.addEventListener('change',()=>{if(!busy){attempt=null;feedback.replaceChildren();}});
  function request(path,body){
    const headers=body instanceof FormData?{}:{'Content-Type':'application/json'};
    return api(path,{method:'POST',headers,body:body instanceof FormData?body:JSON.stringify(body),
      signal:AbortSignal.any([signal,AbortSignal.timeout(25000)])});
  }
  function display(result,error=null){
    const saved=result.rows.filter(row=>row.saved).length;
    feedback.replaceChildren(h('p',{},saved+' / '+result.total+' ảnh đã lưu vào hàng chờ duyệt.'+
      (error?' '+error.message+' Giữ nguyên các tùy chọn rồi bấm nhập lại để tiếp tục.':'')),
      ...result.rows.filter(row=>!row.saved).map(row=>h('small',{},row.name+' · '+row.message)),
      result.opened&&saved?link('Duyệt ảnh '+purposeLabels[result.split],'scan','#annotation?review=1&session='+result.id):null);
  }
  async function run(){
    if(busy||signal.aborted)return;
    const list=Array.from(files.files);
    if(!name.value.trim()||!location.value.trim()){
      feedback.textContent='Nhập tên phiên và mã nguồn để đối chiếu các tập.';return;
    }
    if(!list.length||list.length>50){feedback.textContent='Chọn từ 1 đến 50 ảnh mỗi phiên nhập.';return;}
    if(!attempt)attempt={id:cameraID(),split:split.value,rows:[],ids:new Set(),total:list.length,frame:null,opened:false};
    const run=attempt;
    busy=true;for(const input of [...inputs,submit])input.disabled=true;
    try{
      const config=await api(capturePath('config'),{signal});
      await request(capturePath('sessions'),{request_id:run.id,name:name.value.trim(),location:location.value.trim(),
        collection_split:run.split,mode:'smart',consent:true,asset_code:asset.value.trim(),
        source:(normalize.checked?'photo-':'photos-')+run.id});
      run.opened=true;
      while(run.rows.length<list.length){
        const file=list[run.rows.length];
        feedback.textContent='Đang kiểm tra ảnh '+(run.rows.length+1)+' / '+list.length+'…';
        if(!run.frame){
          try{run.frame=await prepare(file,normalize.checked,config,signal);}
          catch(error){
            if(signal.aborted)throw error;
            run.rows.push({name:file.name,saved:false,message:error.message});continue;
          }
        }
        if(run.ids.has(run.frame.id)){
          run.rows.push({name:file.name,saved:false,message:'Trùng nội dung với ảnh đã chọn trong phiên.'});
          run.frame=null;continue;
        }
        const body=new FormData();
        body.append('file',run.frame.blob,run.frame.name);body.append('frame_id',run.frame.id);
        body.append('hint',hint.value);
        if(condition.value)body.append('condition',condition.value);
        try{
          const outcome=await request(capturePath('sessions/'+run.id+'/capture'),body);
          run.rows.push({name:file.name,saved:outcome.outcome==='saved',
            message:reasonLabel[outcome.reason]||outcome.reason});
        }catch(error){
          if(![413,415,422].includes(error.status))throw error;
          run.rows.push({name:file.name,saved:false,message:error.message});
        }
        run.ids.add(run.frame.id);
        run.frame=null;
      }
      await request(capturePath('sessions/'+run.id+'/control'),{action:'end'});
      display(run);attempt=null;files.value='';consent.checked=false;
      onComplete();
    }catch(error){if(!signal.aborted)display(run,error);}
    finally{busy=false;for(const input of [...inputs,submit])input.disabled=false;}
  }
  return panel('Nhập ảnh máy ảnh đã chụp',
    'Tạo phiên theo nguồn và tập đã chọn. Ảnh vào hàng chờ duyệt trước khi tham gia dataset.',
    h('details',{open},h('summary',{class:'panel-body'},'Chọn ảnh và tập dữ liệu'),form));
}
