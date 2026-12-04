import {assetUrl,CLASS_NAMES,LABELS,percent} from './helpers.mjs';

const $=id=>document.getElementById(id);
import {feedbackStatuses,issues as kinds} from './ui.mjs';

function feedbackId(){
  return Array.from(crypto.getRandomValues(new Uint8Array(16)),byte=>byte.toString(16).padStart(2,'0')).join('');
}

export function createFeedback({api,onSaved=()=>{}}) {
  const dialog=$('feedback-dialog'), form=$('feedback-form'), preview=$('feedback-preview');
  const kind=$('feedback-kind'), prediction=$('feedback-detection'), expected=$('feedback-expected'), note=$('feedback-note');
  const consent=$('feedback-consent');
  const submit=$('feedback-submit'), dismiss=$('feedback-close'), message=$('feedback-message'), count=$('feedback-count'), list=$('feedback-list');
  let session=null,inFlight=false;

  function updateFields(){
    const missed=kind.value==='missed_object', wrong=kind.value==='wrong_class';
    const general=['incorrect_count','other'].includes(kind.value);
    $('feedback-detection-field').hidden=missed||general;
    $('feedback-expected-field').hidden=!missed&&!wrong;
    prediction.required=!missed&&!general;
    expected.required=missed||wrong;
    note.required=general;
    const guessed=wrong?session?.image.detections[Number(prediction.value)]?.class_id:null;
    for(const option of expected.options){
      option.disabled=option.value!==''&&guessed===Number(option.value);
    }
    if(expected.selectedOptions[0]?.disabled)expected.value='';
  }
  function draftChanged(){
    updateFields();
    submit.disabled=inFlight;
    message.textContent='';
  }
  async function loadIssues(current){
    current.listRequest?.abort();
    const request=new AbortController();
    current.listRequest=request;
    list.replaceChildren();count.textContent='';
    const loading=document.createElement('li');
    loading.textContent='Đang tải phản hồi…';list.append(loading);
    try{
      const data=await api('/api/v1/results/'+current.job.id+'/feedback',{signal:request.signal});
      if(session!==current||request.signal.aborted)return;
      list.replaceChildren();count.textContent=String(data.total);
      for(const issue of data.items){
        const row=document.createElement('li'),image=current.job.images.find(i=>i.image_id===issue.image_id);
        row.textContent=(image?.filename||issue.image_id)+': '+kinds[issue.kind]+
          (issue.expected_class_id!==null?' → '+LABELS[CLASS_NAMES[issue.expected_class_id]]:'')+
          ' · '+(feedbackStatuses[issue.status]||feedbackStatuses.pending_review)+(issue.note?' · '+issue.note:'');
        list.append(row);
      }
      if(!data.items.length){
        const row=document.createElement('li');
        row.textContent='Chưa có phản hồi cho kết quả này.';list.append(row);
      }
    }catch(error){
      if(session!==current||request.signal.aborted)return;
      const row=document.createElement('li'),retry=document.createElement('button');
      retry.type='button';retry.className='button';retry.textContent='Thử tải lại';
      retry.addEventListener('click',()=>loadIssues(current));
      row.append(error.message+' ',retry);list.replaceChildren(row);
    }
  }
  function close(){
    session?.listRequest?.abort();
    session=null;
    preview.removeAttribute('src');preview.alt='';preview.hidden=true;
    prediction.replaceChildren();list.replaceChildren();
    if(dialog.open)dialog.close();
  }
  function open(job,imageIndex,detectionIndex=null){
    if(inFlight||dialog.open)return;
    const image=job?.images[imageIndex];
    if(!image)return;
    session={job,image,listRequest:null,requestKey:'',requestId:'',submittedKey:''};
    form.reset();message.textContent='';submit.disabled=false;
    $('feedback-image-name').textContent=image.filename;
    try{preview.src=assetUrl(image.original_url);preview.alt=image.filename;preview.hidden=false;}
    catch{preview.removeAttribute('src');preview.hidden=true;}
    prediction.replaceChildren(...image.detections.map((d,index)=>new Option(
      (index+1)+'. '+LABELS[d.class_name]+' · '+percent(d.confidence),String(index))));
    expected.replaceChildren(new Option('Chọn lớp tài sản',''),...CLASS_NAMES.map((name,id)=>new Option(LABELS[name],String(id))));
    kind.value=detectionIndex===null?'missed_object':'wrong_class';
    for(const option of kind.options){
      option.disabled=!image.detections.length&&['wrong_class','false_positive','incorrect_box'].includes(option.value);
    }
    if(detectionIndex!==null)prediction.value=String(detectionIndex);
    updateFields();dialog.showModal();kind.focus();
    loadIssues(session);
  }
  kind.addEventListener('change',draftChanged);
  prediction.addEventListener('change',draftChanged);
  expected.addEventListener('change',draftChanged);
  note.addEventListener('input',draftChanged);
  consent?.addEventListener('change',draftChanged);
  dismiss.addEventListener('click',()=>{if(!inFlight)close();});
  dialog.addEventListener('cancel',event=>{event.preventDefault();if(!inFlight)close();});
  form.addEventListener('submit',async event=>{
    event.preventDefault();
    const current=session;
    if(inFlight||!current||!form.reportValidity())return;
    const body={image_id:current.image.image_id,kind:kind.value,
      detection_index:prediction.required?Number(prediction.value):null,
      expected_class_id:expected.required?Number(expected.value):null,note:note.value.trim(),
      learning_consent:consent?.checked||false};
    const key=JSON.stringify(body);
    if(key===current.submittedKey){submit.disabled=true;message.textContent='Phản hồi này đã được lưu.';return;}
    if(key!==current.requestKey){current.requestKey=key;current.requestId=feedbackId();}
    inFlight=true;
    const controls=[kind,prediction,expected,note,dismiss,...(consent?[consent]:[])];
    for(const control of [...controls,submit])control.disabled=true;
    message.textContent='Đang lưu phản hồi…';
    try{
      await api('/api/v1/results/'+current.job.id+'/feedback',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({...body,id:current.requestId})});
      current.submittedKey=key;
      onSaved();
      if(session===current){
        message.textContent='Đã lưu phản hồi vào hàng đợi rà soát.';
        loadIssues(current);
      }
    }catch(error){if(session===current)message.textContent=error.message;}
    finally{
      inFlight=false;
      for(const control of controls)control.disabled=false;
      submit.disabled=session===current&&current.submittedKey===key;
    }
  });
  return {open,close};
}
