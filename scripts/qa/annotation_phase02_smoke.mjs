// Run after camera_phase01_smoke.mjs against the same isolated CPU server.
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';

const base=process.env.ASSET_STUDIO_QA_URL||'http://127.0.0.1:8024';
const debug=process.env.ASSET_STUDIO_QA_CDP||'http://127.0.0.1:9364';
const output=path.resolve(process.env.ASSET_STUDIO_QA_REPORT||'reports/continual_learning/phase_02');
const get=async suffix=>{
  const response=await fetch(base+'/api/v1/'+suffix);
  assert.ok(response.ok,await response.clone().text());
  return response.json();
};
await fs.mkdir(output,{recursive:true});
const tab=await fetch(debug+'/json/new?about:blank',{method:'PUT'}).then(res=>res.json());
const ws=new WebSocket(tab.webSocketDebuggerUrl);
await new Promise((resolve,reject)=>{ws.addEventListener('open',resolve,{once:true});ws.addEventListener('error',reject,{once:true});});
const pending=new Map(),errors=[],checks={};
let serial=0;
ws.onmessage=event=>{
  const message=JSON.parse(event.data);
  if(message.method==='Runtime.exceptionThrown')errors.push(message.params.exceptionDetails.exception?.description||message.params.exceptionDetails.text);
  if(message.method==='Runtime.consoleAPICalled'&&message.params.type==='error')
    errors.push(message.params.args.map(arg=>arg.description||arg.value).join(' '));
  const call=pending.get(message.id);
  if(call){
    clearTimeout(call.timeout);pending.delete(message.id);
    if(message.error)call.reject(Error(message.error.message));
    else call.resolve(message.result);
  }
};
function command(method,params={}){
  return new Promise((resolve,reject)=>{
    const id=++serial;
    const timeout=setTimeout(()=>{pending.delete(id);reject(Error(method+' timed out'));},30000);
    pending.set(id,{resolve,reject,timeout});
    ws.send(JSON.stringify({id,method,params}));
  });
}
async function read(expression){
  const response=await command('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true,userGesture:true});
  if(response.exceptionDetails)throw Error(response.exceptionDetails.exception?.description||response.exceptionDetails.text);
  return response.result?.value;
}
async function until(expression,timeout=30000){
  const expire=Date.now()+timeout;
  while(Date.now()<expire){if(await read(expression))return;await sleep(150);}
  throw Error('Timed out: '+expression);
}
const click=text=>read('[...document.querySelectorAll("#page button")].find(b=>b.textContent.trim()==='+JSON.stringify(text)+').click()');
const navigate=fragment=>read('location.hash='+JSON.stringify(fragment));
const coords=()=>read('(()=>{const {x,y,width,height}=[...document.querySelectorAll(".annotation-overlay .annotation-box")].at(-1).getBBox();return {x,y,width,height}})()');
async function drag(first,last){
  const point=([x,y])=>read('(()=>{const p=new DOMPoint('+x+','+y+').matrixTransform(document.querySelector(".annotation-canvas").getScreenCTM());'+
    'return [p.x,p.y]})()');
  const [x,y]=await point(first),[endX,endY]=await point(last);
  await command('Input.dispatchMouseEvent',{type:'mousePressed',x,y,button:'left',buttons:1,clickCount:1});
  await command('Input.dispatchMouseEvent',{type:'mouseMoved',x:endX,y:endY,button:'left',buttons:1});
  await command('Input.dispatchMouseEvent',{type:'mouseReleased',x:endX,y:endY,button:'left',clickCount:1});
}
async function screenshot(name){
  const reply=await command('Page.captureScreenshot',{format:'png'});
  await fs.writeFile(path.join(output,name+'.png'),Buffer.from(reply.data,'base64'));
}

try{
  await command('Page.enable');await command('Runtime.enable');
  await command('Emulation.setDeviceMetricsOverride',{width:1536,height:1024,deviceScaleFactor:1,mobile:false});
  const sessions=(await get('camera/sessions')).items;
  const guided=sessions.find(item=>item.name==='QA hướng dẫn');
  const smart=sessions.find(item=>item.name==='QA lấy mẫu định kỳ');
  assert.ok(guided&&smart,'Run the Phase 01 browser smoke against this server first');
  const sample=(await get('camera/samples?session_id='+guided.id)).items[0];
  const id=sample.id;
  const originalCount=sample.detections.length;
  await command('Page.navigate',{url:base+'/ui/#annotation?sample='+id});
  await until('document.querySelectorAll(".annotation-overlay .annotation-box").length==='+originalCount);
  await click('Thêm box');
  await drag([24,28],[66,61]);
  await until('document.querySelectorAll(".annotation-overlay .annotation-box").length==='+(originalCount+1));
  const created=await coords();
  assert.ok(Math.abs(created.x-24)<2&&Math.abs(created.width-42)<2,JSON.stringify(created));
  await read('document.querySelector(".annotation-main").focus();document.activeElement.dispatchEvent(new KeyboardEvent("keydown",{key:"4",bubbles:true}))');
  await click('Chọn / sửa box');
  await drag([45,45],[54,54]);
  const moved=await coords();
  assert.ok(moved.x>created.x+6&&moved.y>created.y+6);
  const east=[moved.x+moved.width,moved.y+moved.height/2];
  await drag(east,[east[0]+16,east[1]]);
  const resized=await coords();
  assert.ok(resized.width>moved.width+13);
  await click('Hoàn tác');
  assert.equal((await coords()).width,moved.width);
  await click('Làm lại');
  assert.equal((await coords()).width,resized.width);
  await click('+');
  await until('document.querySelector(".annotation-viewer output")?.textContent==="125%"');
  await click('Kéo ảnh');
  const before=await read('document.querySelector(".annotation-canvas").getAttribute("viewBox")');
  await drag([300,150],[350,170]);
  assert.notEqual(await read('document.querySelector(".annotation-canvas").getAttribute("viewBox")'),before);
  assert.deepEqual(await coords(),resized);
  await click('Vừa khung');
  await screenshot('annotation_desktop');
  await read('document.querySelector(".annotation-inspector textarea").value="QA fixture: kiểm tra thao tác gán nhãn"');
  await click('Lưu nháp');
  await until('document.getElementById("toasts").textContent.includes("Đã lưu bản nháp")');
  const draft=await get('annotations/images/'+id);
  assert.equal(draft.edit.boxes.at(-1).class_id,4);
  assert.equal(draft.edit.boxes.length,originalCount+1);
  await read('document.querySelector(".annotation-confirm input").click()');
  await click('Duyệt ảnh');
  await until('document.getElementById("toasts").textContent.includes("Đã lưu kết quả kiểm duyệt")');
  const history=await get('annotations/images/'+id+'/history');
  assert.equal(history.revisions[0].state,'approved');
  assert.equal(history.revisions[1].state,'draft');
  assert.ok(history.revisions[0].errors.some(item=>item.category==='false_negative'));
  assert.equal(history.suggestions[0].boxes.length,originalCount);
  checks.annotation={original_boxes:originalCount,approved_boxes:originalCount+1,draw:true,move:true,resize:true,undo_redo:true,
    class_changed:true,zoom_and_pan_preserve_pixels:true,revision_history:true,confirmed_false_negative:true};
  await command('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:true});
  await navigate('annotation?sample='+id+'&preview=mobile');
  await until('document.querySelector(".annotation-canvas")&&document.documentElement.clientWidth===390&&document.documentElement.scrollWidth<=391');
  await screenshot('annotation_mobile');
  checks.mobile_width=390;
  await command('Emulation.setDeviceMetricsOverride',{width:1536,height:1024,deviceScaleFactor:1,mobile:false});
  await navigate('learning');
  await until('document.querySelector('+JSON.stringify('[aria-label="Kết quả theo 10 lớp"]')+')?.querySelectorAll("tbody tr").length===10');
  await read('const picker=[...document.querySelectorAll("#page select")].find(el=>[...el.options].some(option=>option.value==='+
    JSON.stringify(smart.id)+'));picker.value='+JSON.stringify(smart.id)+';picker.dispatchEvent(new Event("change"));');
  await click('Tạo nhãn gợi ý CPU');
  await until('document.querySelector(".learning-tools").textContent.includes("1 ảnh xử lý")',95000);
  const smartSample=(await get('camera/samples?session_id='+smart.id)).items[0];
  const annotation=await get('annotations/images/'+smartSample.id);
  assert.ok(annotation.current?.source==='pseudo'&&annotation.current.boxes.every(box=>box.verification==='unverified'));
  await click('Tạo ZIP YOLO');
  await until('Boolean(document.querySelector(".learning-tools a[download]"))');
  const download=await read('document.querySelector(".learning-tools a[download]").getAttribute("href")');
  const zip=await fetch(base+download);
  assert.equal(zip.headers.get('content-type'),'application/zip');
  assert.equal(Buffer.from(await zip.arrayBuffer()).subarray(0,4).toString('hex'),'504b0304');
  await screenshot('learning_desktop');
  checks.learning={classes:10,suggested_boxes:annotation.current.boxes.length,source:'published_CPU',downloadable_zip:true,
    model_id:annotation.current.model_id};
  assert.deepEqual(errors,[]);
  await fs.writeFile(path.join(output,'browser_verification.json'),JSON.stringify({passed:true,checks,errors},null,2));
  console.log(JSON.stringify(checks,null,2));
}catch(error){
  await screenshot('browser_failure').catch(()=>{});
  await fs.writeFile(path.join(output,'browser_verification.json'),JSON.stringify({passed:false,checks,errors,error:error.stack},null,2));
  throw error;
}finally{
  await fetch(debug+'/json/close/'+tab.id).catch(()=>{});
  ws.close();
}
