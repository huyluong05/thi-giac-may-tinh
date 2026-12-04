// Run against a dedicated CPU-only FastAPI instance and an Edge fake video device.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';
import {assertContract,traceSource} from './browser_contract.mjs';

const base=process.env.ASSET_STUDIO_QA_URL||'http://127.0.0.1:8017';
const debug=process.env.ASSET_STUDIO_QA_CDP||'http://127.0.0.1:9357';
const output=path.resolve(process.env.ASSET_STUDIO_QA_REPORT||'reports/camera_phase01');
const clip=path.resolve(process.env.ASSET_STUDIO_QA_CLIP||'outputs/camera_phase01_qa/audit_clip.webm');
const json=async suffix=>{
  const response=await fetch(base+'/api/v1/camera/'+suffix);
  assert.ok(response.ok,await response.clone().text());
  return response.json();
};
await fs.mkdir(output,{recursive:true});
const target=await fetch(debug+'/json/new?about:blank',{method:'PUT'}).then(r=>r.json());
const socket=new WebSocket(target.webSocketDebuggerUrl);
await new Promise((resolve,reject)=>{socket.addEventListener('open',resolve,{once:true});socket.addEventListener('error',reject,{once:true});});
const calls=new Map(),errors=[],proof={};
let counter=0;
socket.onmessage=event=>{
  const entry=JSON.parse(event.data);
  if(entry.method==='Runtime.exceptionThrown')errors.push(entry.params.exceptionDetails.exception?.description||entry.params.exceptionDetails.text);
  if(entry.method==='Runtime.consoleAPICalled'&&entry.params.type==='error')
    errors.push(entry.params.args.map(arg=>arg.value||arg.description).join(' '));
  const call=calls.get(entry.id);
  if(call){clearTimeout(call.timeout);calls.delete(entry.id);entry.error?call.reject(new Error(JSON.stringify(entry.error))):call.resolve(entry.result);}
};
function cmd(method,params={}){
  return new Promise((resolve,reject)=>{
    const id=++counter,timeout=setTimeout(()=>{calls.delete(id);reject(new Error(method+' timeout'));},30000);
    calls.set(id,{resolve,reject,timeout});socket.send(JSON.stringify({id,method,params}));
  });
}
async function read(expression){
  const value=await cmd('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true,userGesture:true});
  if(value.exceptionDetails)throw new Error(value.exceptionDetails.exception?.description||value.exceptionDetails.text);
  return value.result?.value;
}
async function until(expression,timeout=30000){
  const end=Date.now()+timeout;
  while(Date.now()<end){if(await read(expression))return;await sleep(170);}
  throw Error('Timed out: '+expression);
}
const click=text=>read('Array.from(document.querySelectorAll("#page button")).find(b=>b.textContent.trim()==='+JSON.stringify(text)+').click()');
const set=(text,value)=>read('('+String(function update([label,value]){
  const node=Array.from(document.querySelectorAll('#page label')).find(el=>el.firstChild?.textContent.trim()===label).querySelector('input,select');
  if(node.type==='checkbox'){if(node.checked!==value)node.click();}else{node.value=value;node.dispatchEvent(new Event('change',{bubbles:true}));}
})+')('+JSON.stringify([text,value])+')');
async function capture(name){
  const response=await cmd('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});
  await fs.writeFile(path.join(output,name+'.png'),Buffer.from(response.data,'base64'));
}
const nav=hash=>read('location.hash='+JSON.stringify('#'+hash));
const selector=key=>'document.querySelector('+JSON.stringify(key)+') !== null';

try{
  await cmd('Page.enable');await cmd('Runtime.enable');
  await cmd('Emulation.setDeviceMetricsOverride',{width:1440,height:1000,mobile:false,deviceScaleFactor:1});
  await cmd('Page.addScriptToEvaluateOnNewDocument',{source:'('+traceSource+')()'});
  await cmd('Page.addScriptToEvaluateOnNewDocument',{source:'('+String(function observe(){
    const report=window.cameraTest={streams:[],audio:[],active:0,maxActive:0,times:[],blobUrls:new Set(),uploadedTypes:[]};
    const get=navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia=async options=>{
      report.audio.push(options.audio);
      const stream=await get(options);report.streams.push(stream);return stream;
    };
    const create=URL.createObjectURL.bind(URL),revoke=URL.revokeObjectURL.bind(URL);
    URL.createObjectURL=resource=>{const url=create(resource);report.blobUrls.add(url);return url;};
    URL.revokeObjectURL=url=>{report.blobUrls.delete(url);revoke(url);};
    const fetchOriginal=window.fetch.bind(window);
    window.fetch=async (...args)=>{
      const url=args[0],body=args[1]?.body;
      if(typeof url==='string'&&url.startsWith('/api/v1/camera/')&&body instanceof FormData)
        report.uploadedTypes.push(args[1].body.get('file')?.type);
      if(url==='/api/v1/camera/sessions'&&args[1]?.method==='POST'&&report.loseStart){
        report.loseStart=false;
        const response=await fetchOriginal(...args);
        if(response.ok){report.lostStartId=(await response.clone().json()).id;throw new TypeError('QA: session response lost');}
        return response;
      }
      if(typeof url==='string'&&url.endsWith('/capture')&&report.loseCapture){
        report.loseCapture=false;
        const response=await fetchOriginal(...args);
        if(response.ok){report.lostCaptureId=body.get('frame_id');throw new TypeError('QA: capture response lost');}
        return response;
      }
      if(url!=='/api/v1/camera/frames')return fetchOriginal(...args);
      report.active++;
      report.maxActive=Math.max(report.active,report.maxActive);
      try{
        const response=await fetchOriginal(...args);
        if(response.ok){
          const data=await response.clone().json();
          report.times.push({ms:data.inference_ms,detections:data.detections.length});
          if(report.holdFrame&&body.get('session_id')){
            report.holdFrame=false;
            report.heldFrame=data.frame_id;
            await new Promise(resolve=>{report.releaseFrame=resolve;});
          }
        }
        return response;
      }finally{report.active--;}
    };
  })+')()'});
  const before=await json('stats');
  await cmd('Page.navigate',{url:base+'/ui/#camera'});
  await until('document.querySelector(".camera-status")?.textContent==="Camera đang tắt."');
  assert.equal(await read('cameraTest.streams.length'),0);
  await click('Bật camera');
  await until('document.querySelector(".camera-surface canvas:not([hidden])") && cameraTest.times.length>=2',95000);
  const prediction=await read('cameraTest.times.at(-1)');
  assert.ok(prediction.detections>0,'CPU model should recognize the actual office fixture');
  assert.equal((await json('stats')).samples,before.samples);
  assert.deepEqual(await read('cameraTest.audio'),[false]);
  await capture('camera_inference');
  await set('Chế độ','guided');
  await set('Tên phiên','QA hướng dẫn');
  await set('Mã tài sản vật lý','QA-CHAIR');
  await set('Lớp mục tiêu','0');
  await read('document.querySelector(".camera-setup .check input").click()');
  await read('cameraTest.loseStart=true;cameraTest.holdFrame=true;cameraTest.loseCapture=true');
  await click('Bắt đầu phiên');
  await until('document.querySelector(".camera-session-notice").textContent.includes("Phiên đã mở")');
  await until('Boolean(cameraTest.heldFrame)');
  await set('Góc hoặc điều kiện đã xác nhận','front');
  await click('Chụp và lưu ảnh');
  await set('Góc hoặc điều kiện đã xác nhận','back');
  await read('cameraTest.releaseFrame()');
  await until('document.querySelector(".camera-sample-report").textContent.includes("Đã lưu")',80000);
  const sessions=await json('sessions');
  const guided=sessions.items.find(s=>s.name==='QA hướng dẫn');
  assert.equal(sessions.items.filter(s=>s.name==='QA hướng dẫn').length,1);
  assert.equal(guided.id,await read('cameraTest.lostStartId'));
  const candidates=await json('samples?session_id='+guided.id);
  assert.equal(candidates.total,1);
  const sample=candidates.items[0];
  assert.notEqual(sample.frame_id,await read('cameraTest.heldFrame'));
  assert.equal(sample.frame_id,await read('cameraTest.lostCaptureId'));
  assert.equal((await json('sessions/'+guided.id+'/attempts?frame_id='+sample.frame_id)).total,1);
  assert.equal(sample.condition,'front');
  assert.equal(await read('Array.from(document.querySelectorAll("#page select")).some(node=>node.value==="back")'),true);
  assert.equal(sample.review_status,'pending_review');
  assert.equal(sample.annotation_status,'unverified');
  assert.ok(sample.detections.length>0&&sample.detections.every(d=>d.model_id===sample.model_id&&d.verification_status==='pending_review'));
  const res=await fetch(base+sample.image_url);
  const bytes=Buffer.from(await res.arrayBuffer());
  assert.equal(createHash('sha256').update(bytes).digest('hex'),sample.sha256);
  assert.equal(bytes.subarray(0,2).toString('hex'),'ffd8');
  await click('Tạm dừng nhận diện');
  await until('document.querySelector("button[aria-pressed=true]")?.textContent.includes("Tiếp tục nhận diện")');
  await click('Kết thúc phiên');
  await until('document.querySelector(".camera-session-notice").textContent.includes("Đã kết thúc phiên")');
  await set('Chế độ','smart');
  await set('Tên phiên','QA lấy mẫu định kỳ');
  await read('document.querySelectorAll(".camera-grid .check input")[0].click()');
  await read('document.querySelector(".camera-setup .check input").click()');
  await click('Bắt đầu phiên');
  await until('document.querySelector(".camera-session-notice").textContent.includes("Phiên đã mở")');
  await click('Bắt đầu lấy mẫu tự động');
  await until('document.querySelector(".camera-sample-report").textContent.includes("Đã lưu")',30000);
  await click('Dừng lấy mẫu tự động');
  await until('document.querySelector(".camera-session-summary").textContent.includes("Lấy mẫu tự động tắt")');
  const smart=(await json('sessions')).items.find(s=>s.name==='QA lấy mẫu định kỳ');
  const periodic=(await json('samples?session_id='+smart.id)).items[0];
  assert.equal(periodic.reason,'periodic');
  assert.equal(periodic.annotation_status,'unlabeled');
  assert.equal(periodic.detections.length,0);
  await click('Tắt camera');
  await until('cameraTest.streams.every(stream=>stream.getTracks().every(track=>track.readyState==="ended"))');
  await until('document.querySelector(".camera-session-summary").textContent.includes("Đã kết thúc")');
  proof.inference={detections:prediction.detections,latency_ms:prediction.ms,max_active_requests:await read('cameraTest.maxActive')};
  assert.equal(proof.inference.max_active_requests,1);
  proof.guided={bounds:sample.width+'x'+sample.height,detections:sample.detections.length,bytes_match_sha256:true,condition:sample.condition};
  proof.recovery={lost_start_response:true,lost_capture_response:true,manual_uses_new_frame:true,preserves_selected_condition:true};
  proof.smart={periodic_capture_without_predictions:true,microphone_requested:false};
  await nav('camera-review?sample='+sample.id);
  await until(selector('.camera-review-overlay rect'));
  assert.equal(await read('document.querySelectorAll(".camera-review-overlay rect").length'),sample.detections.length);
  await capture('camera_review');
  await click('Chờ duyệt chi tiết');
  await until('Array.from(document.querySelectorAll(".camera-review-detail button")).some(b=>b.textContent==="Lưu ghi chú")');
  assert.equal((await json('samples/'+sample.id)).review_status,'needs_detailed_review');
  await read('window.qaNote=document.querySelector(".camera-review-detail textarea");qaNote.value="Đã đối chiếu ảnh gốc"');
  await click('Lưu ghi chú');
  await until('!qaNote.isConnected&&document.querySelector(".camera-review-detail textarea")?.value==="Đã đối chiếu ảnh gốc"');
  assert.equal((await json('samples/'+sample.id)).review_note,'Đã đối chiếu ảnh gốc');
  await nav('camera-data');
  await until('document.querySelectorAll("table")[0]?.querySelectorAll("tbody tr").length===10');
  await capture('camera_dataset');
  await cmd('Emulation.setDeviceMetricsOverride',{width:390,height:844,mobile:true,deviceScaleFactor:1});
  await nav('camera');
  await until('document.querySelector(".camera-status")?.textContent==="Camera đang tắt."');
  await until('document.documentElement.clientWidth===390&&document.documentElement.scrollWidth<=391',5000);
  await capture('camera_mobile');
  await click('Bật camera');
  await until('document.querySelector(".camera-surface video:not([hidden])")');
  await nav('guide');
  await until('cameraTest.streams.every(stream=>stream.getTracks().every(track=>track.readyState==="ended"))');
  proof.review={classes:10,queued_status_updated:true,review_note_updated:true,original_preserved:true};
  proof.cleanup={all_tracks_stopped:true,mobile_width:390};
  await cmd('Emulation.setDeviceMetricsOverride',{width:1440,height:1000,mobile:false,deviceScaleFactor:1});
  await nav('camera');
  await until('document.querySelector(".camera-status")?.textContent==="Camera đang tắt."');
  const mediaRequests=await read('cameraTest.audio.length');
  await set('Nguồn hình ảnh','video');
  await cmd('DOM.enable');
  const tree=await cmd('DOM.getDocument');
  const {nodeId}=await cmd('DOM.querySelector',{nodeId:tree.root.nodeId,selector:'#page input[type=file]'});
  await cmd('DOM.setFileInputFiles',{nodeId,files:[clip]});
  await until('Array.from(document.querySelectorAll("#page button")).some(b=>b.textContent==="Mở video"&&!b.disabled)');
  const beforeVideo=(await json('stats')).samples;
  await click('Mở video');
  await until('document.querySelector(".camera-surface canvas:not([hidden])")',35000);
  assert.equal(await read('cameraTest.audio.length'),mediaRequests);
  assert.equal((await json('stats')).samples,beforeVideo);
  await read('const player=document.querySelector(".camera-surface video");player.pause();player.currentTime=2.25');
  await until('!document.querySelector(".camera-surface video").seeking');
  await set('Chế độ','guided');
  await set('Tên phiên','QA video cục bộ');
  await set('Lớp mục tiêu','0');
  await read('document.querySelector(".camera-grid .check input").click();document.querySelector(".camera-setup .check input").click()');
  await click('Bắt đầu phiên');
  await until('document.querySelector(".camera-session-notice").textContent.includes("Phiên đã mở")');
  await click('Chụp và lưu ảnh');
  await until('document.querySelector(".camera-sample-report").textContent.includes("Đã lưu")');
  const videoSession=(await json('sessions')).items.find(s=>s.name==='QA video cục bộ');
  const videoSample=(await json('samples?session_id='+videoSession.id)).items[0];
  assert.ok(videoSample.source.startsWith('video-'));
  assert.equal(videoSample.source_group,videoSession.source);
  assert.ok(videoSample.video_offset_ms>=2000&&videoSample.video_offset_ms<=2500);
  assert.equal(videoSample.annotation_status,'unlabeled');
  assert.deepEqual(await read('Array.from(new Set(cameraTest.uploadedTypes))'),['image/jpeg']);
  await click('Chụp và lưu ảnh');
  await until('document.querySelector(".camera-sample-report").textContent.includes("Trùng SHA-256")');
  const journal=await json('sessions/'+videoSession.id+'/attempts');
  assert.equal(journal.total,2);
  assert.deepEqual(journal.items.map(row=>row.outcome),['exact_duplicate','saved']);
  await capture('local_video');
  await click('Đóng video');
  await until('cameraTest.blobUrls.size===0');
  await nav('camera-data?attempts='+videoSession.id);
  await until('document.querySelector("[aria-label=\\"Nhật ký lọc mẫu\\"]")?.textContent.includes("Trùng SHA-256")');
  await capture('capture_attempts');
  proof.video={width:videoSample.width,height:videoSample.height,offset_ms:videoSample.video_offset_ms,webcam_permission_requested:false,
    sent_only_jpeg_frames:true,released_blob_urls:true,journal_outcomes:journal.items.map(row=>row.outcome)};
  await nav('camera');
  await until('document.querySelector(".camera-status")?.textContent==="Camera đang tắt."');
  await click('Bật camera');
  await until('document.querySelector(".camera-surface video:not([hidden])")');
  await read('window.dispatchEvent(new PageTransitionEvent("pagehide",{persisted:true}));'+
    'window.dispatchEvent(new PageTransitionEvent("pageshow",{persisted:true}));');
  await until('document.querySelector(".camera-status")?.textContent==="Camera đang tắt."');
  await click('Bật camera');
  await until('document.querySelector(".camera-surface video:not([hidden])")');
  await click('Tắt camera');
  await until('cameraTest.streams.every(stream=>stream.getTracks().every(track=>track.readyState==="ended"))');
  proof.cleanup.restores_camera_after_navigation_cache=true;
  await nav('camera-review?sample='+videoSample.id);
  await until(selector('.camera-review-detail img'));
  await click('Từ chối ảnh');
  await until('Array.from(document.querySelectorAll("#page button")).some(b=>b.textContent==="Gỡ ảnh gốc")');
  await read('window.confirm=()=>true');
  await click('Gỡ ảnh gốc');
  await until('document.querySelector(".camera-review-detail").textContent.includes("Ảnh gốc đã được gỡ")');
  assert.equal((await json('samples/'+videoSample.id)).image_url,null);
  proof.review.rejected_original_removed=true;
  const spec=await fetch(base+'/openapi.json').then(r=>r.json());
  const trace=await read('qaTrace.requests.filter(({path})=>path.startsWith("/api/v1/camera/"))');
  trace.push({path:sample.image_url,method:'GET',fields:[]});
  proof.contract={request_count:trace.length,operations:assertContract(spec,trace)};
  assert.equal(proof.contract.operations.length,14);
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify(proof,null,2));
  await fs.writeFile(path.join(output,'browser_verification.json'),JSON.stringify({passed:true,proof,errors},null,2));
}catch(error){
  await capture('browser_failure').catch(()=>{});
  await fs.writeFile(path.join(output,'browser_verification.json'),JSON.stringify({passed:false,proof,errors,error:error.stack},null,2));
  throw error;
}finally{
  await fetch(debug+'/json/close/'+target.id).catch(()=>{});
  socket.close();
}
