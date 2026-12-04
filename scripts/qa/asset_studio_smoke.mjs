// Browser acceptance against an isolated Asset Studio server and Edge DevTools.
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';
import {assertContract,traceSource} from './browser_contract.mjs';

const base=process.env.ASSET_STUDIO_QA_URL||'http://127.0.0.1:8019';
const debuggerBase=process.env.ASSET_STUDIO_QA_CDP||'http://127.0.0.1:9349';
const output=path.resolve(process.env.ASSET_STUDIO_QA_REPORT||'reports/asset_studio_ui');
await fs.mkdir(output,{recursive:true});
const target=await fetch(debuggerBase+'/json/new?about:blank',{method:'PUT'}).then(r=>r.json());
const socket=new WebSocket(target.webSocketDebuggerUrl);
await new Promise((resolve,reject)=>{socket.addEventListener('open',resolve,{once:true});socket.addEventListener('error',reject,{once:true});});
let counter=0;
const pending=new Map(),errors=[],checks={},assets=new Set();
socket.addEventListener('message',event=>{
  const msg=JSON.parse(event.data);
  if(msg.id){
    const call=pending.get(msg.id);
    if(!call)return;
    pending.delete(msg.id);clearTimeout(call.timer);
    if(msg.error)call.reject(new Error(JSON.stringify(msg.error)));else call.resolve(msg.result);
  }else if(msg.method==='Runtime.exceptionThrown')errors.push(msg.params.exceptionDetails.exception?.description||msg.params.exceptionDetails.text);
  else if(msg.method==='Runtime.consoleAPICalled'&&msg.params.type==='error')errors.push(msg.params.args.map(arg=>arg.value||arg.description).join(' '));
  else if(msg.method==='Network.responseReceived'&&msg.params.response.status<400){
    const pathname=new URL(msg.params.response.url).pathname;
    if(pathname.startsWith('/api/v1/results/')&&pathname.includes('/images/'))assets.add(pathname);
  }
});
function cdp(method,params={}){
  return new Promise((resolve,reject)=>{
    const id=++counter,timer=setTimeout(()=>{pending.delete(id);reject(new Error(method+' timed out'));},30000);
    pending.set(id,{resolve,reject,timer});socket.send(JSON.stringify({id,method,params}));
  });
}
async function read(expression,userGesture=false){
  const result=await cdp('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true,userGesture});
  if(result.exceptionDetails)throw new Error(result.exceptionDetails.exception?.description||result.exceptionDetails.text);
  return result.result?.value;
}
async function until(expression,limit=30000){
  const stop=Date.now()+limit;
  while(Date.now()<stop){const value=await read(expression);if(value)return value;await sleep(180);}
  throw new Error('Timed out: '+expression);
}
const click=selector=>read('document.querySelector('+JSON.stringify(selector)+').click()',true);
const state=expression=>'document.querySelector('+JSON.stringify(expression)+') !== null';
async function route(fragment,selector){
  const same=await read('(()=>{const next='+JSON.stringify('#'+fragment)+'; const same=location.hash===next; window.qaPrevious=document.querySelector("#page").firstElementChild;location.hash=next;return same;})()');
  await until(state(selector)+(same?'':' && document.querySelector("#page").firstElementChild!==window.qaPrevious'));
  await read('window.qaPrevious=null');
}
async function screenshot(name){
  const {data}=await cdp('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});
  await fs.writeFile(path.join(output,name+'.png'),Buffer.from(data,'base64'));
}
async function viewport(width,height){
  await cdp('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile:width<600});
}
async function fits(width,name){
  const actual=await read('Math.max(document.documentElement.scrollWidth,document.body.scrollWidth)');
  assert.ok(actual<=width+1,name+' viewport '+width+' measured '+actual);
}
async function key(name,shift=false){
  for(const type of ['keyDown','keyUp'])await cdp('Input.dispatchKeyEvent',{type,key:name,code:name,
    windowsVirtualKeyCode:{Tab:9,Escape:27}[name],modifiers:shift?8:0});
}
async function pointerClick(selector){
  const [x,y]=await read('(()=>{const el=document.querySelector('+JSON.stringify(selector)+');el.scrollIntoView({block:"center"});const rect=el.getBoundingClientRect();return [rect.x+rect.width/2,rect.y+rect.height/2];})()');
  for(const type of ['mousePressed','mouseReleased'])await cdp('Input.dispatchMouseEvent',{type,button:'left',x,y,clickCount:1});
}
async function selectValue(selector,value){
  await read('(()=>{const c=document.querySelector('+JSON.stringify(selector)+');c.value='+JSON.stringify(value)+';c.dispatchEvent(new Event("change",{bubbles:true}));})()');
}
async function addAspectFixture(size){
  await read('('+String(async function fixture([width,height]){
    const photo=new Image();photo.src='./assets/sample.jpg';await photo.decode();
    const canvas=document.createElement('canvas');
    canvas.width=width;canvas.height=height;
    const croppedWidth=Math.min(photo.naturalWidth,photo.naturalHeight*width/height);
    const croppedHeight=croppedWidth*height/width;
    canvas.getContext('2d').drawImage(photo,(photo.naturalWidth-croppedWidth)/2,(photo.naturalHeight-croppedHeight)/2,
      croppedWidth,croppedHeight,0,0,width,height);
    const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',.9));
    const data=new DataTransfer();
    data.items.add(new File([blob],'qa-'+width+'x'+height+'.jpg',{type:'image/jpeg'}));
    document.querySelector('.dropzone').dispatchEvent(new DragEvent('drop',{bubbles:true,cancelable:true,dataTransfer:data}));
  })+')('+JSON.stringify(size)+')');
}
async function geometryMatches(image){
  const boxes=await read('Array.from(document.querySelectorAll(".box-group>rect:first-child"), node => ["x","y","width","height"].map(k=>+node.getAttribute(k)))');
  assert.equal(boxes.length,image.detections.length);
  for(const [index,values] of boxes.entries()){
    const {x1,y1,x2,y2}=image.detections[index].bbox;
    [x1,y1,x2-x1,y2-y1].forEach((value,k)=>assert.ok(Math.abs(value-values[k])<1e-6));
  }
  const layout=await read('(()=>{const image=document.querySelector(".photo-canvas img").getBoundingClientRect();const svg=document.querySelector(".box-layer").getBoundingClientRect();return [image.width,image.height,svg.width,svg.height,image.left-svg.left,image.top-svg.top];})()');
  assert.ok(layout[0]>0&&Math.abs(layout[0]/layout[1]-image.width/image.height)<.015);
  assert.ok(Math.abs(layout[0]-layout[2])<1&&Math.abs(layout[1]-layout[3])<1);
  assert.ok(Math.abs(layout[4])<1&&Math.abs(layout[5])<1);
}
async function primaryContrast(){
  return read('('+String(function computedContrast(){
    const style=getComputedStyle(document.querySelector('.page-head .primary'));
    const luminance=value=>value.match(/\d+(?:\.\d+)?/g).slice(0,3).map(Number).reduce((sum,value,i)=>{
      const c=value/255, linear=c<=.04045?c/12.92:((c+.055)/1.055)**2.4;
      return sum+linear*[.2126,.7152,.0722][i];
    },0);
    const a=luminance(style.color),b=luminance(style.backgroundColor);
    return (Math.max(a,b)+.05)/(Math.min(a,b)+.05);
  })+')()');
}
async function readDownload(file){
  for(let attempt=0;attempt<50;attempt++){
    try{return await fs.readFile(path.join(output,'exports',file),'utf8');}
    catch(error){if(error.code!=='ENOENT')throw error;await sleep(100);}
  }
  throw new Error('Download did not complete: '+file);
}
const api=(url,init)=>fetch(base+url,init).then(async response=>{
  assert.ok(response.ok,url+' '+response.status+' '+(response.ok?'':await response.text()));
  return response.json();
});

try{
  await cdp('Page.enable');await cdp('Runtime.enable');await cdp('DOM.enable');await cdp('Network.enable');
  await cdp('Page.addScriptToEvaluateOnNewDocument',{source:'('+traceSource+')()'});
  await viewport(1440,960);
  await cdp('Page.navigate',{url:base+'/ui/'});
  await until('document.querySelectorAll(".kpi").length===5 && document.querySelectorAll(".ap-row").length===10');
  if(await read('document.documentElement.dataset.theme==="dark"'))await click('#theme-toggle');
  const lightContrast=await primaryContrast();
  await screenshot('desktop_dashboard');
  await click('#theme-toggle');await screenshot('desktop_dashboard_dark');
  const darkContrast=await primaryContrast();
  assert.ok(lightContrast>=4.5&&darkContrast>=4.5);
  checks.primary_button_contrast={light:lightContrast,dark:darkContrast};
  await click('#theme-toggle');
  const stats=await api('/api/v1/results/stats');
  const displayed=await read('Array.from(document.querySelectorAll(".kpi strong"),node=>node.textContent)');
  assert.deepEqual(displayed,[stats.jobs,stats.images,stats.detections,10,stats.feedback].map(value=>Intl.NumberFormat('vi-VN').format(value)));
  assert.ok(await read('document.querySelector("#sidebar-close").hidden'));
  const collapsed=await read('document.documentElement.classList.contains("collapsed")');
  await click('#nav-toggle');
  assert.equal(await read('document.documentElement.classList.contains("collapsed")'),!collapsed);
  await click('#nav-toggle');
  for(const width of [1920,1440,1366,1024,850,768,650,390,320]){
    await viewport(width,900);await sleep(180);
    await fits(width,'dashboard');
  }
  await screenshot('mobile_dashboard');
  checks.dashboard_widths=[1920,1440,1366,1024,850,768,650,390,320];
  await click('#nav-toggle');assert.ok(await read('document.documentElement.classList.contains("drawer")'));
  assert.ok(await read('document.querySelector(".main-shell").inert'));
  await read('Array.from(document.querySelectorAll("#nav a")).at(-1).focus()');
  await key('Tab');
  assert.ok(await read('document.activeElement.classList.contains("brand")'));
  await key('Escape');
  assert.equal(await read('document.documentElement.classList.contains("drawer")'),false);
  assert.equal(await read('document.activeElement.id'),'nav-toggle');
  await viewport(1440,960);
  await selectValue('.dashboard-grid select','30');
  await click('.page-head button');
  assert.equal(await read('document.querySelector(".dashboard-grid select").value'),'30');
  await selectValue('.dashboard-grid select','custom');
  await read('document.querySelector(".date-range button").click()');
  await until(state('.activity-body .line-chart'));
  await click('a[href="#detect?sample=1"]');
  await until('document.querySelectorAll(".upload-item").length===1');
  await click('.upload-item .icon-button');
  assert.equal(await read('document.activeElement.id'),'choose-images');
  await route('detect','#upload-form');
  await click('.dropzone button:nth-of-type(2)');
  await until('document.querySelectorAll(".upload-item").length===1 && !document.querySelector(".run-button").disabled');
  await click('.run-button');
  await until(state('.photo-canvas .box-layer'),150000);
  const single=(await api('/api/v1/results?limit=1&kind=detection')).items[0];
  const job=await api('/api/v1/results/'+single.id);
  assert.equal(job.number_of_images,1);
  assert.ok(job.raw_total>0);
  await geometryMatches(job.images[0]);
  await click('.detection-pick');assert.equal(await read('document.querySelectorAll(".box-group.selected").length'),1);
  await click('[aria-label="Phóng to"]');assert.equal(await read('document.querySelector(".viewer-zoom").textContent'),'125%');
  const before=await read('document.querySelector(".image-display").style.transform');
  await read('document.querySelector(".viewer-viewport").dispatchEvent(new KeyboardEvent("keydown",{key:"ArrowRight",cancelable:true}))');
  assert.notEqual(await read('document.querySelector(".image-display").style.transform'),before);
  await click('[aria-label="Vừa khung / đặt lại"]');assert.equal(await read('document.querySelector(".viewer-zoom").textContent'),'100%');
  await pointerClick('[aria-label="Toàn màn hình"]');
  await until('document.fullscreenElement?.classList.contains("viewer") || document.querySelector(".viewer-fallback[open]")');
  const fullscreenMode=await read('document.fullscreenElement?"native":"dialog"');
  await geometryMatches(job.images[0]);
  await click('[aria-label="Thoát toàn màn hình"]');
  await until('!document.fullscreenElement && !document.querySelector(".viewer-fallback[open]")');
  await read('document.querySelector(".viewer").requestFullscreen=undefined');
  await click('[aria-label="Toàn màn hình"]');
  await until(state('.viewer-fallback[open]'));
  await key('Escape');
  await until('!document.querySelector(".viewer-fallback[open]")');
  assert.equal(await read('document.activeElement.getAttribute("aria-label")'),'Toàn màn hình');
  checks.fullscreen={initial_mode:fullscreenMode,explicit_exit:true,fallback_escape:true};
  await read('(()=>{const c=document.querySelector(".viewer-tools select");c.value="compare";c.dispatchEvent(new Event("change"))})()');
  assert.equal(await read('document.querySelectorAll(".compare-cell img").length'),2);
  await read('(()=>{const c=document.querySelector(".viewer-tools select");c.value="boxes";c.dispatchEvent(new Event("change")); window.scrollTo(0,document.querySelector(".result-output").offsetTop-80)})()');
  const classId=job.images[0].detections[0].class_id;
  await read('(()=>{const c=document.querySelector(".result-filters select");c.value='+JSON.stringify(String(classId))+';c.dispatchEvent(new Event("change"))})()');
  assert.equal(await read('document.querySelectorAll(".box-group").length'),job.images[0].detections.filter(item=>item.class_id===classId).length);
  await read('(()=>{const c=document.querySelector(".result-filters select");c.value="";c.dispatchEvent(new Event("change"))})()');
  await fs.mkdir(path.join(output,'exports'),{recursive:true});
  await cdp('Page.setDownloadBehavior',{behavior:'allow',downloadPath:path.join(output,'exports')});
  await click('.export-actions button:nth-of-type(1)');
  await click('.export-actions button:nth-of-type(2)');
  const basename='asset-'+job.id.slice(0,12);
  assert.match(await readDownload(basename+'.csv'),/^\uFEFF"Ảnh","Lớp"/);
  assert.deepEqual(JSON.parse(await readDownload(basename+'.json')),job);
  await click('.export-actions a:nth-child(1)');
  await click('.export-actions a:nth-child(2)');
  await selectValue('.viewer-tools select','annotated');
  await until('document.querySelector(".photo-canvas img").complete && document.querySelector(".photo-canvas img").naturalWidth>0');
  await click('.detection-pick');
  assert.equal(await read('document.querySelector(".viewer-tools select").value'),'boxes');
  await until('document.querySelector(".photo-canvas img").complete');
  const pdf=await cdp('Page.printToPDF',{printBackground:true});
  assert.equal(Buffer.from(pdf.data,'base64').subarray(0,5).toString(),'%PDF-');
  await read('window.qaPrint=0; window.print=()=>window.qaPrint++');
  await click('.export-actions button:last-child');
  assert.equal(await read('window.qaPrint'),1);
  const copyStatus=await read('(()=>{const button=[...document.querySelectorAll(".export-actions button")].find(b=>b.textContent==="Sao chép");button.click();return true;})()',true);
  assert.equal(copyStatus,true);
  await until('Array.from(document.querySelectorAll(".toast")).some(n=>/sao chép/i.test(n.textContent))');
  checks.copy_reported=await read('Array.from(document.querySelectorAll(".toast")).some(n=>n.textContent.includes("Đã sao chép tóm tắt"))?"copied":"permission_message"');
  await screenshot('desktop_detection');
  checks.detection={objects:job.raw_total,box_coordinates_match:true,zoom:true,pan:true,comparison:true,class_filter:true,exports:true};
  await click('.result-pane .panel-head button');
  await until('document.getElementById("feedback-dialog").open');
  assert.equal(await read('document.querySelector("#feedback-expected").value'),'');
  await click('#feedback-submit');
  assert.equal(await read('document.querySelector("#feedback-expected").validity.valueMissing'),true);
  await selectValue('#feedback-expected','0');
  const note='Isolated browser acceptance <img src=x onerror="window.qaInjected=true">';
  await read('document.getElementById("feedback-note").value='+JSON.stringify(note)+';document.getElementById("feedback-submit").click()');
  await until('document.getElementById("feedback-message").textContent.includes("Đã lưu")');
  assert.equal(await read('document.getElementById("feedback-submit").disabled'),true);
  assert.equal(await read('document.querySelectorAll("#feedback-list img").length'),0);
  assert.notEqual(await read('window.qaInjected'),true);
  await click('#feedback-close');
  assert.ok(await read('!document.querySelector("#feedback-preview").hasAttribute("src")'));
  await route('feedback','.table-wrap');
  assert.ok(await read('document.querySelector("tbody").textContent.includes("Isolated browser acceptance")'));
  await click('tbody a[href^="#result/'+job.id+'"]');
  await until(state('.box-layer'));
  assert.equal(await read('document.querySelectorAll(".box-group").length'),job.raw_total);
  checks.feedback_and_archived_snapshot=true;
  await route('batch','#upload-form');
  const tree=await cdp('DOM.getDocument');
  const {nodeId}=await cdp('DOM.querySelector',{nodeId:tree.root.nodeId,selector:'input[type=file]'});
  const files=['frontend/web/assets/sample.jpg','test_images/phong_03.jpg'].map(file=>path.resolve(file));
  await cdp('DOM.setFileInputFiles',{nodeId,files});
  await until('document.querySelectorAll(".upload-item").length===2 && !document.querySelector(".run-button").disabled');
  await selectValue('.queue-toolbar select','list');
  assert.ok(await read('document.querySelector(".upload-queue").classList.contains("list-mode")'));
  await read('Array.from(document.querySelectorAll(".option-stack input")).at(-1).click()');
  await click('.run-button');
  await until('document.querySelectorAll(".image-tab").length===2',150000);
  const inventory=(await api('/api/v1/results?limit=1&kind=inventory')).items[0];
  assert.equal(inventory.number_of_images,2);
  assert.equal((await api('/api/v1/results/'+inventory.id)).options.deduplicate,true);
  await click('.image-tab:nth-child(2)');
  assert.ok(await read('document.querySelector(".viewer-meta").textContent.includes("phong_03.jpg")'));
  checks.batch={images:inventory.number_of_images,objects:inventory.raw_total};
  await route('detect','#upload-form');
  await addAspectFixture([600,600]);
  await until('document.querySelectorAll(".upload-item").length===1 && !document.querySelector(".run-button").disabled');
  await click('.run-button');await until(state('.box-layer'),150000);
  const square=await api('/api/v1/results/'+(await api('/api/v1/results?limit=1&kind=detection')).items[0].id);
  assert.equal(square.images[0].width,square.images[0].height);
  await geometryMatches(square.images[0]);
  await addAspectFixture([540,780]);
  await until('document.querySelector(".upload-title")?.textContent.includes("540x780") && !document.querySelector(".run-button").disabled');
  await click('.run-button');
  await until('document.querySelector(".viewer-meta")?.textContent.includes("540x780")',150000);
  const portrait=await api('/api/v1/results/'+(await api('/api/v1/results?limit=1&kind=detection')).items[0].id);
  assert.ok(portrait.images[0].height>portrait.images[0].width);
  for(const [testJob,ratio] of [[job,'landscape'],[square,'square'],[portrait,'portrait']]){
    await route('result/'+testJob.id,'.box-layer');
    for(const width of [1440,768,390,320]){
      await viewport(width,850);await sleep(100);
      await fits(width,ratio);await geometryMatches(testJob.images[0]);
    }
  }
  checks.aspect_ratio_boxes={landscape:job.raw_total,square:square.raw_total,portrait:portrait.raw_total,widths:[1440,768,390,320]};
  await viewport(1440,960);
  await route('detect?sample=1','.upload-item');
  await until('!document.querySelector(".run-button").disabled');
  await read('document.querySelector("#confidence").value="100";document.querySelector("#upload-form").requestSubmit()');
  await until('Array.from(document.querySelectorAll(".result-output button")).some(b=>b.textContent==="Thử lại ở 25%")',150000);
  await click('.queue-toolbar button');
  assert.equal(await read('document.querySelector(".run-button").disabled'),true);
  assert.equal(await read('Array.from(document.querySelectorAll(".result-output button")).some(b=>b.textContent==="Thử lại ở 25%")'),false);
  checks.empty_result_and_removed_retry=true;
  await route('history','.job-cell');
  await read('document.querySelector("input[type=search]").value='+JSON.stringify(inventory.id)+'; document.querySelector(".filters button[type=submit]").click()');
  await until('document.querySelectorAll(".job-cell").length===1 && document.querySelector(".job-cell").getAttribute("href").includes('+JSON.stringify(inventory.id)+')');
  checks.history_filter=true;
  await read('document.querySelector("input[type=search]").value="qa-impossible-search-token"; document.querySelector(".filters").requestSubmit()');
  await until('document.querySelector("#page").textContent.includes("Không có phiên phù hợp")');
  await click('.placeholder button');
  await until(state('.job-cell'));
  await route('classes','.class-card');
  assert.equal(await read('document.querySelectorAll(".class-card").length'),10);
  await selectValue('select[aria-label="Sắp xếp danh mục"]','name');
  const category=await read('new URLSearchParams(document.querySelector(".class-card a").hash.split("?")[1]).get("class")');
  await click('.class-card a');
  await until(state('.filters'));
  assert.equal(await read('document.querySelectorAll(".filters select")[1].value'),category);
  await route('performance','.ap-row');
  assert.equal(await read('document.querySelectorAll(".ap-row").length'),10);
  assert.equal(await read('document.querySelector("#toasts").children.length'),0);
  const performance=await api('/api/v1/workspace/performance');
  const current=await api('/api/v1/models/current');
  assert.equal(performance.model_id,current.model_id);
  assert.ok(performance.records.every(report=>report.role==='serving'?report.model_id===current.model_id:report.model_id!==current.model_id));
  const testReport=performance.records.find(report=>report.role==='serving'&&report.split==='test');
  const reached=Object.values(testReport.per_class).filter(metrics=>metrics.map50!=null&&metrics.map50>=performance.target).length;
  assert.ok(await read('document.querySelector(".quality-summary").textContent.includes('+JSON.stringify(reached+' / 10 lớp đạt')+')'));
  const candidateOptions=await read('Array.from(document.querySelectorAll("select")).find(s=>s.getAttribute("aria-label")==="Chọn ứng viên so sánh")?.options.length||0');
  if(candidateOptions>1)await selectValue('select[aria-label="Chọn ứng viên so sánh"]','1');
  await screenshot('desktop_performance');
  await route('dataset','.milestone-cell');
  assert.equal(await read('document.querySelectorAll(".milestone-cell").length'),10);
  await selectValue('select[aria-label="Chọn dataset báo cáo"]','1');
  assert.ok(await read('document.querySelector(".page-stack").textContent.includes("Standard V2")'));
  await route('training','.line-chart');
  await click('.page-head button');
  await until('!document.querySelector(".page-head button").disabled');
  await cdp('Network.enable');
  await cdp('Network.setBlockedURLs',{urls:['*/api/v1/workspace/dataset']});
  await route('dataset','.placeholder');
  await until('document.querySelector("#page").textContent.includes("Không tải được dữ liệu")');
  await cdp('Network.setBlockedURLs',{urls:[]});
  await click('.placeholder button');
  await until(state('.milestone-cell'));
  checks.network_error_and_retry=true;
  await route('settings','.settings-grid');
  await click('#theme-toggle');
  const theme=await read('document.documentElement.dataset.theme');
  assert.equal(await read('document.querySelector(".settings-grid select").value'),theme);
  const traceBeforeReload=await read('window.qaTrace.requests');
  await cdp('Page.reload');await until(state('.settings-grid'));
  assert.equal(await read('document.documentElement.dataset.theme'),theme);
  await click('.settings-grid .panel:last-child button');
  await until('!document.querySelector(".settings-grid .panel:last-child button").disabled');
  assert.equal((await fetch(base+'/docs')).status,200);
  await route('guide','.guide-grid');
  const pages=[['overview','.ap-row'],['detect','#upload-form'],['batch','#upload-form'],['history','.job-cell'],['result/'+single.id,'.box-layer'],
    ['classes','.class-card'],['feedback','.table-wrap'],['performance','.ap-row'],['dataset','.milestone-cell'],['training','.line-chart'],
    ['settings','.settings-grid'],['guide','.guide-grid']];
  for(const width of [1440,768,390,320]){
    if(width===768||width===320)await click('#theme-toggle');
    await viewport(width,844);
    for(const [fragment,selector] of pages){
      await route(fragment,selector);
      await fits(width,fragment);
      const unnamed=await read('Array.from(document.querySelectorAll("button, a[href]")).filter(c=>c.getClientRects().length&&getComputedStyle(c).visibility!=="hidden"&&!c.closest("[inert]")&&!c.hasAttribute("aria-hidden")&&!(c.textContent.trim()||c.getAttribute("aria-label"))).length');
      assert.equal(unnamed,0,'unnamed control '+fragment);
    }
  }
  await screenshot('mobile_guide');
  checks.monitoring_settings_and_mobile_routes=true;
  await cdp('HeapProfiler.collectGarbage');
  const heapAfterPages=(await cdp('Runtime.getHeapUsage')).usedSize;
  for(let cycle=0;cycle<5;cycle++){
    await route('detect?sample=1','.upload-item');
    await route('result/'+single.id,'.box-layer');
    await route('guide','.guide-grid');
  }
  await cdp('HeapProfiler.collectGarbage');
  const heapAfterCycles=(await cdp('Runtime.getHeapUsage')).usedSize;
  const retained=await read('window.qaTrace.resources()');
  assert.deepEqual(retained,{urls:0,observers:0});
  assert.ok(heapAfterCycles-heapAfterPages<3*1024*1024);
  checks.resource_cleanup={cycles:5,active:retained,heap_after_pages_bytes:heapAfterPages,heap_after_cycles_bytes:heapAfterCycles};
  const spec=await api('/openapi.json');
  const trace=[...traceBeforeReload,...await read('window.qaTrace.requests'),...Array.from(assets,path=>({path,method:'GET',fields:[]}))];
  checks.contract={request_count:trace.length,operations:assertContract(spec,trace)};
  assert.equal(checks.contract.operations.length,17);
  const checkedIn=JSON.parse(await fs.readFile('contracts/openapi.json','utf8'));
  assert.deepEqual(spec,checkedIn,'OpenAPI export differs from running API');
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify(checks,null,2));
  await fs.writeFile(path.join(output,'browser_verification.json'),JSON.stringify({passed:true,checks,errors},null,2));
}catch(error){
  await screenshot('browser_failure').catch(()=>{});
  await fs.writeFile(path.join(output,'browser_verification.json'),JSON.stringify({passed:false,checks,errors,error:error.stack},null,2));
  throw error;
}finally{
  await fetch(debuggerBase+'/json/close/'+target.id).catch(()=>{});
  socket.close();
}
