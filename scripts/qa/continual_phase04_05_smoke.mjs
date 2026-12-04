// Read-only browser verification against the local Auto Learning Center.
import fs from 'node:fs/promises';
import assert from 'node:assert/strict';
import {setTimeout as delay} from 'node:timers/promises';

const debug=process.env.ASSET_STUDIO_QA_CDP||'http://127.0.0.1:9376';
const base=process.env.ASSET_STUDIO_QA_URL||'http://127.0.0.1:8035';
const work=process.env.ASSET_STUDIO_QA_REPORT||'reports/continual_learning/phase_04_05';
const tab=await fetch(debug+'/json/new?about:blank',{method:'PUT'}).then(r=>r.json());
const ws=new WebSocket(tab.webSocketDebuggerUrl);
await new Promise((ok,no)=>{ws.onopen=ok;ws.onerror=no;});
const calls=new Map(), errors=[];
let id=0;
ws.onmessage=e=>{
  const item=JSON.parse(e.data);
  if(item.method==='Runtime.exceptionThrown')errors.push(item.params.exceptionDetails.text);
  const callback=calls.get(item.id);
  if(callback){calls.delete(item.id);callback(item);}
};
const send=(method,params={})=>new Promise((ok,no)=>{
  const token=++id;
  const deadline=setTimeout(()=>no(Error(method+' timed out')),15000);
  calls.set(token,data=>{clearTimeout(deadline);if(data.error)no(Error(data.error.message));else ok(data.result);});
  ws.send(JSON.stringify({id:token,method,params}));
});
async function read(expression){
  const value=await send('Runtime.evaluate',{expression,returnByValue:true});
  if(value.exceptionDetails)throw Error(value.exceptionDetails.text);
  return value.result.value;
}
async function wait(expression){
  for(let count=0;count<250;count++){
    const result=await read(expression);
    if(result)return result;
    await delay(250);
  }
  throw Error('Timeout: '+expression);
}
async function capture(name){
  const img=await send('Page.captureScreenshot',{format:'png'});
  await fs.writeFile(work+'/'+name+'.png',Buffer.from(img.data,'base64'));
}
try{
  await fs.mkdir(work,{recursive:true});
  await send('Page.enable');await send('Runtime.enable');
  await send('Emulation.setDeviceMetricsOverride',{width:1440,height:1080,deviceScaleFactor:1,mobile:false});
  await send('Page.navigate',{url:base+'/ui/#continual-learning'});
  await wait('document.querySelectorAll("#page .kpi").length===4');
  const commands=await read('[...document.querySelectorAll("#page button")].map(x=>[x.textContent.trim(),x.disabled])');
  for(const label of ['Build dataset','Train thử nghiệm','Khôi phục model']){
    assert.equal(commands.find(row=>row[0]===label)?.[1],true,label);
  }
  assert.ok(commands.some(row=>row[0]==='Bật Auto Learning'&&!row[1]));
  await capture('auto_learning_desktop');
  await send('Emulation.setDeviceMetricsOverride',{width:390,height:840,deviceScaleFactor:1,mobile:true});
  const screen=await wait('document.documentElement.clientWidth===390&&document.documentElement.scrollWidth===390&&({width:document.documentElement.clientWidth,scroll:document.documentElement.scrollWidth})');
  await capture('auto_learning_mobile');
  assert.equal(screen.scroll,390,JSON.stringify(await read('Array.from(document.querySelectorAll("#page *")).filter(el=>el.getBoundingClientRect().right>391).slice(0,10).map(el=>[el.tagName,el.className])')));
  assert.deepEqual(errors,[]);
  const report={passed:true,desktop:1440,mobile:screen,disabled_commands:commands.filter(row=>row[1]).map(row=>row[0]),errors};
  if(process.env.ASSET_STUDIO_QA_PHASE06==='1'){
    await read('location.hash="camera?target=7"');
    await wait('document.querySelector(".camera-guidance")?.textContent.includes("ảnh đại diện")');
    await capture('guided_collection_mobile');
    await read('location.hash="learning"');
    await wait('Array.from(document.querySelectorAll("#page h2")).some(x=>x.textContent==="Lỗi trên ảnh train đã duyệt")');
    await capture('review_diagnostics_mobile');
    assert.deepEqual(errors,[]);
    report.phase06={guided_by_purpose:true,review_diagnostics:true,serving_state_read_only:true};
  }
  if(process.env.ASSET_STUDIO_QA_PHASE07==='1'){
    const request=path=>fetch(base+'/api/v1/'+path).then(response=>response.json());
    const [completion,policy]=await Promise.all([request('dataset-builder/completion'),request('continual-learning/policy')]);
    const first=completion.collection.classes[0];
    const fold=first.splits.final_holdout;
    const boxes=policy.benchmark_objects-fold.ground_truth;
    const sources=Math.max(fold.sources_missing,policy.benchmark_groups-fold.source_groups);
    await read('location.hash="continual-learning"');
    await wait('document.querySelector("#page a[href=\'#data-completion?focus=coverage\']")!==null');
    await read('document.querySelector("#page a[href=\'#data-completion?focus=coverage\']").click()');
    await wait('document.activeElement?.textContent==="3. Thu benchmark độc lập"');
    const rows=await read('[...document.querySelectorAll("#page table tbody tr")].map(row=>row.textContent)');
    assert.equal(rows.length,completion.collection.classes.length);
    if(boxes>0)assert.ok(rows[0].includes(boxes+' box đã duyệt'));
    if(sources>0)assert.ok(rows[0].includes(sources+' nhóm nguồn'));
    await capture('coverage_mobile');
    await read('location.hash="data-completion?focus=background"');
    await wait('document.activeElement?.textContent==="2. Xác nhận ảnh nền"');
    const candidates=await read('document.activeElement.closest("section")?.querySelectorAll("a[href*=\'sample=\']").length');
    assert.equal(candidates,completion.queue.pending.filter(row=>row.candidate).length);
    assert.deepEqual(errors,[]);
    report.phase07={exact_benchmark_deficits:true,coverage_rows:rows.length,background_review_links:candidates};
  }
  if(process.env.ASSET_STUDIO_QA_PHASE08==='1'){
    const dashboard=await fetch(base+'/api/v1/annotations/learning').then(response=>response.json());
    await read('location.hash="learning"');
    await wait('Array.from(document.querySelectorAll("#page h2")).some(x=>x.textContent==="Mục tiêu nghiên cứu AP50 ≥ 98%")');
    const research=await read(`(()=>{const panel=[...document.querySelectorAll('#page section')].find(
      el=>el.querySelector('h2')?.textContent==='Mục tiêu nghiên cứu AP50 ≥ 98%');
      panel.scrollIntoView({block:'start'});return {rows:panel.querySelectorAll('tbody tr').length,text:panel.textContent};})()`);
    assert.equal(research.rows,10);
    assert.ok(research.text.includes(dashboard.research_target.insufficient_classes+' lớp thiếu xác nhận'));
    await capture('research_target_mobile');
    await read('location.hash="camera?target=9"');
    await wait('document.querySelector("#page")?.textContent.includes("Lớp nên thu thập")');
    assert.equal(await read('document.documentElement.scrollWidth'),390);
    await capture('adaptive_camera_mobile');
    assert.deepEqual(errors,[]);
    report.phase08={research_classes:research.rows,unconfirmed_classes:dashboard.research_target.insufficient_classes,
      adaptive_camera:true};
  }
  await fs.writeFile(work+'/browser_verification.json',JSON.stringify(report,null,2));
  console.log(JSON.stringify(report));
} finally {
  ws.close();
  await fetch(debug+'/json/close/'+tab.id).catch(()=>{});
}
