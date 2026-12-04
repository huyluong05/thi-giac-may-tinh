// Verify the wizard against the real read-only screens on an existing local Asset Studio.
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {assertContract,traceSource} from './browser_contract.mjs';

const base=process.env.ASSET_STUDIO_QA_URL||'http://127.0.0.1:8000';
const debug=process.env.ASSET_STUDIO_QA_CDP||'http://127.0.0.1:9371';
const output=path.resolve(process.env.ASSET_STUDIO_QA_REPORT||'reports/continual_learning/phase_03/acceptance');
const tab=await fetch(debug+'/json/new?about:blank',{method:'PUT'}).then(response=>response.json());
const socket=new WebSocket(tab.webSocketDebuggerUrl);
await new Promise((resolve,reject)=>{socket.onopen=resolve;socket.onerror=reject;});
const pending=new Map(),errors=[],checks={};
let sequence=0;
socket.onmessage=event=>{
  const item=JSON.parse(event.data);
  if(item.method==='Runtime.exceptionThrown')errors.push(item.params.exceptionDetails.text);
  const call=pending.get(item.id);
  if(!call)return;
  pending.delete(item.id);clearTimeout(call.timeout);
  if(item.error)call.reject(new Error(item.error.message));else call.resolve(item.result);
};
function send(method,params={}){
  return new Promise((resolve,reject)=>{
    const id=++sequence;
    const timeout=setTimeout(()=>{pending.delete(id);reject(new Error(method+' timed out'));},45000);
    pending.set(id,{resolve,reject,timeout});socket.send(JSON.stringify({id,method,params}));
  });
}
async function read(expression){
  const reply=await send('Runtime.evaluate',{expression,returnByValue:true});
  if(reply.exceptionDetails)throw new Error(reply.exceptionDetails.exception?.description||reply.exceptionDetails.text);
  return reply.result.value;
}
async function until(expression){
  const end=Date.now()+90000;
  while(Date.now()<end){
    const result=await read(expression);
    if(result)return result;
    await delay(200);
  }
  throw new Error('Timed out: '+expression);
}
async function visit(hash,expression){
  await read('location.hash='+JSON.stringify(hash));
  await until(expression);
}
async function screenshot(name){
  const value=await send('Page.captureScreenshot',{format:'png'});
  await fs.writeFile(path.join(output,name+'.png'),Buffer.from(value.data,'base64'));
}

await fs.mkdir(output,{recursive:true});
try{
  await send('Runtime.enable');await send('Page.enable');
  await send('Page.addScriptToEvaluateOnNewDocument',{source:'('+traceSource+')()'});
  await send('Emulation.setDeviceMetricsOverride',{width:1440,height:1080,deviceScaleFactor:1,mobile:false});
  await send('Page.navigate',{url:base+'/ui/#data-completion'});
  const wizard='document.querySelectorAll("#page .completion-collection section").length===3';
  await until(wizard);
  const status=await fetch(base+'/api/v1/dataset-builder/completion').then(response=>response.json());
  const schema=await fetch(base+'/openapi.json').then(response=>response.json());
  const counts=await read('[...document.querySelectorAll("#page .completion-queue")].map(list=>list.children.length)');
  assert.deepEqual(counts,[status.queue.pending.length,status.queue.pending.filter(row=>row.candidate).length]);
  assert.equal(await read('document.querySelectorAll("#page tbody tr").length'),10);
  assert.equal(await read('document.querySelector("a[data-page=data-completion]").getAttribute("aria-current")'),'page');
  assert.equal(await read('document.querySelector("#page .panel:last-child button.primary").disabled'),
    Boolean(status.readiness.publication_missing.length)||!status.versions.length);
  checks.wizard={pending:counts[0],negative_candidates:counts[1],class_rows:10};
  await screenshot('completion_desktop');
  if(status.queue.pending.length){
    await read('document.querySelector("#page .completion-queue li a.button").click()');
    await until('Boolean(document.querySelector("#page .annotation-inspector select"))');
    checks.review={
      sample:await read('new URLSearchParams(location.hash.split("?")[1]).get("sample")'),
      can_approve:await read('[...document.querySelectorAll("#page button")].some(b=>b.textContent.trim()==="Duyệt ảnh")'),
      can_confirm_negative:await read('[...document.querySelectorAll("#page button")].some(b=>b.textContent.trim()==="Xác nhận ảnh nền")')
    };
    assert.equal(checks.review.sample,status.queue.pending[0].id);
    assert.ok(checks.review.can_approve&&checks.review.can_confirm_negative);
  }
  await visit('camera?purpose=holdout&source=video',
    '[...document.querySelectorAll("#page select")].some(s=>s.value==="holdout")');
  assert.equal(await read('[...document.querySelectorAll("#page select")].some(s=>s.value==="video")'),true);
  await visit('dataset-builder?intake=1&purpose=val',
    '[...document.querySelectorAll("#page details[open] select")].some(s=>s.value==="val")');
  checks.links={holdout_video:true,validation_mobile_photos:true};
  await send('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:true});
  await visit('data-completion',wizard);
  const screen=await read('({viewport:document.documentElement.clientWidth,content:document.documentElement.scrollWidth})');
  assert.equal(screen.viewport,390);
  assert.ok(screen.content<=391,JSON.stringify(screen));
  await screenshot('completion_mobile');
  checks.mobile=screen;
  checks.contract=assertContract(schema,await read('window.qaTrace.requests'));
  assert.deepEqual(errors,[]);
  await fs.writeFile(path.join(output,'completion_browser.json'),JSON.stringify({passed:true,checks,errors},null,2));
  console.log(JSON.stringify(checks,null,2));
} catch(error){
  await screenshot('completion_browser_failure').catch(()=>{});
  throw error;
} finally{
  await fetch(debug+'/json/close/'+tab.id).catch(()=>{});
  socket.close();
}
