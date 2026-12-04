// Exercise the live Dataset Builder and its read-only dry-run through Edge DevTools.
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';

const base=process.env.ASSET_STUDIO_QA_URL||'http://127.0.0.1:8027';
const debug=process.env.ASSET_STUDIO_QA_CDP||'http://127.0.0.1:9367';
const output=path.resolve(process.env.ASSET_STUDIO_QA_REPORT||'reports/continual_learning/phase_03');
await fs.mkdir(output,{recursive:true});
const tab=await fetch(debug+'/json/new?about:blank',{method:'PUT'}).then(response=>response.json());
const socket=new WebSocket(tab.webSocketDebuggerUrl);
await new Promise((resolve,reject)=>{socket.onopen=resolve;socket.onerror=reject;});
let sequence=0;
const pending=new Map(),errors=[],checks={};
socket.onmessage=event=>{
  const item=JSON.parse(event.data);
  if(item.method==='Runtime.exceptionThrown')errors.push(item.params.exceptionDetails.exception?.description||item.params.exceptionDetails.text);
  if(item.method==='Runtime.consoleAPICalled'&&item.params.type==='error')
    errors.push(item.params.args.map(arg=>arg.value||arg.description).join(' '));
  if(!pending.has(item.id))return;
  const {resolve,reject,timeout}=pending.get(item.id);
  pending.delete(item.id);clearTimeout(timeout);
  if(item.error)reject(new Error(item.error.message));else resolve(item.result);
};
function send(method,params={}){
  return new Promise((resolve,reject)=>{
    const id=++sequence;
    const timeout=setTimeout(()=>{pending.delete(id);reject(new Error(method+' timed out'));},30000);
    pending.set(id,{resolve,reject,timeout});
    socket.send(JSON.stringify({id,method,params}));
  });
}
async function read(expression){
  const reply=await send('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true,userGesture:true});
  if(reply.exceptionDetails)throw new Error(reply.exceptionDetails.exception?.description||reply.exceptionDetails.text);
  return reply.result.value;
}
async function until(expression,timeout=60000){
  const finish=Date.now()+timeout;
  while(Date.now()<finish){const result=await read(expression);if(result)return result;await delay(200);}
  throw new Error('Timed out: '+expression);
}
async function snap(name){
  const value=await send('Page.captureScreenshot',{format:'png'});
  await fs.writeFile(path.join(output,name+'.png'),Buffer.from(value.data,'base64'));
}
const button=text=>'[...document.querySelectorAll("#page button")].find(item=>item.textContent.trim()==='+JSON.stringify(text)+')';

try{
  await send('Page.enable');await send('Runtime.enable');
  await send('Emulation.setDeviceMetricsOverride',{width:1536,height:1100,deviceScaleFactor:1,mobile:false});
  await send('Page.navigate',{url:base+'/ui/#dataset-builder'});
  await until('document.querySelector(".builder-controls select")?.value==="main-v4"');
  const last=await fetch(base+'/api/v1/dataset-builder/jobs/latest').then(response=>response.json());
  await read(button('Chạy dry-run')+'.click()');
  await until('(async()=>{const job=await fetch("/api/v1/dataset-builder/jobs/latest").then(res=>res.json());'+
    'return job?.id!=='+JSON.stringify(last?.id??null)+'&&job?.status==="complete"})()',95000);
  await until('Boolean(document.querySelector("[aria-label="+JSON.stringify("Phân bố theo lớp")+"] table"))',95000);
  assert.equal(await read('document.querySelectorAll("[aria-label="+JSON.stringify("Phân bố theo lớp")+"] tbody tr").length'),10);
  const job=await fetch(base+'/api/v1/dataset-builder/jobs/latest').then(response=>response.json());
  const result=job.result;
  assert.equal(job.status,'complete');
  assert.equal(result.audit.deep,true);
  assert.equal(result.distribution.train.historical,2000);
  assert.equal(result.quality_gate,'INSUFFICIENT_DATA');
  assert.equal(result.version,null);
  assert.equal((await fetch(base+'/api/v1/dataset-builder/versions').then(response=>response.json())).length,0);
  checks.dry_run={status:result.readiness.status,quality_gate:result.quality_gate,source:result.source,
    train_replay:result.distribution.train.historical,classes:10,versions:0};
  await snap('dataset_builder_desktop');
  await send('Emulation.setDeviceMetricsOverride',{width:390,height:840,mobile:true,deviceScaleFactor:2});
  await until('document.documentElement.clientWidth===390&&document.documentElement.scrollWidth<=391');
  await snap('dataset_builder_mobile');
  checks.viewport={width:390,dpr:2};
  assert.deepEqual(errors,[]);
  await fs.writeFile(path.join(output,'browser_verification.json'),JSON.stringify({passed:true,checks,errors},null,2));
  console.log(JSON.stringify(checks,null,2));
}catch(error){
  await snap('browser_failure').catch(()=>{});
  await fs.writeFile(path.join(output,'browser_verification.json'),JSON.stringify({passed:false,checks,errors,error:error.stack},null,2));
  throw error;
}finally{
  await fetch(debug+'/json/close/'+tab.id).catch(()=>{});
  socket.close();
}
