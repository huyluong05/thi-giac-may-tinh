import test from 'node:test';
import assert from 'node:assert/strict';
import {api,endpoint} from '../web/api.mjs';
import {requestOptions,csvText,clippedBox,CLASS_NAMES} from '../web/helpers.mjs';
import {defaults,loadPreferences,savePreferences} from '../web/preferences.mjs';
import {signatureMatches,targetState} from '../web/monitoring.mjs';
import {displayAp50} from '../web/ui.mjs';

test('inventory is explicit even for one file and preserves IoU',()=>{
  const file=new File(['image'],'sample.jpg');
  const {url,body}=requestOptions([file],{kind:'inventory',confidence:0,iou:.63,deduplicate:true});
  assert.equal(url,'/api/v1/inventories');
  assert.equal(body.getAll('files').length,1);
  assert.equal(body.get('iou'),'0.63');
  assert.equal(body.get('confidence'),'0');
  assert.throws(()=>requestOptions([file,file],{kind:'detection',confidence:.25}));
});
test('CSV escapes leading whitespace formulas and boxes preserve narrow visible regions',()=>{
  assert.ok(csvText([['  =2+3']]).includes("'  =2+3"));
  assert.deepEqual(clippedBox({x1:0,y1:299.7,x2:0.3,y2:321},400,300),{x1:0,y1:299.7,x2:.3,y2:300});
});
test('GET retries an HTTP server failure once while POST is sent once',async t=>{
  const fetchMock=t.mock.method(globalThis,'fetch',async()=>new Response('{"error":{"code":"database_unavailable"}}',{status:503}));
  await assert.rejects(api('/api/v1/results'),error=>error.status===503);
  assert.equal(fetchMock.mock.callCount(),2);
  await assert.rejects(api('/api/v1/inventories',{method:'POST'}),error=>error.status===503);
  assert.equal(fetchMock.mock.callCount(),3);
  await assert.rejects(api('//outside.invalid/api/v1/results'));
  await assert.rejects(api('/api/v1/../docs'));
  assert.equal(fetchMock.mock.callCount(),3);
});
test('URL query values remain encoded and aborts are not retried',async t=>{
  const address=endpoint('results',{q:'a&kind=inventory',class_id:0,start:null});
  assert.equal(address,'/api/v1/results?q=a%26kind%3Dinventory&class_id=0');
  const fetchMock=t.mock.method(globalThis,'fetch',async()=>{throw new DOMException('Cancelled','AbortError');});
  await assert.rejects(api(address),{name:'AbortError'});
  assert.equal(fetchMock.mock.callCount(),1);
});
test('viewer preferences round trip and invalid fields are normalized',()=>{
  globalThis.localStorage={getItem(){return this.value;},setItem(_,value){this.value=value;}};
  try{
    assert.deepEqual(loadPreferences(),defaults);
    savePreferences({theme:'dark',confidence:.3,labels:false,zoom:1.5,lineWidth:99,density:'wrong'});
    assert.deepEqual(loadPreferences(),{...defaults,theme:'dark',confidence:.3,labels:false,zoom:1.5});
  }finally{delete globalThis.localStorage;}
});
test('per-class target uses original scores and missing classes block a complete verdict',()=>{
  const classes=CLASS_NAMES.map((name,id)=>({name,id}));
  const report={per_class:{chair:{map50:.98},table:{map50:.9796}}};
  assert.deepEqual(targetState(report,classes,.98),{complete:false,passed:1,below:1,min:null});
  for(const name of CLASS_NAMES.slice(2))report.per_class[name]={map50:1};
  assert.deepEqual(targetState(report,classes,.98),{complete:true,passed:9,below:1,min:.9796});
  report.per_class.table.map50=.98;
  assert.deepEqual(targetState(report,classes,.98),{complete:true,passed:10,below:0,min:.98});
  assert.equal(targetState(report,classes.slice(1),.98).complete,false);
  report.per_class.table.map50=2;
  assert.equal(targetState(report,classes,.98).complete,false);
});
test('matching benchmark requires config, split fingerprint, split, image size and batch',()=>{
  const signature=['a'.repeat(64),'b'.repeat(64),'val',640,4];
  assert.ok(signatureMatches({signature},{signature:[...signature]}));
  for(const [index,value] of [[0,'different'],[1,'different'],[2,'test'],[3,960],[4,8]]){
    const other=[...signature];other[index]=value;
    assert.equal(signatureMatches({signature},{signature:other}),false);
  }
  assert.equal(signatureMatches({signature},null),false);
  const incomplete=signature.map((value,index)=>index===0?null:value);
  assert.equal(signatureMatches({signature:incomplete},{signature:incomplete}),false);
});
test('near-threshold display agrees with the unrounded AP50 gate',()=>{
  assert.equal(displayAp50(.979999,.98),'< 98.00%');
  assert.equal(displayAp50(.98,.98),'98.00%');
  assert.equal(displayAp50(undefined,.98),'—');
});
