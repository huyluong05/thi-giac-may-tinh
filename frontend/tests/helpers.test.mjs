import test from 'node:test';
import assert from 'node:assert/strict';
import {File} from 'node:buffer';
import {validateFiles,requestOptions,clippedBox,csvText,assetUrl,CLASS_NAMES,highConfidenceHint} from '../web/helpers.mjs';

test('only ten canonical classes in their original order',()=>{
  assert.deepEqual(CLASS_NAMES,['chair','table','computer','monitor','keyboard','mouse','printer','fan','projector','cabinet']);
});
test('single and multiple images use the correct multipart fields',()=>{
  const f=new File(['photo'],'photo.jpg',{type:'image/jpeg'});
  let r=requestOptions([f],{confidence:.25,detail:true});
  assert.equal(r.url,'/api/v1/detections');assert.equal(r.body.get('file').name,'photo.jpg');assert.equal(r.body.get('detail'),'true');assert.equal(r.body.has('deduplicate'),false);
  r=requestOptions([f,f],{confidence:.25,deduplicate:true});assert.equal(r.url,'/api/v1/inventories');assert.equal(r.body.getAll('files').length,2);assert.equal(r.body.get('deduplicate'),'true');
});
test('invalid files and excessive requests are rejected before upload',()=>{
  assert.throws(()=>validateFiles([]));assert.throws(()=>validateFiles([{name:'x.gif',size:5}]));
  assert.throws(()=>validateFiles([{name:'x.jpg',size:0}]));assert.throws(()=>validateFiles([{name:'x.jpg',size:17*1024**2}]));
  assert.throws(()=>validateFiles(Array(9).fill({name:'x.jpg',size:10})));
  assert.throws(()=>validateFiles(Array(4).fill({name:'x.jpg',size:16*1024**2})));
});
test('box geometry clips to visible image without expanding or padding',()=>{
  const box={x1:10.25,y1:12.5,x2:30.75,y2:20.5};assert.deepEqual(clippedBox(box,100,100),box);
  assert.deepEqual(clippedBox({x1:-2,y1:90,x2:110,y2:120},100,100),{x1:0,y1:90,x2:100,y2:100});
  assert.equal(clippedBox({x1:5,y1:5,x2:4,y2:9},100,100),null);
  assert.equal(clippedBox({x1:NaN,y1:5,x2:9,y2:9},100,100),null);
});
test('only server result paths are used as image URLs',()=>{
  const path='/api/v1/results/'+ 'a'.repeat(32)+'/images/0001/original';assert.equal(assetUrl(path),path);
  for(const value of ['https://evil.example/a','javascript:alert(1)','/models/best.pt','//evil.example'])assert.throws(()=>assetUrl(value));
});
test('CSV protects formulas and quotes names while preserving percentages',()=>{
  const text=csvText([['name','value'],['=1+2','10.25'],['a,"b','3']]);assert.ok(text.startsWith('\uFEFF'));assert.ok(text.includes('"\'=1+2"'));assert.ok(text.includes('"a,""b"'));assert.ok(text.includes('"10.25"'));
});
test('strict confidence thresholds receive guidance without changing the selected value',()=>{
  for(const value of [.25,.5,NaN,1.1])assert.equal(highConfidenceHint(value),'');
  assert.ok(highConfidenceHint(.95).includes('95%'));
  assert.ok(highConfidenceHint(.95).includes('25%'));
  assert.ok(highConfidenceHint(.75).length>0);
});
