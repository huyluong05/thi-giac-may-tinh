import test from 'node:test';
import assert from 'node:assert/strict';
import {frameForm,maxVideoBytes,paintFrame,releaseStream,sameFrame,validateVideoFile,videoSource} from '../web/camera-media.mjs';

test('rejects old input generations, IDs and different image sizes',()=>{
  const frame={id:'snapshot-x',width:640,height:360,generation:8};
  const result={frame_id:'snapshot-x',width:640,height:360};
  assert.ok(sameFrame(result,frame,8));
  assert.equal(sameFrame({...result,frame_id:'previous'},frame,8),false);
  assert.equal(sameFrame({...result,width:641},frame,8),false);
  assert.equal(sameFrame(result,frame,9),false);
  assert.equal(sameFrame(null,frame,8),false);
});

test('uses identical frame bytes and multipart keys for preview and collection',async()=>{
  const frame={id:'source-frame',blob:new Blob(['original'],{type:'image/jpeg'})};
  const form=frameForm(frame);
  assert.equal(form.get('frame_id'),'source-frame');
  assert.equal(form.get('file').name,'frame.jpg');
  assert.equal(await form.get('file').text(),'original');
});

test('all tracks stop on teardown',()=>{
  const stopped=[];
  releaseStream({getTracks:()=>['first','second'].map(id=>({stop:()=>stopped.push(id)}))});
  releaseStream(null);
  assert.deepEqual(stopped,['first','second']);
});

test('draws onto the result canvas and clips only the invisible part of the box',()=>{
  const calls=[];
  const context={drawImage(...args){calls.push(args);},strokeRect(...args){calls.push(args);},measureText(){return {width:50};},
    fillRect(){},strokeText(){},fillText(){}};
  const source={name:'original'};
  const target={getContext(){return context;}};
  paintFrame(target,{canvas:source,width:640,height:360},
    [{class_id:0,class_name:'chair',confidence:.9,bbox:{x1:-1,y1:8,x2:18,y2:361}}]);
  assert.equal(target.width,640);assert.equal(target.height,360);
  assert.deepEqual(calls,[[source,0,0],[0,8,18,352]]);
});

test('local video source identifier is stable across renames and rejects wrong types and size',async()=>{
  const file=new File(['same embedded clip'],'example.WEBM');
  const renamed=new File(['same embedded clip'],'copy.mp4');
  assert.equal(validateVideoFile(file),file);
  assert.throws(()=>validateVideoFile({name:'unsupported.zip',size:5}));
  assert.throws(()=>validateVideoFile({name:'large.webm',size:maxVideoBytes+1}));
  assert.throws(()=>validateVideoFile(new File([],'empty.mp4')));
  const identifier=await videoSource(file);
  assert.match(identifier,/^video-[a-f0-9]{32}$/);
  assert.equal(await videoSource(renamed),identifier);
  assert.notEqual(await videoSource(new File(['different embedded clip'],'example.webm')),identifier);
});
