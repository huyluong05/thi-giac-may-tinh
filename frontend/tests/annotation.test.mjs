import test from 'node:test';
import assert from 'node:assert/strict';
import {drawnBox,historyOf,movedBox,resizedBox} from '../web/annotation-editor.mjs';

test('source pixels survive reverse drawing, clipping and tiny boxes',()=>{
  assert.deepEqual(drawnBox({x:12,y:9},{x:-4,y:90},50,30),{x1:0,y1:9,x2:12,y2:30});
  assert.equal(drawnBox({x:8,y:2},{x:8,y:8},10,10),null);
  assert.deepEqual(drawnBox({x:1,y:2},{x:1.01,y:2.02},20,20),{x1:1,y1:2,x2:1.01,y2:2.02});
});
test('resize corners and sides without crossing the opposite edge',()=>{
  const start={x1:2,y1:3,x2:8,y2:7};
  assert.deepEqual(resizedBox(start,'nw',{x:-1,y:-1},12,12),{x1:0,y1:0,x2:8,y2:7});
  assert.deepEqual(resizedBox(start,'s',{x:9,y:13},12,12),{x1:2,y1:3,x2:8,y2:12});
  assert.deepEqual(resizedBox(start,'ne',{x:0,y:10},12,12),{x1:2,y1:6.65,x2:2.35,y2:7});
});
test('moving a box retains its dimensions at the original image boundary',()=>{
  const start={x1:20,y1:30,x2:40,y2:60};
  assert.deepEqual(movedBox(start,100,-100,100,100),{x1:80,y1:0,x2:100,y2:30});
});
test('undo/redo keeps snapshots and truncates an abandoned branch',()=>{
  const initial=[{id:'ai',class_id:0}];
  const history=historyOf(initial);
  initial[0].class_id=6;
  history.push([{id:'ai',class_id:1}]);
  history.push([{id:'ai',class_id:2}]);
  history.undo();
  assert.equal(history.boxes[0].class_id,1);
  history.redo();
  assert.equal(history.boxes[0].class_id,2);
  history.undo();
  history.undo();
  assert.equal(history.boxes[0].class_id,0);
  history.push([]);
  assert.equal(history.redoable,false);
});
