import test from 'node:test';
import assert from 'node:assert/strict';
import {photoDimensions} from '../web/photo-intake.mjs';

test('working copies respect the configured pixel cap without cropping',()=>{
  for(const [w,h] of [[4032,3024],[3024,4032],[1600,1600],[6800,500]]){
    const [x,y]=photoDimensions(w,h,2073600);
    assert.ok(x*y<=2073600);
    assert.ok(Math.abs(x/y-w/h)<.05);
    assert.ok(x<=w&&y<=h);
  }
});

test('photos already within limits keep the original geometry',()=>{
  assert.deepEqual(photoDimensions(700,920,2073600),[700,920]);
});
