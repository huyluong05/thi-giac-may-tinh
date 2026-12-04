import {clippedBox,COLORS,percent} from './helpers.mjs';
import {label} from './ui.mjs';

export const cameraID=()=>Array.from(crypto.getRandomValues(new Uint8Array(16)),n=>n.toString(16).padStart(2,'0')).join('');

export function releaseStream(stream){
  for(const track of stream?.getTracks()||[])track.stop();
}

export function cameraError(error){
  const messages={NotAllowedError:'Trình duyệt chưa được cấp quyền dùng camera.',NotFoundError:'Không tìm thấy camera.',
    NotReadableError:'Camera đang bận hoặc không đọc được từ thiết bị.',AbortError:'Camera bị gián đoạn.',
    OverconstrainedError:'Không thể mở camera với cấu hình đã chọn.',SecurityError:'Trình duyệt không cho phép mở camera trên trang này.'};
  return messages[error.name]||error.message;
}

export async function cameraSource(stream){
  const hardwareId=stream.getVideoTracks()[0]?.getSettings().deviceId;
  if(!hardwareId||!crypto.subtle)return 'camera-'+cameraID();
  const digest=await crypto.subtle.digest('SHA-256',new TextEncoder().encode('asset-studio:'+hardwareId));
  return 'camera-'+Array.from(new Uint8Array(digest).slice(0,16),n=>n.toString(16).padStart(2,'0')).join('');
}

export const maxVideoBytes=256*1024**2;

export function validateVideoFile(file){
  if(!file||!file.size||file.size>maxVideoBytes)throw new Error('Chọn video có dung lượng từ trên 0 đến 256 MiB.');
  if(!/\.(mp4|m4v|webm|ogv|mov)$/i.test(file.name))throw new Error('Chọn tệp MP4, M4V, WebM, OGV hoặc MOV.');
  return file;
}

export async function videoSource(file){
  if(!crypto.subtle)return 'video-'+cameraID();
  const windowSize=65536;
  const offsets=[0,Math.max(0,Math.floor((file.size-windowSize)/2)),Math.max(0,file.size-windowSize)];
  const identity=new Blob([String(file.size)+':',...offsets.map(offset=>file.slice(offset,offset+windowSize))]);
  const digest=await crypto.subtle.digest('SHA-256',await identity.arrayBuffer());
  return 'video-'+Array.from(new Uint8Array(digest).slice(0,16),n=>n.toString(16).padStart(2,'0')).join('');
}

export async function snapshot(video, generation, maxPixels, sourcePosition=null){
  if(video.readyState<2||!video.videoWidth||!video.videoHeight)return null;
  const factor=Math.min(1,1280/video.videoWidth,1280/video.videoHeight,Math.sqrt(maxPixels/(video.videoWidth*video.videoHeight)));
  const canvas=document.createElement('canvas');
  canvas.width=Math.max(1,Math.floor(video.videoWidth*factor));
  canvas.height=Math.max(1,Math.floor(video.videoHeight*factor));
  canvas.getContext('2d').drawImage(video,0,0,canvas.width,canvas.height);
  const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',.88));
  if(!blob){canvas.width=0;canvas.height=0;return null;}
  return {id:cameraID(),width:canvas.width,height:canvas.height,blob,canvas,generation,response:null,
    position:sourcePosition};
}

export function sameFrame(response,frame,generation){
  return Boolean(response&&frame&&frame.generation===generation&&response.frame_id===frame.id&&
    response.width===frame.width&&response.height===frame.height);
}

export function frameForm(frame){
  const body=new FormData();
  body.append('file',frame.blob,'frame.jpg');
  body.append('frame_id',frame.id);
  return body;
}

export function paintFrame(destination,frame,detections){
  destination.width=frame.width;destination.height=frame.height;
  const context=destination.getContext('2d');
  context.drawImage(frame.canvas,0,0);
  const font=Math.max(14,frame.width/65);
  context.font='600 '+font+'px system-ui, sans-serif';
  context.textBaseline='middle';
  const stroke=Math.max(2,frame.width/450);
  for(const detection of detections){
    const box=clippedBox(detection.bbox,frame.width,frame.height);
    if(!box)continue;
    const color=COLORS[detection.class_id]||'#2563eb';
    const text=label(detection.class_name)+' '+percent(detection.confidence);
    const width=Math.min(frame.width,context.measureText(text).width+10);
    const x=Math.min(box.x1,frame.width-width),y=Math.max(0,box.y1-font-7);
    context.strokeStyle=color;context.lineWidth=stroke;context.strokeRect(box.x1,box.y1,box.x2-box.x1,box.y2-box.y1);
    context.fillStyle=color;context.fillRect(x,y,width,font+6);
    context.fillStyle='#fff';
    context.strokeStyle='#182337';context.lineWidth=2;context.strokeText(text,x+5,y+(font+6)/2,width-8);
    context.fillText(text,x+5,y+(font+6)/2,width-8);
  }
}
