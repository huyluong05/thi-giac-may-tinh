export const LABELS = {chair:'Ghế',table:'Bàn',computer:'Thùng máy',monitor:'Màn hình',keyboard:'Bàn phím',mouse:'Chuột',printer:'Máy in',fan:'Quạt',projector:'Máy chiếu',cabinet:'Tủ'};
export const COLORS = ['#2563eb','#d08d11','#7954d1','#008d9e','#388451','#da5940','#596b94','#10977d','#c24389','#87523a'];
export const CLASS_NAMES = Object.keys(LABELS);
export const defaultLimits={max_images:8,max_file_bytes:16*1024*1024,max_request_bytes:64*1024*1024,max_pixels:20_000_000};
export function validateFiles(files, limits=defaultLimits, maxImages=limits.max_images) {
  if (!files.length || files.length > maxImages) throw new Error('Vui lòng chọn từ 1 đến '+maxImages+' ảnh.');
  if (files.some(f => !/\.(jpe?g|png|webp|bmp)$/i.test(f.name))) throw new Error('Chỉ hỗ trợ ảnh JPG, PNG, WebP và BMP.');
  if (files.some(f => !f.size || f.size > limits.max_file_bytes)) throw new Error('Mỗi ảnh phải có dữ liệu và nằm trong giới hạn tải lên.');
  const overhead=1024+files.reduce((n,f)=>n+512+f.name.length*4,0);
  if (files.reduce((n,f) => n+f.size,0)+overhead > limits.max_request_bytes) throw new Error('Tổng dung lượng ảnh vượt giới hạn tải lên.');
  return files;
}
export function requestOptions(files, {confidence, iou=.5, detail=false, profile=null, deduplicate=false, kind=null, limits=defaultLimits}) {
  const inventory = kind === 'inventory' || (kind === null && files.length > 1);
  validateFiles(files,limits,inventory?limits.max_images:1);
  if (![confidence,iou].every(value=>Number.isFinite(value) && value>=0 && value<=1)) throw new Error('Ngưỡng tin cậy hoặc IoU không hợp lệ.');
  const body = new FormData();
  files.forEach(file => body.append(inventory ? 'files' : 'file', file));
  body.append('confidence', String(confidence));
  body.append('iou', String(iou));
  body.append('detail', String(detail));
  if(profile!==null)body.append('profile',profile);
  if (inventory) body.append('deduplicate', String(deduplicate));
  return {url: '/api/v1/'+(inventory ? 'inventories' : 'detections'), body};
}
export function clippedBox(box, width, height) {
  if (![box?.x1,box?.y1,box?.x2,box?.y2,width,height].every(Number.isFinite) || width <= 0 || height <= 0) return null;
  const x1=Math.max(0,box.x1), y1=Math.max(0,box.y1), x2=Math.min(width,box.x2), y2=Math.min(height,box.y2);
  return x2>x1 && y2>y1 ? {x1,y1,x2,y2} : null;
}
export function csvText(rows) {
  return '\uFEFF'+rows.map(row => row.map(value => {
    let s = String(value ?? '');
    if (/^[\s\uFEFF]*[=+@-]|^[\t\r\n]/.test(s)) s="'"+s;
    return '"'+s.replaceAll('"','""')+'"';
  }).join(',')).join('\r\n');
}
export function assetUrl(path) {
  if (typeof path !== 'string' || !/^\/api\/v1\/results\/[0-9a-f]{32}\/images\/[0-9]{4}\/(original|annotated)$/.test(path)) throw new Error('Đường dẫn ảnh kết quả không hợp lệ.');
  return path;
}
export function percent(value) { return Number.isFinite(value) ? (value*100).toFixed(2)+'%' : '—'; }
export function number(value) { return Number.isFinite(value) ? new Intl.NumberFormat('vi-VN').format(value) : '—'; }
export function highConfidenceHint(value) {
  if (!Number.isFinite(value) || value < .75 || value > 1) return '';
  return 'Ngưỡng '+Math.round(value*100)+'% có thể lọc bỏ nhiều đối tượng. Có thể thử lại với mức 25%.';
}
