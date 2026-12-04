const messages={
  file_too_large:'Ảnh vượt giới hạn dung lượng.',
  too_many_images:'Số ảnh vượt giới hạn của máy chủ.',
  image_too_large:'Kích thước ảnh vượt giới hạn pixel.',
  invalid_image:'Máy chủ không đọc được dữ liệu ảnh.',
  unsupported_image:'Hãy dùng ảnh JPEG, PNG, WebP hoặc BMP.',
  result_not_found:'Không tìm thấy kết quả này.',
  model_unavailable:'Model hiện không khả dụng.',
  unchanged_class:'Hãy chọn lớp khác với lớp dự đoán.',
  database_unavailable:'Kho kết quả tạm thời không truy cập được.',
  invalid_date_range:'Chọn khoảng thời gian từ 1 đến 366 ngày.',
  camera_cpu_required:'Hãy chạy API ở chế độ CPU hoặc chọn Chỉ chụp ảnh.',
  camera_model_changed:'Model đã đổi. Hãy kết thúc và mở phiên mới để tiếp tục nhận diện.',
  camera_rate_limited:'Đang giảm tốc độ gửi frame.',
  camera_inference_busy:'Model đang xử lý ảnh khác. Camera sẽ tự thử lại.',
  inference_busy:'Máy chủ đang nhận diện ảnh khác. Ảnh đã chọn được giữ để bạn thử lại.',
  camera_capture_busy:'Đang kiểm tra ảnh trước. Hãy chụp lại sau.',
  camera_session_inactive:'Phiên đã tạm dừng hoặc kết thúc.',
  camera_auto_unavailable:'Bật lấy mẫu tự động trong một phiên Smart đang mở.',
  camera_prediction_expired:'Frame và nhãn gợi ý đã hết hiệu lực. Hãy chụp lại.',
  camera_storage_limit:'Kho hoặc phiên đã đạt giới hạn mẫu. Hãy kiểm tra tiến độ thu thập.',
  camera_low_disk:'Ổ lưu dữ liệu camera còn ít chỗ trống.',
  camera_attempt_limit:'Phiên đã đạt giới hạn lượt thử lưu.',
  camera_session_conflict:'Mã yêu cầu đã được dùng cho thiết lập phiên khác.',
  camera_frame_conflict:'Mã khung hình đã được dùng cho một lượt chụp khác.'
};
export class ApiError extends Error {
  constructor(message,status=0,code=null){super(message);this.status=status;this.code=code;}
}
let session=null, portal=null;
export function setPortalSession(actor,context){
  session=actor;
  portal=context;
}
export const signInPath=context=>context==='admin'?'/admin/login/':'/login/';
export function csrfHeaders(){
  return session?{'X-Asset-CSRF':session.csrf}:{};
}
export function json(data,method='POST'){
  return {method,headers:{'Content-Type':'application/json'},body:JSON.stringify(data)};
}
export async function api(path,options={}){
  const pathname=path.split('?')[0];
  if((!/^\/api\/v1\/(?:[a-z0-9_-]+\/)*[a-z0-9_-]+$/.test(pathname)&&pathname!=='/health')||path.includes('#'))
    throw new ApiError('Đường dẫn API không hợp lệ.');
  const {signal:caller,method='GET',timeoutMs=12000,headers,...rest}=options;
  const requestHeaders=new Headers(headers);
  if(portal)requestHeaders.set('X-Asset-Portal',portal);
  if(session&&!['GET','HEAD','OPTIONS'].includes(method))requestHeaders.set('X-Asset-CSRF',session.csrf);
  const deadline=method==='GET'?AbortSignal.timeout(timeoutMs):null;
  const signal=deadline&&caller?AbortSignal.any([deadline,caller]):deadline||caller;
  const attempts=method==='GET'?2:1;
  for(let i=0;i<attempts;i++){
    let response;
    try{
      response=await fetch(path,{...rest,headers:requestHeaders,method,signal,credentials:'same-origin',cache:'no-store'});
    }catch(error){
      if(deadline?.aborted&&!caller?.aborted)throw new ApiError('Máy chủ phản hồi quá lâu. Hãy thử lại.');
      if(signal?.aborted||error.name==='AbortError')throw error;
      if(i+1<attempts)continue;
      throw new ApiError('Không kết nối được máy chủ Asset Studio.');
    }
    if(response.ok)return response.json();
    if(response.status===401&&session&&typeof location!=='undefined')location.replace(signInPath(portal));
    if(response.status>=500&&i+1<attempts)continue;
    const body=await response.json().catch(()=>null);
    throw new ApiError(messages[body?.error?.code]||body?.error?.message||
      (response.status===413?'Dữ liệu tải lên vượt giới hạn.':'Yêu cầu gặp lỗi HTTP '+response.status+'.'),
      response.status,body?.error?.code);
  }
}
export function endpoint(path,params={}){
  const query=new URLSearchParams();
  Object.entries(params).forEach(([k,v])=>{if(v!==null&&v!==undefined&&v!=='')query.set(k,String(v));});
  return '/api/v1/'+path+(query.size?'?'+query.toString():'');
}
