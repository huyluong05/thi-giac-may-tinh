// End-to-end smoke against an isolated Asset Studio instance holding QA-only accounts.
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';

const {ASSET_QA_PASSWORD:password}=process.env;
if(!password)throw new Error('Supply the isolated QA admin password in ASSET_QA_PASSWORD.');
const username='phase09-user-'+Date.now().toString(36);
const base=process.env.ASSET_QA_URL||'http://127.0.0.1:8017';
const debug=process.env.ASSET_QA_CDP||'http://127.0.0.1:9337';
const root=process.env.ASSET_QA_REPORT||'reports/phase_09';
const screen=path.join(root,'screenshots');
await fs.mkdir(screen,{recursive:true});
const tab=await fetch(debug+'/json/new?about:blank',{method:'PUT'}).then(r=>r.json());
const ws=new WebSocket(tab.webSocketDebuggerUrl);
await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject;});
const calls=new Map(), errors=[], requests=[], checks=[];
let sequence=0;
ws.onmessage=event=>{
  const message=JSON.parse(event.data);
  if(message.method==='Runtime.exceptionThrown')errors.push(message.params.exceptionDetails.exception?.description||message.params.exceptionDetails.text);
  if(message.method==='Network.responseReceived'&&message.params.response.status>=400)
    requests.push([message.params.response.status,new URL(message.params.response.url).pathname]);
  if(calls.has(message.id))calls.get(message.id)(message);
};
function send(method,params={}){
  return new Promise((resolve,reject)=>{
    const id=++sequence;
    const timer=setTimeout(()=>{calls.delete(id);reject(new Error(method+' timed out'));},30000);
    calls.set(id,result=>{
      clearTimeout(timer);calls.delete(id);
      if(result.error)reject(new Error(result.error.message));
      else resolve(result.result);
    });
    ws.send(JSON.stringify({id,method,params}));
  });
}
async function read(expression){
  const response=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
  if(response.exceptionDetails)throw new Error(response.exceptionDetails.exception?.description||response.exceptionDetails.text);
  return response.result.value;
}
async function wait(expression){
  for(let index=0;index<250;index++){
    const result=await read(expression);
    if(result)return result;
    await delay(200);
  }
  throw new Error('Timeout waiting for '+expression);
}
const navigate=url=>send('Page.navigate',{url:base+url});
const viewport=(width,height,mobile=false)=>send('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile});
const route=(slug,title)=>read('location.hash='+JSON.stringify(slug)).then(()=>wait(
  'Array.from(document.querySelectorAll("#page h1")).some(h=>h.textContent.trim()==='+JSON.stringify(title)+')'));
const click=(selector)=>read('document.querySelector('+JSON.stringify(selector)+').click()');
const button=(label,scope='#page')=>read(
  'Array.from(document.querySelectorAll('+JSON.stringify(scope+' button')+')).find(b=>b.textContent.trim()==='+JSON.stringify(label)+').click()');
async function capture(name){
  const image=await send('Page.captureScreenshot',{format:'png',fromSurface:true});
  await fs.writeFile(path.join(screen,name+'.png'),Buffer.from(image.data,'base64'));
}
async function login(user,destination,{fromCurrentPage=false}={}){
  if(!fromCurrentPage)await navigate(destination==='/admin/'?'/admin/login/':'/login/');
  await wait('document.querySelector("#auth-form[data-ready=true]")');
  await read(`(()=>{const f=document.querySelector('#auth-form');f.elements.username.value=${JSON.stringify(user)};
    f.elements.password.value=${JSON.stringify(password)};f.requestSubmit();})()`);
  await wait('location.pathname==='+JSON.stringify(destination)+'&&document.querySelector("#page h1")');
  checks.push('Đăng nhập và điều hướng '+destination);
}
async function noOverflow(width){
  await wait('document.documentElement.clientWidth==='+width);
  await delay(300);
  const measured=await read('document.documentElement.scrollWidth');
  if(measured!==width){
    const beyond=await read('[...document.querySelectorAll("#page *")].filter(el=>el.getBoundingClientRect().right>innerWidth).slice(0,10).map(el=>el.tagName+" "+el.className)');
    assert.equal(measured,width,'Overflow at width '+width+' '+beyond.join(', '));
  }
}
async function filePicker(files){
  const {root:dom}=await send('DOM.getDocument');
  const {nodeId}=await send('DOM.querySelector',{nodeId:dom.nodeId,selector:'#page input[type=file]'});
  await send('DOM.setFileInputFiles',{nodeId,files:files.map(item=>path.resolve(item))});
  await wait('document.querySelectorAll(".upload-item").length==='+files.length);
}
const title=label=>'Array.from(document.querySelectorAll("#page h2")).some(h=>h.textContent.includes('+JSON.stringify(label)+'))';
let failure;
try{
  await send('Page.enable');await send('Runtime.enable');await send('Network.enable');
  await send('Storage.clearDataForOrigin',{origin:base,storageTypes:'local_storage,cookies'});
  await send('Emulation.setEmulatedMedia',{features:[{name:'prefers-color-scheme',value:'light'}]});
  await viewport(1440,1030);
  await navigate('/');
  await wait('document.querySelector(".public-hero h1")');
  assert.equal(await read('Boolean(document.querySelector(".public-hero a[href=\'/register/\']")?.offsetWidth)'),true);
  await noOverflow(1440);
  await capture('01_landing');
  await navigate('/login/');
  await wait('Boolean(document.querySelector("#signup")?.offsetWidth)');
  await capture('02_login');
  await click('#signup');
  await wait('document.querySelector("body[data-public=register] #auth-form[data-ready=true]")');
  await capture('03_register');
  await read(`(()=>{const f=document.querySelector('#auth-form');f.elements.display_name.value='Người dùng kiểm thử';
    f.elements.username.value=${JSON.stringify(username)};f.elements.password.value=${JSON.stringify(password)};
    f.elements.confirm_password.value='Mật khẩu khác dùng trong QA';f.requestSubmit();})()`);
  assert.equal(await read('document.querySelector("[name=confirm_password]").validationMessage'),'Hai mật khẩu chưa khớp.');
  await read(`(()=>{const f=document.querySelector('#auth-form');f.elements.confirm_password.value=${JSON.stringify(password)};
    f.elements.confirm_password.dispatchEvent(new Event('input',{bubbles:true}));f.requestSubmit();})()`);
  await wait('location.pathname==="/login/"&&!document.querySelector("#registration-success")?.hidden&&document.querySelector("#auth-form[data-ready=true]")');
  checks.push('Đăng ký USER từ liên kết hiển thị, kiểm tra mật khẩu nhập lại và thông báo thành công');
  await login(username,'/ui/',{fromCurrentPage:true});
  await wait('document.querySelectorAll(".kpi").length===4');
  assert.equal(await read('document.querySelectorAll("#nav a[href=\'#training\']").length'),0);
  assert.equal(await read('fetch("/api/v1/continual-learning/status").then(r=>r.status)'),403);
  assert.equal(await read('fetch("/admin/").then(r=>r.status)'),403);
  await capture('04_user_dashboard');
  if(process.env.ASSET_QA_AUTONOMOUS==='1'){
    await route('privacy','Quyền riêng tư');
    await wait('document.querySelector("#page input[type=checkbox]")');
    assert.equal(await read('document.querySelector("#page input[type=checkbox]").checked'),false);
    await capture('27_user_privacy');
    await click('#page input[type=checkbox]');
    await button('Lưu lựa chọn');
    await wait('document.querySelector("#page [role=status]")?.textContent.includes("Đã bật")');
  }
  await route('detect','Nhận diện ảnh');
  await filePicker(['frontend/web/assets/sample.jpg']);
  if(process.env.ASSET_QA_MULTI_AGENT==='1')await read('document.querySelector("select[name=profile]").value="balanced"');
  await capture('05_user_image_input');
  await button('Nhận diện ảnh');
  await wait('document.querySelector(".saved-result a")');
  await wait('document.querySelector(".viewer img")?.complete || [...document.querySelectorAll("#page img")].some(i=>i.src.endsWith("/original")&&i.complete&&i.naturalWidth)');
  await capture('06_user_image_result');
  const boxes=await read('document.querySelectorAll(".box-group").length');
  const image=await read('document.querySelector(".saved-result a").getAttribute("href")');
  assert.ok(image.startsWith('#result/'));
  if(process.env.ASSET_QA_MULTI_AGENT==='1'){
    const evidence=await read('fetch("/api/v1/results/"+document.querySelector(".saved-result a").hash.split("/")[1]).then(r=>r.json())');
    assert.equal(evidence.options.profile,'balanced');
    assert.ok(['agreement','conflict','inconclusive'].includes(evidence.images[0].cross_view.state));
    assert.equal(await read('[...document.querySelector(".result-output").childNodes].some(n=>n.nodeType===3&&n.textContent.trim()==="null")'),false);
    checks.push('Nhận diện Cân bằng lưu bằng chứng kiểm tra ảnh lật từ checkpoint thật');
  }
  await click('[aria-label="Phóng to"]');
  assert.equal(await read('document.querySelector(".viewer-zoom").textContent'),'125%');
  await click('[aria-label="Vừa khung / đặt lại"]');
  assert.equal(await read('document.querySelector(".viewer-zoom").textContent'),'100%');
  await click('[aria-label="Toàn màn hình"]');
  await wait('document.querySelector("[aria-label=\'Thoát toàn màn hình\']")?.getAttribute("aria-pressed")==="true"');
  await click('[aria-label="Thoát toàn màn hình"]');
  await wait('document.querySelector("[aria-label=\'Toàn màn hình\']")?.getAttribute("aria-pressed")==="false"');
  const exports=path.resolve('outputs','phase09_qa','downloads');
  await fs.mkdir(exports,{recursive:true});
  await send('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:exports});
  await button('CSV');await button('JSON');
  const filename=await read('document.querySelector(".saved-result a").hash.slice(8,18)');
  for(let attempt=0;attempt<40;attempt++){
    if((await fs.readdir(exports)).filter(name=>name.includes(filename)&&/\.(csv|json)$/.test(name)).length===2)break;
    await delay(150);
  }
  const data=await fs.readdir(exports);
  assert.ok(data.some(name=>name.includes(filename)&&name.endsWith('.csv')),'CSV download');
  const exported=data.find(name=>name.includes(filename)&&name.endsWith('.json'));
  assert.ok(exported,'JSON download');
  assert.equal(JSON.parse(await fs.readFile(path.join(exports,exported),'utf8')).number_of_images,1);
  await button('Phản hồi ảnh');
  await wait('document.querySelector("#feedback-dialog").open');
  await read(`(()=>{const s=document.querySelector('#feedback-kind');s.value='other';s.dispatchEvent(new Event('change'));
    document.querySelector('#feedback-note').value='Phản hồi kiểm thử Phase 09';document.querySelector('#feedback-form').requestSubmit();})()`);
  await wait('document.querySelector("#feedback-message").textContent.includes("Đã lưu")');
  await capture('07_user_feedback');
  await click('#feedback-close');
  await route('batch','Kiểm kê tài sản');
  const fixture=path.join('outputs','phase09_qa','second-image.jpg');
  await fs.copyFile(path.join('frontend','web','assets','sample.jpg'),fixture);
  await filePicker(['frontend/web/assets/sample.jpg',fixture]);
  await read('document.querySelector("#upload-form input[maxlength=\'100\']").value="Lượt kiểm kê thử"');
  await button('Chạy kiểm kê');
  await wait('document.querySelector(".saved-result a")');
  await capture('08_user_inventory');
  await route('history','Lịch sử kiểm kê');
  await wait('document.querySelector("#page table")?.textContent.includes("Lượt kiểm kê thử")');
  await capture('09_user_history');
  await route('classes','Danh mục tài sản');
  await wait('document.querySelectorAll("#page .class-card").length===10');
  await route('camera','Nhận diện camera');
  await button('Mở camera');
  await wait('!document.querySelector("#page canvas").hidden');
  await button('Chụp ảnh');
  await wait('document.querySelector("#page").textContent.includes("1 /")');
  await capture('10_user_camera');
  await button('Tắt camera');
  await wait('!document.querySelector("#page video").srcObject');
  await button('Kiểm kê ảnh đã chụp');
  await wait('Array.from(document.querySelectorAll("#page a")).some(a=>a.textContent.trim()==="Xem kết quả")');
  await read('Array.from(document.querySelectorAll("#page a")).find(a=>a.textContent.trim()==="Xem kết quả").click()');
  await wait('document.querySelector("#page .result-pane")');
  checks.push('Nhận diện ảnh thật bằng model đang dùng, kiểm kê 2 ảnh, lưu lịch sử, gửi phản hồi, hoàn tất kiểm kê camera giả lập và dừng stream');
  if(process.env.ASSET_QA_KNOWLEDGE==='1'){
    await route('camera','Nhận diện camera');
    const {root:dom}=await send('DOM.getDocument');
    const {nodeId}=await send('DOM.querySelector',{nodeId:dom.nodeId,selector:'#page input[type=file]'});
    await send('DOM.setFileInputFiles',{nodeId,files:[path.resolve('outputs/camera_phase01_qa/audit_clip.webm')]});
    await wait('document.querySelector("#page").textContent.includes("Đang nhận diện khung hình video.")');
    await capture('35_user_video');
    await button('Dừng video');
    await wait('!document.querySelector("#page video").getAttribute("src")');
    checks.push('Video cục bộ phát, nhận diện khung và giải phóng nguồn sau khi dừng.');
  }
  await route('overview','Xin chào, Người dùng kiểm thử');
  await viewport(768,1024,true);
  await noOverflow(768);
  await capture('11_user_tablet');
  await viewport(390,844,true);
  await noOverflow(390);
  await click('#nav-toggle');
  assert.equal(await read('document.querySelector("#sidebar").getAttribute("aria-modal")'),'true');
  await capture('12_user_mobile_drawer');
  await click('#sidebar-close');
  await click('#theme-toggle');
  await wait('document.documentElement.dataset.theme==="dark"');
  await capture('13_user_mobile_dark');
  await click('#theme-toggle');
  await viewport(1440,1030);
  await click('#account-menu');
  await click('#logout');
  await wait('location.pathname==="/login/"');
  await click('a[href="/admin/"]');
  await wait('location.pathname==="/admin/login/"&&document.querySelector("body[data-public=admin-login] #auth-form[data-ready=true]")');
  await capture('26_admin_login');
  await viewport(390,844,true);
  await noOverflow(390);
  await viewport(1440,1030);
  await read(`(()=>{const f=document.querySelector('#auth-form');f.elements.username.value=${JSON.stringify(username)};
    f.elements.password.value=${JSON.stringify(password)};f.requestSubmit();})()`);
  await wait('document.querySelector("#auth-message")?.textContent.includes("tài khoản Admin")');
  await login('phase09-admin','/admin/',{fromCurrentPage:true});
  await wait('document.querySelectorAll("#page .kpi").length===4');
  await capture('14_admin_dashboard');
  if(process.env.ASSET_QA_SESSION==='1'){
    await route('autonomous','Trung tâm AI tự chủ');
    await wait('document.querySelector("#page").textContent.includes("Chưa có phiên được cấp phép")');
    await wait('document.querySelector("#page").textContent.includes("Phiên tự học")');
    if(process.env.ASSET_QA_MULTI_AGENT==='1')await wait('document.querySelector("#page").textContent.includes("Tác vụ và tài nguyên")');
    assert.equal(await read('document.querySelector("#page").textContent.includes("nullnull")'),false);
    const sessionStatus=await read('fetch("/api/v1/continual-learning/sessions").then(r=>r.json())');
    assert.equal(sessionStatus.current,null);
    if(process.env.ASSET_QA_SESSION_CONTROL==='1'){
      await read('window.confirm=()=>true; document.querySelector(".session-setup summary").click()');
      await read('document.querySelector(".session-setup form").requestSubmit()');
      await wait('document.querySelector(".session-clock")?.textContent.match(/^00:/)');
      const grant=await read('fetch("/api/v1/continual-learning/sessions").then(r=>r.json()).then(r=>r.current)');
      assert.equal(grant.state,'ACTIVE');
      assert.deepEqual(grant.spec.operations,['collect']);
      assert.equal(await read('document.querySelector("#page").textContent.includes("Chờ cấp phép phiên")'),false);
      await capture('29_learning_session_active');
      await button('Tạm dừng phiên');
      await wait('document.querySelector("#page").textContent.includes("Tiếp tục phiên")');
      await button('Tiếp tục phiên');
      await wait('document.querySelector("#page").textContent.includes("Tạm dừng phiên")');
      await button('Kết thúc phiên');
      await wait('document.querySelector("#page").textContent.includes("Đã kết thúc")');
      const stopped=await read('fetch("/api/v1/continual-learning/sessions").then(r=>r.json()).then(r=>r.current)');
      assert.equal(stopped.state,'STOPPED');
      assert.equal(stopped.expires_at,grant.expires_at);
      checks.push('Cấp quyền, tạm dừng, tiếp tục và kết thúc phiên thu ảnh trong kho cách ly');
    }
    await capture('27_learning_session_desktop');
    await viewport(390,844,true);
    await noOverflow(390);
    await capture('28_learning_session_mobile');
    await viewport(1440,1030);
    checks.push('Phiên tự học hiển thị rõ trạng thái trên máy tính và điện thoại');
  }
  if(process.env.ASSET_QA_AUTONOMOUS==='1'){
    await route('autonomous','Trung tâm AI tự chủ');
    await wait('document.querySelectorAll("#page .kpi").length===4');
    await wait('document.querySelector("#page").textContent.includes("Đã chọn ảnh đóng góp")');
    await wait('document.querySelector("#page").textContent.includes("Kế hoạch cải thiện")');
    await wait('document.querySelector("#page").textContent.includes("Nguồn được phép")');
    await capture('28_autonomous_center');
    if(process.env.ASSET_QA_CONTROL==='1'){
      await wait('document.querySelector("#page select")?.getAttribute("aria-label")==="Chế độ tự chủ"');
      await wait('document.querySelector("#page").textContent.includes("Dừng khẩn cấp")');
      await click('details[data-autonomy-policy] summary');
      await wait('document.querySelector("#page").textContent.includes("GPU mỗi ngày")');
      await capture('36_autonomy_permissions');
      checks.push('Trung tâm điều khiển chỉ rõ chế độ, khóa khẩn cấp, quyền và giới hạn từ backend.');
    }
    await viewport(390,844,true);
    await noOverflow(390);
    await capture('29_autonomous_mobile');
    await viewport(1440,1030);
    await route('learning-history','Lịch sử học hỏi');
    await wait('document.querySelector("#page").textContent.includes("Vòng học đã ghi")');
    await capture('31_learning_history');
    await route('resources','Tài nguyên hệ thống');
    await wait('document.querySelector("#page").textContent.includes("Bộ nhớ GPU còn trống")');
    await noOverflow(1440);
    await capture('32_system_resources');
    await route('advanced','Công cụ nâng cao');
    await capture('30_advanced_tools');
    checks.push('Quyền đóng góp mặc định tắt, opt-in qua UI và hoạt động thu mẫu thực hiển thị trong Trung tâm AI tự chủ.');
    checks.push('Admin xem được kế hoạch, nguồn dữ liệu, lịch sử học và giới hạn tài nguyên từ API thật.');
  }
  if(process.env.ASSET_QA_KNOWLEDGE==='1'){
    await route('knowledge','Nguồn kiến thức');
    await wait('document.querySelector("#page table")?.textContent.includes("Wikimedia Commons")');
    await wait('document.querySelector("#page").textContent.includes("Hoạt động thu thập")');
    await capture('33_knowledge_dashboard');
    await viewport(390,844,true);
    await noOverflow(390);
    await capture('34_knowledge_mobile');
    await viewport(1440,1030);
    checks.push('Nguồn kiến thức đọc danh mục, giấy phép và kết quả tải thật từ API trên desktop và mobile.');
  }
  await route('accounts','Người dùng');
  await wait('document.querySelector("#page table")?.textContent.includes('+JSON.stringify(username)+')');
  await capture('15_admin_accounts');
  await route('feedback','Quản lý phản hồi');
  await wait('document.querySelector("#page table")?.textContent.includes("Phản hồi kiểm thử Phase 09")');
  await read('document.querySelector("#page table select").value="reviewing"');
  await button('Lưu trạng thái');
  await wait('document.querySelector("#page table select")?.value==="reviewing"');
  await capture('16_admin_feedback');
  await route('camera','Camera Learning Studio');
  await wait('document.querySelector(".camera-status")?.textContent==="Camera đang tắt."');
  await button('Bật camera');
  await wait('document.querySelector(".camera-surface canvas:not([hidden])")');
  await capture('24_admin_camera');
  await button('Tắt camera');
  await route('annotation','AI Annotation Studio');
  await capture('17_admin_annotation');
  await route('datasets','Quản lý dataset');
  await wait('document.querySelector(".portal-tool-content h1")?.textContent.includes("Dataset Builder")');
  await capture('18_admin_dataset');
  await route('continual-learning','Auto Learning Center');
  await wait('document.querySelectorAll("#page .kpi").length>=4');
  await capture('19_admin_learning');
  await route('performance','Hiệu suất mô hình');
  await capture('20_admin_performance');
  await route('training','Tiến độ huấn luyện');
  await capture('25_admin_training');
  await route('registry','Phiên bản model');
  await wait(title('Đang phục vụ'));
  await capture('21_admin_registry');
  await route('audit','Nhật ký hoạt động');
  await wait('document.querySelector("#page table")?.textContent.includes("feedback_reviewed")');
  await capture('22_admin_audit');
  if(process.env.ASSET_QA_RELEASE==='1'){
    const screens=[
      ['data-completion','Hoàn thiện dữ liệu huấn luyện','31_data_readiness'],
      ['learning','Learning Intelligence','32_data_enrichment'],
      ['learning-history','Lịch sử học hỏi','33_learning_history'],
      ['resources','Tài nguyên hệ thống','34_system_resources'],
      ['knowledge','Nguồn kiến thức','35_knowledge'],
      ['settings','Cài đặt','36_settings'],
    ];
    for(const [slug,heading,name] of screens){
      await route(slug,heading);
      await wait('!document.querySelector("#page .spinner")');
      assert.equal(await read('document.querySelector("#page").textContent.includes("Không tải được dữ liệu")'),false);
      await capture(name);
    }
    checks.push('Mở các trang độ phủ dữ liệu, làm giàu, lịch sử học, tài nguyên, nguồn kiến thức và cài đặt');
  }
  await route('overview','Trung tâm vận hành');
  await wait('document.querySelectorAll("#page .kpi").length===4');
  await viewport(390,844,true);
  await noOverflow(390);
  await click('#theme-toggle');
  await wait('document.documentElement.dataset.theme==="dark"');
  await capture('23_admin_mobile_dark');
  await click('#account-menu');
  await click('#logout');
  await wait('location.pathname==="/admin/login/"');
  assert.deepEqual(errors,[]);
  assert.deepEqual(requests.filter(([status,url])=>status>=500||url.startsWith('/studio-static/')),[]);
  checks.push('Dashboard và trạng thái quản trị, hạ quyền theo vai trò, phản hồi thật, nhật ký, mobile/tablet và theme');
  checks.push('Cổng Admin có đăng nhập riêng, chặn USER và trở về đúng trang khi Admin đăng xuất.');
  checks.push('Đồ họa kết quả với '+boxes+' nhãn, zoom, vừa khung, toàn màn hình và xuất CSV/JSON.');
  await fs.rm(path.join(screen,'qa_failure.png'),{force:true});
}catch(error){failure=error.message;await capture('qa_failure').catch(()=>{});}
finally{
  await fs.writeFile(path.join(root,'browser_results.json'),JSON.stringify({passed:!failure,checks,errors,requests,failure},null,2)+'\n');
  if(ws.readyState!==WebSocket.CLOSED){
    const closed=new Promise(resolve=>ws.addEventListener('close',resolve,{once:true}));
    ws.close();
    await Promise.race([closed,delay(1000)]);
  }
  await fetch(debug+'/json/close/'+tab.id).catch(()=>{});
}
if(failure)throw new Error(failure);
console.log('Passed '+checks.length+' browser verification groups.');
