import {api,endpoint} from './api.mjs';
import {CLASS_NAMES} from './helpers.mjs';
import {createFeedback} from './feedback.mjs';
import {loadPreferences,savePreferences} from './preferences.mjs';
import {overviewPage} from './overview.mjs';
import {detectionPage} from './detection.mjs';
import {classesPage,feedbackPage,historyPage,resultPage} from './records.mjs';
import {datasetPage,performancePage,trainingPage} from './monitoring.mjs';
import {guidePage,settingsPage} from './system.mjs';
import {cameraPage} from './camera.mjs';
import {cameraDataPage,cameraReviewPage} from './camera-records.mjs';
import {annotationPage} from './annotation-studio.mjs';
import {learningPage} from './learning.mjs';
import {datasetBuilderPage} from './dataset-builder.mjs';
import {dataCompletionPage} from './data-completion.mjs';
import {continualPage} from './continual.mjs';
import {h,icon,loading,placeholder,link,shortId,toast} from './ui.mjs';

const $=id=>document.getElementById(id);
const sections=[
  ['Không gian làm việc',[
    ['overview','Tổng quan','grid',overviewPage],
    ['detect','Nhận diện ảnh','scan',(host,ctx)=>detectionPage(host,ctx,false)],
    ['batch','Kiểm kê lô','layers',(host,ctx)=>detectionPage(host,ctx,true)],
    ['camera','Camera Learning Studio','camera',cameraPage],
    ['annotation','AI Annotation Studio','scan',annotationPage]]],
  ['Quản lý tài sản',[
    ['history','Lịch sử kiểm kê','history',historyPage],
    ['classes','Danh mục tài sản','tags',classesPage],
    ['feedback','Phản hồi AI','message',feedbackPage],
    ['camera-review','Kiểm duyệt mẫu camera','list',cameraReviewPage]]],
  ['Theo dõi AI',[
    ['performance','Hiệu suất mô hình','activity',performancePage],
    ['dataset','Dữ liệu huấn luyện','database',datasetPage],
    ['camera-data','Tiến độ thu thập','database',cameraDataPage],
    ['learning','Learning Intelligence','activity',learningPage],
    ['data-completion','Hoàn thiện dữ liệu','check',dataCompletionPage],
    ['continual-learning','Auto Learning Center','pulse',continualPage],
    ['dataset-builder','Dataset Builder','database',datasetBuilderPage],
    ['training','Tiến độ huấn luyện','pulse',trainingPage]]],
  ['Hệ thống',[
    ['settings','Cài đặt','settings',settingsPage],
    ['guide','Hướng dẫn','guide',guidePage]]]
];
const routes=new Map(sections.flatMap(group=>group[1]).map(([key,...data])=>[key,data]));
routes.set('result',['Chi tiết phiên','image',resultPage]);
const media=matchMedia('(prefers-color-scheme: dark)');
const mobile=matchMedia('(max-width: 850px)');
let preferences=loadPreferences(),routeController=null,dispose=null,booted=false,metadataPending=null;
let online=null,settings=null,model=null,classes=CLASS_NAMES.map((name,id)=>({name,id})),drawer=false;
const feedback=createFeedback({api,
  onSaved:()=>{toast('Đã lưu phản hồi.');document.dispatchEvent(new Event('asset:feedback'));}});
const ctx={
  get preferences(){return preferences;},get model(){return model;},get settings(){return settings;},
  get classes(){return classes;},get online(){return online;},
  save(patch){preferences=savePreferences({...preferences,...patch});applyPreferences();},
  refreshMetadata,
  openFeedback:feedback.open
};
function setMobile(open,restoreFocus=false){
  const wasOpen=drawer;
  drawer=mobile.matches&&open;
  document.documentElement.classList.toggle('drawer',drawer);
  $('scrim').hidden=!drawer;
  $('sidebar-close').hidden=!drawer;
  $('sidebar').inert=mobile.matches&&!drawer;
  document.querySelector('.main-shell').inert=drawer;
  document.querySelector('.skip-link').inert=drawer;
  if(drawer){
    $('sidebar').setAttribute('role','dialog');
    $('sidebar').setAttribute('aria-modal','true');
  }else{
    $('sidebar').removeAttribute('role');
    $('sidebar').removeAttribute('aria-modal');
  }
  $('nav-toggle').setAttribute('aria-expanded',String(mobile.matches?drawer:!preferences.collapsed));
  $('nav-toggle').setAttribute('aria-label',mobile.matches?(drawer?'Đóng menu':'Mở menu'):(preferences.collapsed?'Mở rộng menu':'Thu gọn menu'));
  if(drawer&&!wasOpen)($('nav').querySelector('[aria-current=page]')||$('sidebar-close')).focus();
  if(!drawer&&wasOpen&&restoreFocus)$('nav-toggle').focus();
}
function applyPreferences(){
  const dark=preferences.theme==='dark'||(preferences.theme==='system'&&media.matches);
  const root=document.documentElement;
  root.dataset.theme=dark?'dark':'light';root.dataset.density=preferences.density;
  root.classList.toggle('collapsed',preferences.collapsed);
  $('theme-toggle').replaceChildren(icon(dark?'sun':'moon'));
  $('theme-toggle').title=dark?'Chuyển sang giao diện sáng':'Chuyển sang giao diện tối';
  $('theme-toggle').setAttribute('aria-label',$('theme-toggle').title);
  setMobile(drawer);
  document.dispatchEvent(new Event('asset:preferences'));
}
async function refreshMetadata(){
  if(metadataPending)return metadataPending;
  metadataPending=(async()=>{
    const signal=AbortSignal.timeout?AbortSignal.timeout(6500):undefined;
    const [health,labels,config,current]=await Promise.allSettled([
      api('/health',{signal}),api(endpoint('classes'),{signal}),api(endpoint('workspace'),{signal}),api(endpoint('models/current'),{signal})]);
    online=health.status==='fulfilled'&&health.value.status==='ok';
    if(labels.status==='fulfilled'&&labels.value.length)classes=labels.value;
    if(config.status==='fulfilled')settings=config.value;
    model=current.status==='fulfilled'?current.value:null;
    const connection=$('connection');
    connection.dataset.state=online?'online':'offline';
    connection.replaceChildren(h('span'),online?'Đã kết nối':'Mất kết nối');
    const badge=$('model-badge');
    badge.hidden=!model;badge.textContent=model?'Model · '+shortId(model.model_id):'';
    if(model)badge.title='Model hiện hành · '+model.model_id;
    $('footer-version').textContent=settings?.version?'v'+settings.version:'';
    document.dispatchEvent(new Event('asset:metadata'));
  })();
  try{await metadataPending;}finally{metadataPending=null;}
}
function parseRoute(){
  const value=location.hash.slice(1)||'overview';
  const [path,query]=value.split('?');
  const [key,id,img]=path.split('/');
  return {key,id,img,params:new URLSearchParams(query),known:routes.has(key)};
}
function renderRoute(focus=true){
  if(!booted)return;
  routeController?.abort();dispose?.();dispose=null;
  routeController=new AbortController();
  const route=parseRoute();
  const page=routes.get(route.key),name=page?.[0]||'Không tìm thấy trang';
  const host=$('page');
  feedback.close();
  $('toasts').replaceChildren();
  $('crumb').textContent=name;document.title=name+' · Asset Studio';
  $('nav').querySelectorAll('a').forEach(a=>{
    if(a.dataset.page===(route.key==='result'?'history':route.key))a.setAttribute('aria-current','page');
    else a.removeAttribute('aria-current');
  });
  setMobile(false);
  const pageCtx=Object.create(ctx,{signal:{value:routeController.signal},params:{value:route.params}});
  if(!route.known||(route.key==='result'&&!/^[a-f0-9]{32}$/.test(route.id||''))){
    host.replaceChildren(placeholder('Không tìm thấy trang','Đường dẫn có thể đã thay đổi.',[link('Tổng quan','back','#overview')]));
  }else dispose=page[2](host,pageCtx,route.id,route.img)||null;
  window.scrollTo({top:0,behavior:'instant'});
  if(focus)$('main').focus({preventScroll:true});
}
$('nav').replaceChildren(...sections.map(([title,items])=>h('div',{class:'nav-group'},
  h('p',{class:'nav-label'},title),items.map(([key,name,glyph])=>
    h('a',{href:'#'+key,class:'nav-link','data-page':key,title:name,'aria-label':name},icon(glyph,19),h('span',{class:'nav-copy'},name))))));
$('brand-icon').append(icon('studio',23));
$('nav-toggle').append(icon('menu',21));
$('nav-toggle').addEventListener('click',()=>{if(mobile.matches)setMobile(!drawer);else ctx.save({collapsed:!preferences.collapsed});});
$('sidebar-close').append(icon('close'));
$('sidebar-close').addEventListener('click',()=>setMobile(false,true));
$('sidebar').addEventListener('click',event=>{if(drawer&&event.target.closest('a'))setMobile(false,true);});
$('scrim').addEventListener('click',()=>setMobile(false,true));
document.addEventListener('keydown',event=>{
  if(!drawer)return;
  if(event.key==='Escape'){event.preventDefault();setMobile(false,true);return;}
  if(event.key!=='Tab')return;
  const controls=[...$('sidebar').querySelectorAll('a[href], button:not([disabled])')];
  const first=controls[0],last=controls.at(-1);
  if(event.shiftKey&&document.activeElement===first){event.preventDefault();last.focus();}
  if(!event.shiftKey&&document.activeElement===last){event.preventDefault();first.focus();}
});
media.addEventListener('change',applyPreferences);
mobile.addEventListener('change',()=>setMobile(false));
$('theme-toggle').addEventListener('click',()=>ctx.save({theme:document.documentElement.dataset.theme==='dark'?'light':'dark'}));
document.querySelector('.skip-link').addEventListener('click',event=>{event.preventDefault();$('main').focus();});
window.addEventListener('hashchange',()=>renderRoute());
window.addEventListener('pageshow',event=>{
  if(event.persisted&&parseRoute().key==='camera')renderRoute(false);
});
window.addEventListener('online',refreshMetadata);
window.addEventListener('offline',refreshMetadata);
document.addEventListener('visibilitychange',()=>{if(!document.hidden)refreshMetadata();});
applyPreferences();
$('page').replaceChildren(loading());
await refreshMetadata();
booted=true;renderRoute(false);
