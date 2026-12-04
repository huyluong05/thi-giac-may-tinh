import {api,endpoint,setPortalSession,json,signInPath} from './api.mjs';
import {createFeedback} from './feedback.mjs';
import {CLASS_NAMES} from './helpers.mjs';
import {loadPreferences,savePreferences} from './preferences.mjs';
import {btn,h,heading,icon,link,loading,panel,placeholder,refreshError,toast} from './ui.mjs';

const $=id=>document.getElementById(id);
const portrait=matchMedia('(max-width: 850px)');
const color=matchMedia('(prefers-color-scheme: dark)');

function accountPage(host,ctx){
  const notice=h('p',{role:'status'});
  const profile=h('input',{name:'display_name',value:ctx.actor.display_name,required:true,maxlength:80,autocomplete:'name'});
  const old=h('input',{name:'current',type:'password',required:true,autocomplete:'current-password',maxlength:128});
  const next=h('input',{name:'password',type:'password',required:true,autocomplete:'new-password',minlength:12,maxlength:128});
  function form(action,inputs,label,saved){
    const submit=h('button',{class:'button primary',type:'submit'},label);
    return h('form',{class:'form-grid panel-body',onsubmit:async event=>{
      event.preventDefault();
      const fields=Object.fromEntries(new FormData(event.currentTarget));
      submit.disabled=true;
      try{await api(endpoint('auth/'+action),{...json(fields),signal:ctx.signal});saved(fields);}
      catch(error){if(!ctx.signal.aborted)notice.textContent=error.message;}
      finally{submit.disabled=false;}
    }},inputs,submit);
  }
  host.replaceChildren(heading('Hồ sơ và mật khẩu','Tài khoản '+ctx.actor.username),
    h('div',{class:'portal-grid two'},panel('Tên hiển thị',null,form('profile',h('label',{},'Tên hiển thị',profile),'Lưu hồ sơ',fields=>{
      ctx.updateName(fields.display_name);notice.textContent='Đã lưu hồ sơ.';
    })),panel('Đổi mật khẩu','Đăng nhập lại sau khi đổi mật khẩu.',
      form('password',[h('label',{},'Mật khẩu hiện tại',old),h('label',{},'Mật khẩu mới',next)],'Đổi mật khẩu',()=>location.replace(signInPath(ctx.kind))))),notice);
}

export async function startPortal({kind,sections,extra={}}){
  let preferences=loadPreferences(), controller, dispose, epoch=0, drawer=false;
  let metadata, settings=null, model=null, online=null;
  let classes=CLASS_NAMES.map((name,id)=>({id,name}));
  const host=$('page');
  const fallback=()=>host.replaceChildren(refreshError(new Error('Không tải được phiên đăng nhập.'),()=>location.reload()));
  host.replaceChildren(loading());
  let actor;
  try{actor=await api(endpoint('auth/me'));}
  catch(error){if(error.status===401)location.replace(signInPath(kind));else fallback();return;}
  if(kind==='admin'&&actor.role!=='ADMIN'){location.replace(signInPath(kind));return;}
  setPortalSession(actor,kind);
  const switcher=$('admin-switch');
  if(switcher)switcher.hidden=actor.role!=='ADMIN';
  const updateName=name=>{
    actor.display_name=name.trim();
    $('account-name').textContent=actor.display_name;
    $('account-menu').textContent=Array.from(actor.display_name)[0]?.toUpperCase()||'A';
    $('account-menu').title=actor.display_name;
  };
  updateName(actor.display_name);
  const routes=new Map(sections.flatMap(([,pages])=>pages.map(([key,...data])=>[key,data])));
  for(const [key,data] of Object.entries(extra))routes.set(key,data);
  routes.set('account',['Hồ sơ và mật khẩu','settings',async()=>accountPage]);
  const feedback=createFeedback({api,onSaved:()=>{toast('Đã gửi phản hồi.');document.dispatchEvent(new Event('asset:feedback'));}});
  const ctx={
    kind,actor,updateName,openFeedback:feedback.open,refreshMetadata,
    get classes(){return classes;},get settings(){return settings;},get model(){return model;},
    get online(){return online;},get preferences(){return preferences;},
    save(patch){preferences=savePreferences({...preferences,...patch});applyTheme();},
  };
  function setDrawer(open,restore=false){
    const previous=drawer;
    drawer=portrait.matches&&open;
    document.documentElement.classList.toggle('drawer',drawer);
    $('scrim').hidden=!drawer;
    $('sidebar-close').hidden=!drawer;
    $('sidebar').inert=portrait.matches&&!drawer;
    document.querySelector('.main-shell').inert=drawer;
    document.querySelector('.skip-link').inert=drawer;
    if(drawer){$('sidebar').setAttribute('aria-modal','true');$('sidebar').setAttribute('role','dialog');}
    else{$('sidebar').removeAttribute('aria-modal');$('sidebar').removeAttribute('role');}
    $('nav-toggle').setAttribute('aria-expanded',String(portrait.matches?drawer:!preferences.collapsed));
    if(drawer&&!previous)($('nav').querySelector('[aria-current=page]')||$('sidebar-close')).focus();
    if(previous&&!drawer&&restore)$('nav-toggle').focus();
  }
  function applyTheme(){
    const dark=preferences.theme==='dark'||(preferences.theme==='system'&&color.matches);
    const root=document.documentElement;
    root.dataset.theme=dark?'dark':'light';
    root.dataset.density=preferences.density;
    root.classList.toggle('collapsed',preferences.collapsed);
    $('theme-toggle').replaceChildren(icon(dark?'sun':'moon'));
    $('theme-toggle').setAttribute('aria-label',dark?'Chuyển sang giao diện sáng':'Chuyển sang giao diện tối');
    setDrawer(drawer);
    document.dispatchEvent(new Event('asset:preferences'));
  }
  async function refreshMetadata(){
    if(metadata)return metadata;
    const paths=['classes','workspace',...(kind==='admin'?['models/current']:[])];
    metadata=Promise.allSettled(paths.map(path=>api(endpoint(path),{timeoutMs:5500}))).then(results=>{
      const [labels,limits,current]=results;
      online=labels.status==='fulfilled';
      if(online&&labels.value.length)classes=labels.value;
      if(limits.status==='fulfilled')settings=limits.value;
      if(current?.status==='fulfilled')model=current.value;
      document.dispatchEvent(new Event('asset:metadata'));
    }).finally(()=>{metadata=null;});
    return metadata;
  }
  async function navigate(focus=true){
    const version=++epoch;
    controller?.abort();dispose?.();dispose=null;
    controller=new AbortController();
    const {signal}=controller;
    const [segment,query]=location.hash.slice(1).split('?'), [key,id,image]=(segment||'overview').split('/');
    const route=routes.get(key);
    const title=route?.[0]||'Không tìm thấy trang';
    feedback.close();
    $('crumb').textContent=title;
    document.title=title+' | Asset Studio';
    $('nav').querySelectorAll('a').forEach(a=>{
      if(a.dataset.page===(key==='result'?'history':key))a.setAttribute('aria-current','page');
      else a.removeAttribute('aria-current');
    });
    setDrawer(false);
    document.querySelector('.account-menu').open=false;
    host.replaceChildren(loading());
    if(!route||(key==='result'&&!/^[a-f0-9]{32}$/.test(id||''))){
      host.replaceChildren(placeholder('Không tìm thấy trang','Đường dẫn có thể đã thay đổi.',[link('Tổng quan','back','#overview')]));
    }else{
      try{
        const render=await route[2]();
        if(version!==epoch||signal.aborted)return;
        const view=Object.create(ctx,{signal:{value:signal},params:{value:new URLSearchParams(query)}});
        dispose=render(host,view,id,image)||null;
      }catch(error){if(!signal.aborted)host.replaceChildren(refreshError(error,()=>navigate(false)));}
    }
    if(version===epoch){
      window.scrollTo({top:0,behavior:'instant'});
      if(focus)$('main').focus({preventScroll:true});
    }
  }
  $('nav').replaceChildren(...sections.map(([title,pages])=>h('div',{class:'nav-group'},
    h('p',{class:'nav-label'},title),pages.map(([key,name,glyph])=>
      h('a',{href:'#'+key,class:'nav-link','data-page':key,title:name,'aria-label':name},icon(glyph,19),h('span',{class:'nav-copy'},name))))));
  $('brand-icon').append(icon('studio',23));
  $('nav-toggle').append(icon('menu',21));
  $('sidebar-close').append(icon('close'));
  $('nav-toggle').addEventListener('click',()=>portrait.matches?setDrawer(!drawer):ctx.save({collapsed:!preferences.collapsed}));
  $('sidebar-close').addEventListener('click',()=>setDrawer(false,true));
  $('scrim').addEventListener('click',()=>setDrawer(false,true));
  $('sidebar').addEventListener('click',event=>{if(drawer&&event.target.closest('a'))setDrawer(false,true);});
  document.addEventListener('keydown',event=>{
    if(event.key==='Escape'&&document.querySelector('.account-menu').open){
      document.querySelector('.account-menu').open=false;$('account-menu').focus();return;
    }
    if(!drawer)return;
    if(event.key==='Escape'){setDrawer(false,true);return;}
    if(event.key!=='Tab')return;
    const controls=[...$('sidebar').querySelectorAll('a[href], button:not([disabled])')];
    if(event.shiftKey&&document.activeElement===controls[0]){event.preventDefault();controls.at(-1).focus();}
    if(!event.shiftKey&&document.activeElement===controls.at(-1)){event.preventDefault();controls[0].focus();}
  });
  $('logout').addEventListener('click',async()=>{
    const button=$('logout');
    button.disabled=true;
    try{await api(endpoint('auth/logout'),json({}));location.replace(signInPath(kind));}
    catch(error){button.disabled=false;toast(error.message,'danger');}
  });
  $('theme-toggle').addEventListener('click',()=>ctx.save({theme:document.documentElement.dataset.theme==='dark'?'light':'dark'}));
  document.querySelector('.skip-link').addEventListener('click',event=>{event.preventDefault();$('main').focus();});
  portrait.addEventListener('change',()=>setDrawer(false));
  color.addEventListener('change',applyTheme);
  window.addEventListener('hashchange',()=>navigate());
  window.addEventListener('pageshow',event=>{if(event.persisted)location.reload();});
  applyTheme();
  await refreshMetadata();
  await navigate(false);
}

export const loadPage=(module,name)=>async()=> (await module())[name];
export function toolbox(host,ctx,{title,description,tabs}){
  let cleanup;
  const tab=ctx.params.get('view');
  const active=tabs.find(item=>item[0]===tab)||tabs[0];
  const content=h('div',{class:'portal-tool-content'},loading());
  host.replaceChildren(heading(title,description),h('nav',{class:'portal-tabs','aria-label':title},
    tabs.map(([id,label])=>h('a',{href:location.hash.split('?')[0]+'?view='+id,'aria-current':id===active[0]?'page':null},label))),content);
  active[2]().then(render=>{if(!ctx.signal.aborted)cleanup=render(content,ctx)||null;}).catch(error=>{
    if(!ctx.signal.aborted)content.replaceChildren(refreshError(error,()=>location.reload()));
  });
  return ()=>cleanup?.();
}
