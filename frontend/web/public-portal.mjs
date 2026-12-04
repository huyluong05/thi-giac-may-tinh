import {api,endpoint,json} from './api.mjs';
import {loadPreferences,savePreferences} from './preferences.mjs';
import {icon} from './ui.mjs';

const $=id=>document.getElementById(id);
const media=matchMedia('(prefers-color-scheme: dark)');
const theme=$('public-theme');
function applyTheme(){
  const {theme:choice}=loadPreferences();
  const dark=choice==='dark'||(choice==='system'&&media.matches);
  document.documentElement.dataset.theme=dark?'dark':'light';
  theme.replaceChildren(icon(dark?'sun':'moon'));
}
applyTheme();
media.addEventListener('change',applyTheme);
theme.addEventListener('click',()=>{
  savePreferences({...loadPreferences(),theme:document.documentElement.dataset.theme==='dark'?'light':'dark'});
  applyTheme();
});
$('public-mark').append(icon('studio',23));
const form=$('auth-form');
const signingUp=document.body.dataset.public==='register';
const adminSignIn=document.body.dataset.public==='admin-login';
const success=$('registration-success');
if(success&&new URLSearchParams(location.search).get('registered')==='1')success.hidden=false;
if(form&&(!signingUp||document.body.dataset.registration!=='closed')){
  const message=$('auth-message');
  const password=form.elements.password;
  $('show-password').addEventListener('click',event=>{
    const show=password.type==='password';
    password.type=show?'text':'password';
    event.currentTarget.setAttribute('aria-pressed',String(show));
    event.currentTarget.textContent=show?'Ẩn':'Hiện';
  });
  const confirmPassword=form.elements.confirm_password;
  if(confirmPassword){
    const clearMismatch=()=>confirmPassword.setCustomValidity('');
    password.addEventListener('input',clearMismatch);
    confirmPassword.addEventListener('input',clearMismatch);
  }
  form.addEventListener('submit',async event=>{
    event.preventDefault();
    const submit=$('auth-submit');
    if(submit.disabled)return;
    if(confirmPassword&&password.value!==confirmPassword.value){
      confirmPassword.setCustomValidity('Hai mật khẩu chưa khớp.');
      confirmPassword.reportValidity();
      confirmPassword.focus();
      return;
    }
    submit.disabled=true;
    message.classList.remove('error-text');
    message.textContent=signingUp?'Đang tạo tài khoản…':'Đang xác minh tài khoản…';
    try{
      const {confirm_password,...fields}=Object.fromEntries(new FormData(form));
      const request=json(adminSignIn?{...fields,portal:'admin'}:fields);
      request.headers['X-Asset-Request']='portal';
      const actor=await api(endpoint(signingUp?'auth/register':'auth/login'),request);
      location.replace(signingUp?'/login/?registered=1':actor.role==='ADMIN'?'/admin/':'/ui/');
    }catch(error){
      message.classList.add('error-text');
      message.textContent=error.code==='validation_error'?'Kiểm tra lại thông tin trong biểu mẫu.':error.message;
      submit.disabled=false;
    }
  });
  $('auth-submit').disabled=false;
  form.dataset.ready='true';
}
