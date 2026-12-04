import {api,endpoint,json} from './api.mjs';
import {number,percent} from './helpers.mjs';
import {btn,dateText,feedbackStatuses,field,h,heading,issues,link,loading,panel,pill,placeholder,refreshError,resultLink,select,shortId,table} from './ui.mjs';

function listing(host,ctx,{title,description,search,path,columns,rows,limit=25,filters={},before=null,empty='Chưa có bản ghi.'}){
  const body=h('div',{},loading());
  const input=search?h('input',{type:'search',maxlength:80,placeholder:search,'aria-label':search}):null;
  const filterForm=input?h('form',{class:'portal-filters',onsubmit:event=>{event.preventDefault();load(0);}},input,
    Object.values(filters),h('button',{class:'button',type:'submit'},'Tìm')):null;
  let revision=0,offset=0,controller;
  async function load(next=offset){
    const version=++revision;
    offset=next;controller?.abort();controller=new AbortController();
    body.replaceChildren(loading());
    try{
      const args=Object.fromEntries(Object.entries(filters).map(([key,control])=>[key,control.value]));
      const data=await api(endpoint(path,{...args,offset,...(input?{q:input.value.trim()}:{}),...(limit!==25?{limit}:{})}),
        {signal:AbortSignal.any([ctx.signal,controller.signal])});
      if(ctx.signal.aborted||version!==revision)return;
      if(offset&&!data.items.length){load(Math.max(0,offset-limit));return;}
      body.replaceChildren(data.items.length?table(columns,data.items.map(row=>rows(row,()=>load(offset))),title):
        placeholder(empty,null,[],'list'),
        h('div',{class:'pagination'},h('span',{class:'subtle'},number(data.total)+' bản ghi'),
          h('div',{class:'actions'},btn('Trước','back',()=>load(offset-limit),{disabled:offset===0}),
            btn('Sau','arrow',()=>load(offset+limit),{disabled:offset+limit>=data.total}))));
    }catch(error){if(!ctx.signal.aborted&&version===revision)body.replaceChildren(refreshError(error,()=>load(offset)));}
  }
  host.replaceChildren(heading(title,description,[btn('Làm mới','refresh',()=>load())]),
    before,panel('Danh sách',null,h('div',{},filterForm,body)));
  load();
  return load;
}

export function accountsPage(host,ctx){
  const username=h('input',{name:'username',autocomplete:'off',required:true,minlength:3,maxlength:64});
  const display=h('input',{name:'display_name',autocomplete:'off',required:true,maxlength:80});
  const password=h('input',{name:'password',type:'password',autocomplete:'new-password',required:true,minlength:12,maxlength:128});
  const roles=[['USER','Người dùng'],['ADMIN','Quản trị viên']];
  const role=select(roles,{name:'role'});
  const note=h('p',{role:'status'});
  const create=h('button',{type:'submit',class:'button primary'},'Tạo tài khoản');
  const form=h('form',{class:'form-grid panel-body',onsubmit:async event=>{
    event.preventDefault();
    const target=event.currentTarget;
    create.disabled=true;
    try{
      await api(endpoint('admin/accounts'),{...json(Object.fromEntries(new FormData(target))),signal:ctx.signal});
      target.reset();note.textContent='Đã tạo tài khoản.';load(0);
    }catch(error){note.textContent=error.message;}
    finally{create.disabled=false;}
  }},
  h('div',{class:'form-columns'},field('Tên đăng nhập',username),field('Tên hiển thị',display),
    field('Mật khẩu tạm',password),field('Vai trò',role)),h('div',{class:'actions'},create,note));
  const load=listing(host,ctx,{title:'Người dùng',description:'Tạo tài khoản, cấp quyền và thu hồi phiên đăng nhập.',
    search:'Tìm theo tên',path:'admin/accounts',columns:['Tài khoản','Trạng thái','Vai trò và quyền truy cập'],
    filters:{role:select([['','Tất cả vai trò'],...roles],{'aria-label':'Lọc vai trò'}),
      active:select([['','Mọi trạng thái'],['true','Đang mở'],['false','Đã khóa']],{'aria-label':'Lọc trạng thái'})},
    before:panel('Tạo tài khoản','Mật khẩu từ 12 ký tự.',form),empty:'Chưa tìm thấy tài khoản.',
    rows(item,refresh){
      const role=select(roles,{'aria-label':'Vai trò của '+item.username},item.role);
      const state=select([['true','Đang mở'],['false','Đã khóa']],{'aria-label':'Trạng thái '+item.username},String(Boolean(item.active)));
      const notice=h('p',{role:'status'});
      const apply=btn('Lưu quyền','check',()=>save(false));
      const revoke=btn('Thu hồi phiên','close',()=>save(true));
      async function save(revokeOnly){
        const currentRole=revokeOnly?item.role:role.value;
        const active=revokeOnly?Boolean(item.active):state.value==='true';
        if((revokeOnly||currentRole!==item.role||active!==Boolean(item.active))&&
          !confirm((revokeOnly?'Thu hồi các phiên của ':'Cập nhật quyền của ')+item.username+'?'))return;
        apply.disabled=revoke.disabled=true;
        try{
          await api(endpoint('admin/accounts/'+item.id),{...json({role:currentRole,active,revoke_sessions:revokeOnly}),signal:ctx.signal});
          refresh();
        }catch(error){notice.textContent=error.message;apply.disabled=revoke.disabled=false;}
      }
      return [h('div',{class:'account-table-name'},h('strong',{},item.display_name),h('small',{},'@'+item.username)),
        pill(item.active?'Đang mở':'Đã khóa',item.active?'green':'amber'),h('div',{},h('div',{class:'actions'},role,state,apply,revoke),notice)];
    }});
}

export function auditPage(host,ctx){
  listing(host,ctx,{title:'Nhật ký hoạt động',description:'Tra cứu thao tác tài khoản và các yêu cầu quản trị.',
    search:'Tìm tài khoản hoặc thao tác',path:'admin/audit',columns:['Thời điểm','Tài khoản','Thao tác','Mục tiêu'],
    rows:row=>[new Date(row.timestamp*1000).toLocaleString('vi-VN'),row.username||'Hệ thống',row.action,row.target||'—']});
}

export function adminFeedbackPage(host,ctx){
  listing(host,ctx,{title:'Quản lý phản hồi',description:'Đối chiếu phản hồi và chuyển ảnh đã được đồng ý sang hàng đợi kiểm duyệt.',
    path:'feedback',limit:20,columns:['Phiên / ảnh','Nội dung','Trạng thái và xử lý'],
    rows(item,refresh){
      const statuses=Object.entries(feedbackStatuses);
      const status=select(statuses,{'aria-label':'Trạng thái phản hồi '+shortId(item.id)},item.status);
      const notice=h('p',{role:'status'});
      const update=btn('Lưu trạng thái','check',()=>save(false));
      const send=item.learning_consent&&!item.annotation_sample?btn('Gửi sang kiểm duyệt','arrow',()=>save(true)):null;
      async function save(intake){
        if(intake&&!confirm('Chuyển ảnh nguồn đã được đồng ý sang hàng đợi kiểm duyệt?'))return;
        update.disabled=true;if(send)send.disabled=true;
        try{
          await api(endpoint('admin/feedback/'+item.id+'/review'),
            {...json({status:intake?'accepted':status.value,send_to_annotation:intake}),signal:ctx.signal});
          refresh();
        }catch(error){notice.textContent=error.message;update.disabled=false;if(send)send.disabled=false;}
      }
      return [
        link(shortId(item.job_id)+' / '+item.image_id,'image',resultLink(item.job_id)+'/'+item.image_id),
        h('div',{class:'form-grid'},h('strong',{},issues[item.kind]),h('p',{class:'feedback-note'},item.note||''),
          h('small',{},dateText(item.created_at)),pill(item.learning_consent?'Đồng ý chia sẻ ảnh':'Chỉ phản hồi kết quả',item.learning_consent?'green':'')),
        h('div',{},h('div',{class:'actions'},status,update,send,
          item.annotation_sample?link('Mở nhãn','scan','#annotation?sample='+item.annotation_sample):null),notice),
      ];
    }});
}

export function registryPage(host,ctx){
  const body=h('div',{class:'page-stack'},loading());
  host.replaceChildren(heading('Phiên bản model','Xem model đang phục vụ, candidate và lịch sử chuyển phiên bản.',
    [link('Quality gate và khôi phục','activity','#continual-learning')]),body);
  async function load(){
    const results=await Promise.allSettled(['admin/registry','continual-learning/status'].map(path=>
      api(endpoint(path),{signal:ctx.signal,timeoutMs:60000})));
    if(ctx.signal.aborted)return;
    const [info,learning]=results.map(result=>result.status==='fulfilled'?result.value:null);
    const current=info?.current;
    const candidates=learning?.rounds.filter(job=>job.candidate_sha||job.has_validation_report);
    body.replaceChildren(
      panel('Đang phục vụ',null,current?h('div',{class:'panel-body form-grid'},
        pill('Model chính','green'),h('strong',{},current.name),h('code',{},current.model_id),
        h('p',{},'mAP50 test '+percent(current.evaluation?.value)+' · '+(current.loaded?'Đã nạp':'Sẽ nạp khi cần'))):
        refreshError(results[0].reason,load)),
      panel('Candidate','Theo dõi đánh giá trên từng vòng học.',candidates?.length?table(['Vòng','Trạng thái','Thời điểm'],
        candidates.map(job=>[link(shortId(job.id),'arrow','#continual-learning'),job.state,job.created_at||'—']),'Các candidate'):
        learning?placeholder('Chưa có candidate','Xem điều kiện bắt đầu trong AI Learning Center.',[],'layers'):refreshError(results[1].reason,load)),
      panel('Lịch sử phát hành',null,info?.releases.length?table(['Thao tác','Model','Thời điểm'],
        info.releases.map(row=>[row.action,h('code',{},row.after_sha||row.restored_sha||row.sha256||row.id),
          dateText(row.time||row.timestamp||row.created_at||row.at)]),'Lịch sử phát hành'):
        info?placeholder('Chưa có lần phát hành ghi nhận','Model hiện hành được đọc từ hệ thống đang phục vụ.',[],'history'):null));
  }
  load();
}
