import {assetUrl, COLORS, LABELS, number, percent} from './helpers.mjs';

const paths = {
  camera:'M4 6h12v12H4z M16 10l4-3v10l-4-3',
  pause:'M9 5v14m6-14v14',
  studio:'M3 8V4a1 1 0 0 1 1-1h4m8 0h4a1 1 0 0 1 1 1v4m0 8v4a1 1 0 0 1-1 1h-4m-8 0H4a1 1 0 0 1-1-1v-4m5-1 4 2 4-2V9l-4-2-4 2v6Zm0-6 4 2 4-2m-4 2v6',
  grid:'M3 3h7v7H3zm11 0h7v7h-7zM3 14h7v7H3zm11 0h7v7h-7z',
  scan:'M4 8V4h4m8 0h4v4m0 8v4h-4m-8 0H4v-4m0-4h16',
  layers:'m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5',
  history:'M4 11a8 8 0 1 1 2 6m-2-2v-4h4m4-4v5l3 2',
  tags:'M3 4h8l10 10-7 7L4 11 3 4zm5 4h.01',
  message:'M4 4h16v12h-9l-5 4v-4H4z',
  activity:'M3 17h18M4 13l5-5 4 4 6-7m-4 0h4v4',
  database:'M20 6c0 2-4 3-8 3s-8-1-8-3 4-3 8-3 8 1 8 3zm0 0v12c0 2-4 3-8 3s-8-1-8-3V6m0 6c0 2 4 3 8 3s8-1 8-3',
  pulse:'M3 12h4l3-7 4 14 3-7h4',
  settings:'M12 8a4 4 0 1 1 0 8 4 4 0 0 1 0-8Zm0-5v2m0 14v2M3 12h2m14 0h2M6 6l1.5 1.5m9 9L18 18M6 18l1.5-1.5m9-9L18 6',
  guide:'M4 4h12a3 3 0 0 1 3 3v13H6a2 2 0 0 1 0-4h13M4 18V6a2 2 0 0 1 2-2m2 4h7m-7 4h5',
  image:'M3 4h18v16H3zm1 13 5-5 4 4 3-3 4 4m-5-8h.01',
  menu:'M4 5h16v14H4zM9 5v14',
  moon:'M20 15a8.5 8.5 0 0 1-11-11 8.5 8.5 0 1 0 11 11Z',
  sun:'M12 8a4 4 0 1 1 0 8 4 4 0 0 1 0-8Zm0-5v2m0 14v2M3 12h2m14 0h2M6 6l1.5 1.5m9 9L18 18M6 18l1.5-1.5m9-9L18 6',
  arrow:'M4 12h15m-6-6 6 6-6 6',
  back:'M20 12H5m6-6-6 6 6 6',
  expand:'M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5',
  upload:'M12 16V4m-5 5 5-5 5 5M4 15v5h16v-5',
  refresh:'M20 11a8 8 0 1 0-2 6m2-10v4h-4',
  check:'m5 12 4 4L19 6',
  close:'m6 6 12 12m0-12L6 18',
  search:'M10 4a6 6 0 1 0 0 12 6 6 0 0 0 0-12Zm5 11 5 5',
  clock:'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18Zm0 4v5l3 2',
  bolt:'m13 2-8 12h6l-1 8 9-12h-7z',
  target:'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18Zm0 5a4 4 0 1 0 0 8 4 4 0 0 0 0-8Zm0 4h.01',
  download:'M12 4v12m-5-5 5 5 5-5M4 17v3h16v-3',
  minus:'M5 12h14', plus:'M5 12h14m-7-7v14',
  list:'M5 6h14M5 12h14M5 18h14',
  eye:'M2 12s4-7 10-7 10 7 10 7-4 7-10 7-10-7-10-7Zm10-3a3 3 0 1 0 0 6 3 3 0 0 0 0-6Z',
  info:'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18Zm0 8v5m0-8h.01',
  chevron:'m9 6 6 6-6 6'
};
const svgNS='http://www.w3.org/2000/svg';
export function svg(tag, attrs={}) {
  const node=document.createElementNS(svgNS,tag);
  for(const [key,value] of Object.entries(attrs))node.setAttribute(key,value);
  return node;
}
export function icon(name,size=20) {
  const el=svg('svg',{viewBox:'0 0 24 24',width:size,height:size,fill:'none',stroke:'currentColor',
    'stroke-width':1.65,'stroke-linecap':'round','stroke-linejoin':'round','aria-hidden':'true',class:'icon'});
  el.append(svg('path',{d:paths[name]||paths.info}));
  return el;
}
export function h(tag, attrs={}, ...children) {
  const el=document.createElement(tag);
  for(const [key,value] of Object.entries(attrs)){
    if(value===null||value===undefined||value===false)continue;
    if(key.startsWith('on')&&typeof value==='function')el.addEventListener(key.slice(2),value);
    else if(key==='class')el.className=value;
    else if(key==='value')el.value=value;
    else if(key==='checked'||key==='disabled'||key==='hidden')el[key]=Boolean(value);
    else el.setAttribute(key,value);
  }
  el.append(...children.flat(Infinity).filter(child=>child!==null&&child!==undefined&&child!==false));
  return el;
}
export const label = name => LABELS[name] || name || '—';
export const dateText = value => value && !Number.isNaN(Date.parse(value)) ? new Intl.DateTimeFormat('vi-VN',{dateStyle:'short',timeStyle:'short'}).format(new Date(value)) : '—';
export const dateKey = day => day.getFullYear()+'-'+String(day.getMonth()+1).padStart(2,'0')+'-'+String(day.getDate()).padStart(2,'0');
export const moveDate = (day,days) => new Date(day.getFullYear(),day.getMonth(),day.getDate()+days);
export const shortId = value => value ? value.slice(0,10) : '—';
export const kindText = kind => kind==='inventory'?'Kiểm kê lô':'Nhận diện ảnh';
export const issues={wrong_class:'Nhầm lớp',false_positive:'Phát hiện nhầm',missed_object:'Bỏ sót',
  incorrect_count:'Đếm sai',incorrect_box:'Vùng nhận diện chưa đúng',other:'Phản hồi khác'};
export const feedbackStatuses={pending_review:'Đã gửi',reviewing:'Đang kiểm tra',accepted:'Đã tiếp nhận',rejected:'Đã từ chối',processed:'Đã xử lý'};
export const megabytes = bytes => Number.isFinite(bytes) ? number(Math.round(bytes/1048576*10)/10)+' MB' : '—';
export const resultLink = id => '#result/'+encodeURIComponent(id);
export const metricDelta = value => Number.isFinite(value) ? (value>0?'+':'')+(value*100).toFixed(2)+' đpt' : '—';
export const displayAp50 = (value,target) => value<target&&percent(value)===percent(target)?'< '+percent(target):percent(value);

export function btn(text, glyph, action, options={}) {
  const {className='button', title=text, disabled=false, ...rest}=options;
  return h('button',{type:'button',class:className,title,disabled,onclick:action,...rest},glyph?icon(glyph,17):null,text);
}
export function iconBtn(text,glyph,action, options={}) {
  return btn('',glyph,action,{className:'icon-button',title:text,'aria-label':text,...options});
}
export function link(text,glyph,href,style='button') {
  return h('a',{href,class:style},glyph?icon(glyph,17):null,text);
}
export function heading(title, description, actions=[]) {
  return h('div',{class:'page-head'},h('div',{},h('h1',{},title),h('p',{},description)),h('div',{class:'actions'},actions));
}
export function panel(title,description,content,actions=[]) {
  return h('section',{class:'panel'},
    h('header',{class:'panel-head'},h('div',{},h('h2',{},title),description?h('p',{},description):null),h('div',{class:'actions'},actions)),content);
}
export function placeholder(title,copy,actions=[],glyph='info') {
  return h('div',{class:'placeholder'},h('span',{class:'empty-icon'},icon(glyph,22)),h('strong',{},title),copy?h('p',{},copy):null,h('div',{class:'actions'},actions));
}
export const loading = () => h('div',{class:'placeholder',role:'status'},h('span',{class:'spinner'}),'Đang tải dữ liệu…');
export function refreshError(error,retry) {
  return placeholder('Không tải được dữ liệu',error.message,[btn('Thử lại','refresh',retry)]);
}
export function pill(text,tone='') {return h('span',{class:'pill '+tone},text);}
export function tag(name,id) {
  const dot=h('span',{class:'class-dot'});
  dot.style.backgroundColor=COLORS[id]||'#64748b';
  return h('span',{class:'class-tag'},dot,label(name));
}
export function table(headers,rows,caption='') {
  return h('div',{class:'table-wrap',role:'region',tabindex:'0','aria-label':caption || 'Bảng dữ liệu'},h('table',{},
    caption?h('caption',{class:'sr-only'},caption):null,
    h('thead',{},h('tr',{},headers.map(text=>h('th',{scope:'col'},text)))),
    h('tbody',{},rows.map(cells=>h('tr',{},cells.map(value=>h('td',{},value)))))));
}
export function select(choices, attrs={}, value=null) {
  const control=h('select',attrs,choices.map(([key,text])=>h('option',{value:String(key)},text)));
  if(value!==null)control.value=String(value);
  return control;
}
export const field = (text,control) => h('label',{class:'field'},text,control);
export function check(text,checked,onchange) {
  return h('label',{class:'check'},h('input',{type:'checkbox',checked,onchange}),h('span',{},text));
}
export function imageAsset(path,attrs={}) {
  const missing=()=>h('span',{class:'image-missing',role:'img','aria-label':'Ảnh không khả dụng'},icon('image'));
  try {
    const image=h('img',{src:assetUrl(path),decoding:'async',...attrs});
    if(!attrs.alt)image.addEventListener('error',()=>image.replaceWith(missing()),{once:true});
    return image;
  }catch{return missing();}
}
export function download(name,text,type) {
  const url=URL.createObjectURL(new Blob([text],{type}));
  const a=h('a',{href:url,download:name});document.body.append(a);a.click();a.remove();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
export function toast(text,tone='') {
  const host=document.getElementById('toasts');
  const node=h('div',{class:'toast '+tone},icon(tone==='danger'?'info':'check',17),h('span',{},text));
  host.append(node);
  setTimeout(()=>node.remove(),4500);
}
export function progress(value,max, name) {
  const bar=h('div',{class:'bar',role:'meter','aria-label':name,'aria-valuemin':0,'aria-valuemax':max,'aria-valuenow':value});
  const fill=h('span');
  fill.style.width=Math.min(100,value/Math.max(max,1)*100)+'%';bar.append(fill);return bar;
}
export function kpi(title,value,glyph,detail='',tone='blue') {
  return h('article',{class:'kpi'},h('span',{class:'kpi-icon '+tone},icon(glyph,20)),
    h('div',{class:'kpi-label'},title),h('strong',{},value),detail?h('small',{},detail):null);
}
export function apChart(classes, values, target=.98) {
  const chart=h('div',{class:'ap-chart'});
  for(const {id,name} of classes){
    const value=values?.[name], track=h('div',{class:'ap-track'}), line=h('span',{class:'ap-target'});
    line.style.left=target*100+'%';
    track.title=label(name)+' · '+(Number.isFinite(value)?'AP50 '+(value*100).toFixed(4)+'%':'Chưa có dữ liệu');
    if(Number.isFinite(value)){
      const fill=h('span',{class:'ap-fill'});
      fill.style.width=value*100+'%';fill.style.backgroundColor=COLORS[id];track.append(fill);
    }
    track.append(line);
    chart.append(h('div',{class:'ap-row'},tag(name,id),track,h('span',{class:'numeric'},displayAp50(value,target))));
  }
  return chart;
}
export function lineChart(rows,series,{cap=null,caption='Biểu đồ'}={}) {
  const width=635,height=225,left=45,right=15,top=14,bottom=32;
  const host=h('div',{class:'chart-wrap'});
  const chart=svg('svg',{viewBox:'0 0 '+width+' '+height,'aria-label':caption,role:'img',class:'line-chart'});
  const values=rows.flatMap(row=>series.map(s=>row[s.key])).filter(Number.isFinite);
  const max=cap||Math.max(1,Math.ceil(Math.max(0,...values)/4)*4);
  const x=i=>left+(width-left-right)*(rows.length<2?.5:i/(rows.length-1));
  const y=n=>height-bottom-n/max*(height-bottom-top);
  for(let n=0;n<=4;n++){
    const val=max*n/4,cy=y(val),labelNode=svg('text',{x:left-8,y:cy+4,'text-anchor':'end'});
    labelNode.textContent=cap===1?Math.round(val*100)+'%':String(Number(val.toFixed(1)));
    chart.append(svg('line',{x1:left,y1:cy,x2:width-right,y2:cy,class:'chart-grid'}),labelNode);
  }
  const step=Math.max(1,Math.ceil(rows.length/6));
  rows.forEach((row,i)=>{
    if(i%step!==0&&i!==rows.length-1)return;
    const text=svg('text',{x:x(i),y:height-8,'text-anchor':i===0?'start':i===rows.length-1?'end':'middle'});
    text.textContent=row.label;chart.append(text);
  });
  for(const {key,color} of series){
    const points=rows.map((row,i)=>Number.isFinite(row[key])?x(i)+','+y(row[key]):null);
    const segments=points.join(' ').split('  ').filter(Boolean);
    for(const segment of segments)chart.append(svg('polyline',{points:segment.trim(),fill:'none',stroke:color,'stroke-width':2.5,'stroke-linejoin':'round'}));
    rows.forEach((row,i)=>{
      if(!Number.isFinite(row[key]))return;
      const circle=svg('circle',{cx:x(i),cy:y(row[key]),r:rows.length>45?2:3,fill:color});
      const title=svg('title');title.textContent=row.label+' · '+(cap===1?percent(row[key]):number(row[key]));circle.append(title);chart.append(circle);
    });
  }
  host.append(chart,h('div',{class:'chart-legend'},series.map(item=>{
    const dot=h('span',{class:'class-dot'});dot.style.backgroundColor=item.color;
    return h('span',{},dot,item.label);
  })));
  return host;
}
