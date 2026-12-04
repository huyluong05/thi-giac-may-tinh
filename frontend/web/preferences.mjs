const key='asset-studio.preferences.v1';
export const defaults={theme:'system',collapsed:false,density:'comfortable',confidence:.25,iou:.5,detail:false,
  deduplicate:false,labels:true,scores:true,lineWidth:2,listMode:'grid',zoom:1};
function sanitized(source){
  const result={...defaults};
  if(!source||typeof source!=='object')return result;
  for(const k of ['collapsed','detail','deduplicate','labels','scores'])if(typeof source[k]==='boolean')result[k]=source[k];
  for(const k of ['confidence','iou'])if(Number.isFinite(source[k])&&source[k]>=0&&source[k]<=1)result[k]=source[k];
  if(Number.isInteger(source.lineWidth)&&source.lineWidth>=1&&source.lineWidth<=6)result.lineWidth=source.lineWidth;
  if([1,1.25,1.5,2].includes(source.zoom))result.zoom=source.zoom;
  if(['light','dark','system'].includes(source.theme))result.theme=source.theme;
  if(['comfortable','compact'].includes(source.density))result.density=source.density;
  if(['grid','list'].includes(source.listMode))result.listMode=source.listMode;
  return result;
}
export function loadPreferences(){
  try{return sanitized(JSON.parse(localStorage.getItem(key)));}catch{return {...defaults};}
}
export function savePreferences(next){
  const settings=sanitized(next);
  try{localStorage.setItem(key,JSON.stringify(settings));}catch{}
  return settings;
}
