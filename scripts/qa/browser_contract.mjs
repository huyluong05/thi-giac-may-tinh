import assert from 'node:assert/strict';

// Observe the actual API calls without capturing image bytes, notes or credentials.
export const traceSource=String(function installTrace(){
  const requests=[],urls=new Set(),observers=new Set();
  const originalFetch=window.fetch.bind(window);
  window.fetch=(path,options={})=>{
    if(typeof path==='string'&&(/^\/api\/v1\//.test(path)||path==='/health')){
      const body=options.body;
      const fields=body instanceof FormData?[...body].map(([key,value])=>[key,value instanceof File?'binary':String(value)]):
        typeof body==='string'?Object.entries(JSON.parse(body)).map(([key,value])=>[key,value===null?'null':typeof value]):[];
      requests.push({path,method:options.method||'GET',fields});
    }
    return originalFetch(path,options);
  };
  const create=URL.createObjectURL.bind(URL),revoke=URL.revokeObjectURL.bind(URL);
  URL.createObjectURL=object=>{const url=create(object);urls.add(url);return url;};
  URL.revokeObjectURL=url=>{urls.delete(url);revoke(url);};
  const NativeObserver=window.ResizeObserver;
  window.ResizeObserver=class extends NativeObserver {
    observe(...args){super.observe(...args);observers.add(this);}
    disconnect(){super.disconnect();observers.delete(this);}
  };
  window.qaTrace={requests,resources:()=>({urls:urls.size,observers:observers.size})};
});

function resolve(schema,api){
  if(!schema?.$ref)return schema;
  return api.components.schemas[schema.$ref.split('/').at(-1)];
}
function matchPath(pattern,pathname){
  const slots=pattern.split('/'),values=pathname.split('/');
  if(slots.length!==values.length)return null;
  const params=new Map();
  for(let i=0;i<slots.length;i++){
    const match=/^\{(.+)\}$/.exec(slots[i]);
    if(match)params.set(match[1],decodeURIComponent(values[i]));
    else if(slots[i]!==values[i])return null;
  }
  return params;
}
function fitsTextValue(value,schema,api){
  schema=resolve(schema,api);
  if(schema.anyOf)return schema.anyOf.some(child=>fitsTextValue(value,child,api));
  if(schema.type==='array')return fitsTextValue(value,schema.items,api);
  if(schema.type==='null')return false;
  if(schema.format==='binary'||schema.contentMediaType==='application/octet-stream')return value==='binary';
  if(schema.enum&&!schema.enum.includes(value))return false;
  if(schema.type==='boolean')return value==='true'||value==='false';
  if(schema.type==='integer'||schema.type==='number'){
    if(!value.trim()||(schema.type==='integer'&&!/^-?\d+$/.test(value)))return false;
    const parsed=Number(value);
    return Number.isFinite(parsed)&&parsed>=(schema.minimum??-Infinity)&&parsed<=(schema.maximum??Infinity);
  }
  if(schema.format==='date'&&!/^\d{4}-\d{2}-\d{2}$/.test(value))return false;
  if(schema.pattern&&!new RegExp(schema.pattern).test(value))return false;
  return value.length>=(schema.minLength??0)&&value.length<=(schema.maxLength??Infinity);
}
export function assertContract(api,requests){
  const operations=new Set();
  for(const request of requests){
    const url=new URL(request.path,'http://localhost');
    const method=request.method.toLowerCase();
    const operation=Object.entries(api.paths).map(([path,methods])=>({path,rule:methods[method],params:matchPath(path,url.pathname)}))
      .find(row=>row.rule&&row.params);
    assert.ok(operation,'Undocumented request '+method+' '+url.pathname);
    const {path,rule,params}=operation;
    operations.add(method.toUpperCase()+' '+path);
    for(const spec of rule.parameters||[]){
      const input=spec.in==='query'?url.searchParams.get(spec.name):params.get(spec.name);
      if(input===null||input===undefined){assert.ok(!spec.required,'Missing '+spec.name+' for '+path);continue;}
      assert.ok(fitsTextValue(input,spec.schema,api),'Invalid '+spec.name+' for '+path);
    }
    for(const name of url.searchParams.keys())assert.ok(rule.parameters.some(spec=>spec.in==='query'&&spec.name===name),'Unexpected query '+name);
    if(!rule.requestBody){assert.equal(request.fields.length,0);continue;}
    const multipart=rule.requestBody.content['multipart/form-data'];
    const schema=resolve((multipart||rule.requestBody.content['application/json']).schema,api);
    for(const required of schema.required||[])assert.ok(request.fields.some(([key])=>key===required),'Missing field '+required+' for '+path);
    for(const [key,value] of request.fields){
      const field=resolve(schema.properties[key],api);
      assert.ok(field,'Unexpected body field '+key+' for '+path);
      if(!multipart){
        const types=(field.anyOf||[field]).map(candidate=>candidate.type==='integer'?'number':candidate.type);
        assert.ok(types.includes(value),'Wrong JSON value type for '+key);
      }else assert.ok(fitsTextValue(value,field,api),'Invalid multipart '+key+' for '+path);
    }
  }
  for(const name of ['performance','dataset','training']){
    const schema=api.paths['/api/v1/workspace/'+name].get.responses['200'].content['application/json'].schema;
    assert.ok(schema.$ref,'Missing response schema '+name);
  }
  return [...operations].sort();
}
