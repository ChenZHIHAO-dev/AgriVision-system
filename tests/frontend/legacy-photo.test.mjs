import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import {build} from 'esbuild'
const result=await build({entryPoints:['apps/client/src/lib/legacyPhoto.ts'],bundle:true,write:false,platform:'node',format:'cjs'})
const mod={exports:{}};new Function('module','exports',result.outputFiles[0].text)(mod,mod.exports)
const {createLegacyPhotoUpload,usesLegacyPhotoContract,LEGACY_API_CONTRACT}=mod.exports
function harness(){
 let context='user-one:case-one:photo-one',busy=false
 const choices=[],requests=[],errors=[],conversations=[]
 const flow=createLegacyPhotoUpload({context:()=>context,allowed:c=>['wheat','cucumber'].includes(c),
 choose:(path,bound)=>new Promise(resolve=>choices.push({path,bound,resolve})),
 upload:(route,path,form)=>new Promise((resolve,reject)=>requests.push({route,path,form,resolve,reject})),
 createConversation:crop=>new Promise((resolve,reject)=>conversations.push({crop,resolve,reject})),
 busy:v=>{busy=v},error:e=>errors.push(e)})
 return {flow,choices,requests,errors,conversations,get busy(){return busy},change(value){context=value;flow.invalidate()}}
}
const tick=async()=>{await Promise.resolve();await Promise.resolve()}
test('legacy behavior is enabled by exact explicit contract, never by absence or an error',()=>{
 assert.equal(usesLegacyPhotoContract(LEGACY_API_CONTRACT),true)
 for(const v of [undefined,'','legacy','beta9',404,422])assert.equal(usesLegacyPhotoContract(v),false)
})
test('new, supplement and crop-less chat each wait locally and submit one explicit crop only',async()=>{
 for(const [route,bound,form] of [['/api/cases',null,{}],['/api/cases/one/images','wheat',{}],['/api/cases/chat/images',null,{stage:'不清楚'}]]){
  const h=harness(),pending=h.flow.run({path:'local-photo',route,bound,form})
  assert.equal(h.requests.length,0);assert.equal(h.busy,false)
  h.choices[0].resolve('wheat');await tick()
  assert.equal(h.requests.length,1);assert.deepEqual(h.requests[0].form,{...form,crop:'wheat'});assert.equal(h.requests[0].route,route)
  h.requests[0].resolve({id:'one'});assert.equal((await pending).record.id,'one');assert.equal(h.busy,false)
 }
})
test('cancel sends no request and a bound crop is never silently changed',async()=>{
 const h=harness(),cancel=h.flow.run({path:'photo',route:'/api/cases',bound:null})
 h.choices[0].resolve(null);assert.equal(await cancel,null);assert.equal(h.requests.length,0)
 const change=h.flow.run({path:'photo',route:'/api/cases/one/images',bound:'wheat'})
 h.choices[1].resolve('cucumber');assert.equal(await change,null);assert.equal(h.requests.length,0);assert.equal(h.errors.length,1)
})
test('late success/error cannot cross user/case/photo context or release a newer request lock',async()=>{
 for(const failure of [false,true]){
  const h=harness(),first=h.flow.run({path:'old',route:'/api/cases',bound:null})
  h.choices[0].resolve('wheat');await tick();assert.equal(h.busy,true)
  h.change('user-two:case-two:photo-two');assert.equal(h.busy,false)
  const second=h.flow.run({path:'new',route:'/api/cases/two/images',bound:'cucumber'})
  h.choices[1].resolve('cucumber');await tick();assert.equal(h.busy,true)
  failure?h.requests[0].reject(new Error('late')):h.requests[0].resolve({id:'old'})
  assert.equal(await first,null);assert.equal(h.busy,true);assert.equal(h.errors.length,0)
  h.requests[1].resolve({id:'new'});assert.equal((await second).record.id,'new');assert.equal(h.busy,false)
 }
})
test('401/409/422 are preserved without retries or deleting records',async()=>{
 for(const status of [401,409,422]){
  const h=harness(),pending=h.flow.run({path:'photo',route:'/api/cases',bound:null})
  h.choices[0].resolve('wheat');await tick();const error={status,message:'actual conflict'}
  h.requests[0].reject(error);assert.equal(await pending,null);assert.deepEqual(h.errors,[error]);assert.equal(h.requests.length,1)
 }
})
test('a new photo conversation is created only after choice, then receives one image without seeding a diagnosis case',async()=>{
 const h=harness(),pending=h.flow.run({path:'photo',route:'/api/cases',bound:null,newConversation:true,form:{variety:'synthetic'}})
 assert.equal(h.conversations.length,0);h.choices[0].resolve('wheat');await tick()
 assert.equal(h.conversations.length,1);assert.equal(h.requests.length,0)
 h.conversations[0].resolve({id:'chat-one'});await tick()
 assert.equal(h.requests[0].route,'/api/cases/chat-one/images')
 assert.deepEqual(h.requests[0].form,{variety:'synthetic',crop:'wheat'})
 h.requests[0].resolve({id:'chat-one'});assert.equal((await pending).record.id,'chat-one')
 const cancel=h.flow.run({path:'other',route:'/api/cases',bound:null,newConversation:true})
 h.choices[1].resolve(null);assert.equal(await cancel,null);assert.equal(h.conversations.length,1)
})
test('a late conversation creation cannot upload into another case',async()=>{
 const h=harness(),pending=h.flow.run({path:'photo',route:'/api/cases',bound:null,newConversation:true})
 h.choices[0].resolve('wheat');await tick();h.change('other-user:other-case')
 h.conversations[0].resolve({id:'old-chat'});assert.equal(await pending,null)
 assert.equal(h.requests.length,0);assert.equal(h.busy,false)
})
test('page routes only explicit legacy mode through local choice and hides unsupported result actions',async()=>{
 const page=await readFile('apps/client/src/pages/index/index.vue','utf8')
 assert.match(page,/if \(legacyProtocol.value\) \{ await sendLegacyPhoto\(selected.path, 'new'\); return \}/)
 assert.match(page,/sendLegacyPhoto\(path, 'supplement'\)/);assert.match(page,/sendLegacyPhoto\(chatPhoto.value, 'chat'\)/)
 assert.match(page,/:legacy-api="legacyProtocol"/)
 assert.match(page,/!legacyProtocol && dataMode\(\) === 'live'/)
})
