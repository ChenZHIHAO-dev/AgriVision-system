import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { build, transform } from 'esbuild'
import { ref } from 'vue'
const navigation = await build({stdin:{contents:"export * from './apps/client/src/lib/navigation.ts'",resolveDir:process.cwd()},bundle:true,write:false,platform:'node',format:'cjs'})
const module={exports:{}}
new Function('module','exports',navigation.outputFiles[0].text)(module,module.exports)
const { showChat,popView }=module.exports
const page=await readFile('apps/client/src/pages/index/index.vue','utf8')
const block=page.slice(page.indexOf('function openChat()'),page.indexOf('async function startConsultation('))
const {code}=await transform(`function setup(state){const {current,user,viewPath,requestConsultationLogin,scrollChat}=state;${block};return {openChat,consultFromResult}}`,{loader:'ts'})
const setup=new Function('showChat','popView',code+';return setup')(showChat,popView)
for(const [kind,layers,after,back] of [
 ['history',['chat','inspector'],['chat'],[]],
 ['direct',['result'],['result','chat'],['result']],
]) test(`result consult ${kind} preserves case, draft and return stack without sending`,()=>{
 const record={id:'synthetic-case',draft:'未发送的草稿'}
 let scrolled=0;const logins=[]
 const state={current:ref(record),user:ref({role:'member'}),viewPath:ref({page:'identify',caseId:record.id,layers}),requestConsultationLogin:(...a)=>logins.push(a),scrollChat:()=>scrolled++}
 setup(state).consultFromResult()
 assert.deepEqual(state.viewPath.value.layers,after)
 assert.equal(state.viewPath.value.caseId,record.id)
 assert.equal(state.current.value.draft,'未发送的草稿')
 assert.deepEqual(popView(state.viewPath.value).layers,back)
 assert.equal(scrolled,1);assert.deepEqual(logins,[])
})
test('result consult keeps login gate; unrelated openChat still leaves existing inspector unchanged',()=>{
 const state={current:ref({id:'synthetic-case',draft:'保留'}),user:ref(null),viewPath:ref({page:'history',caseId:'synthetic-case',layers:['chat','inspector']}),requestConsultationLogin:(...a)=>calls.push(a),scrollChat:()=>assert.fail('guest must not enter')}
 const calls=[];setup(state).consultFromResult();assert.equal(calls.length,1);assert.equal(calls[0][0],'continue');assert.equal(state.current.value.draft,'保留');assert.deepEqual(state.viewPath.value.layers,['chat'])
 state.user.value={role:'member'};state.viewPath.value.layers=['chat','inspector'];setup({...state,scrollChat:()=>{}}).openChat();assert.deepEqual(state.viewPath.value.layers,['chat','inspector'])
})
