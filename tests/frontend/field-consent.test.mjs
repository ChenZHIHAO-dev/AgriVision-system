import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import {transform} from 'esbuild'
import {ref} from 'vue'
const page=await readFile('apps/client/src/pages/index/index.vue','utf8')
const source=page.slice(page.indexOf('async function collectionConsent('),page.indexOf('async function startCase('))
const {code}=await transform(source,{loader:'ts'})
function harness(){
 const calls=[],mode=ref('live'),user=ref({id:'synthetic-user'}),meta=ref({field_trial:{enabled:true,authorized:true,retention_consent_version:'field-trial-retention-v1'}})
 const run=new Function('mode','user','meta','uni','showToast',code+';return collectionConsent')(mode,user,meta,{showModal:value=>calls.push(value)},()=>{})
 return {run,calls,mode,user,meta}
}
test('every photo requires a new explicit retention decision; cancel or identity change yields no upload form',async()=>{
 const h=harness(),pending=h.run()
 assert.equal(h.calls.length,1);assert.match(h.calls[0].content,/原图|原始/);assert.match(h.calls[0].content,/预测|纠错/);assert.match(h.calls[0].content,/不是外部视觉/)
 h.calls[0].success({confirm:false});assert.equal(await pending,null)
 const second=h.run();h.calls[1].success({confirm:true});assert.deepEqual(await second,{retention_consent:'field-trial-retention-v1'})
 const third=h.run();h.user.value={id:'other'};h.calls[2].success({confirm:true});assert.equal(await third,null)
 h.meta.value.field_trial.authorized=false;assert.equal(await h.run(),null);assert.equal(h.calls.length,3)
})
