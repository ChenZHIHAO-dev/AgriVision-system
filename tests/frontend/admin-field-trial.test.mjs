import {test} from 'node:test'
import assert from 'node:assert/strict'
import {build} from 'esbuild'
const compiled=await build({entryPoints:['apps/client/src/lib/adminFieldTrial.ts'],bundle:true,write:false,platform:'node',format:'cjs'})
const module={exports:{}};new Function('module','exports',compiled.outputFiles[0].text)(module,module.exports)
const {adminTrialCrops,adminLeafApplies,latestImagePrediction,lowConfidenceReference}=module.exports
const scope='authenticated-admin-field-trial'
const expert={crop:'cucumber',name:'黄瓜',version:'synthetic-expert',organ:'leaf',declaration_source:'admin_declaration',model_organ_verified:false}
const meta=()=>({admin_field_trial:{schema_version:1,scope,enabled:true,authorized:true,leaf_declaration_allowed:true,crops:[{...expert}]}})
const user={id:'synthetic-admin',role:'admin'}
const route={crop_id:'cucumber',organ:'unknown',organ_status:'unavailable',organ_source:'unavailable',stop_reason:'organ_not_model_certified'}
const evidence=()=>({image_id:'one',status:'needs_leaf_photo',quality_issues:[],routing:{...route}})
const prediction=()=>({image_id:'one',request_id:'1'.repeat(32),crop:'cucumber',title:'synthetic',created_at:'synthetic',status:'uncertain',expert_called:true,rejection_reason:'low_confidence',reference_only:true,disease_id:null,experimental:true,field_verified:false,validation_scope:scope,model_version:expert.version,candidates:[{id:'a',name:'A',score:.45},{id:'b',name:'B',score:.35},{id:'c',name:'C',score:.2}]})
const record=()=>({images:[{id:'one',quality:{issues:[]}},{id:'two',quality:{issues:[]}}],versions:[prediction()]})

test('admin capability requires all explicit gates and never readiness or owner privileges',()=>{
 assert.deepEqual(adminTrialCrops(meta(),user,'live',false),[expert])
 for(const [u,mode,legacy] of [[null,'live',false],[{...user,id:''},'live',false],[{...user,role:'member'},'live',false],[{...user,role:'tester'},'live',false],[user,'preview',false],[user,'live',true]])
  assert.deepEqual(adminTrialCrops(meta(),u,mode,legacy),[])
 for(const [key,value] of [['schema_version',2],['scope','owner-local-manual-leaf-trial'],['enabled',false],['authorized',false],['leaf_declaration_allowed',false],['crops',[]]]){
  const m=meta();m.admin_field_trial[key]=value;assert.deepEqual(adminTrialCrops(m,user,'live',false),[])
 }
 assert.deepEqual(adminTrialCrops({models:[{crop:'cucumber',ready:true}],owner_local_trial:{manual_leaf_trial:true,crops:[expert]}},user,'live',false),[])
 for(const change of [{organ:'whole_plant'},{model_organ_verified:true},{declaration_source:'model'},{version:''}]){
  const m=meta();Object.assign(m.admin_field_trial.crops[0],change);assert.deepEqual(adminTrialCrops(m,user,'live',false),[])
 }
 const duplicate=meta();duplicate.admin_field_trial.crops.push({...expert});assert.deepEqual(adminTrialCrops(duplicate,user,'live',false),[])
})

test('declaration cannot bypass quality, explicit nonleaf, unknown/OOD or unavailable models',()=>{
 assert.equal(adminLeafApplies(evidence()),true)
 const choosing=evidence();choosing.status='needs_crop_confirmation';choosing.routing.stop_reason='crop_not_confirmed';choosing.rejection_reason='crop_uncertain';assert.equal(adminLeafApplies(choosing),true)
 for(const reason of ['crop_ood','crop_rejection_label','crop_model_unavailable','organ_not_leaf','expert_not_permitted']){
  const p=evidence();p.routing.stop_reason=reason;assert.equal(adminLeafApplies(p),false)
 }
 const bad=evidence();bad.quality_issues=['blur'];assert.equal(adminLeafApplies(bad),false)
 const nonleaf=evidence();Object.assign(nonleaf.routing,{organ:'whole_plant',organ_source:'model',organ_status:'recognized'});assert.equal(adminLeafApplies(nonleaf),false)
 assert.equal(adminLeafApplies(null),false)
})

test('low-score Top3 belongs to latest image request and exact authorized expert, never an aggregate',()=>{
 const r=record(),before=structuredClone(r);r.versions.push({...prediction(),image_id:'two',request_id:'2'.repeat(32),candidates:[{id:'other',name:'Other',score:.9}]})
 const selected=lowConfidenceReference(r,'one',[expert]);assert.deepEqual(selected.candidates,before.versions[0].candidates)
 assert.equal(selected.request_id,'1'.repeat(32));assert.equal(latestImagePrediction(r,'two').request_id,'2'.repeat(32))
 r.versions.push({...prediction(),request_id:'3'.repeat(32),status:'needs_leaf_photo',reference_only:false,candidates:[]})
 assert.equal(lowConfidenceReference(r,'one',[expert]),null)
 for(const change of [{expert_called:false},{rejection_reason:'ood'},{reference_only:false},{field_verified:true},{disease_id:'a'},{model_version:'different'},{request_id:undefined},{ood:{status:'calibrated',rejected:true}},{routing:{stop_reason:'crop_ood'}},{candidates:[{score:NaN}]}]){
  const x=record();Object.assign(x.versions[0],change);assert.equal(lowConfidenceReference(x,'one',[expert]),null)
 }
 const bad=record();bad.images[0].quality.issues=['blur'];assert.equal(lowConfidenceReference(bad,'one',[expert]),null)
 assert.equal(lowConfidenceReference(record(),'one',[]),null)
})
