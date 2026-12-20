import {env,Florence2ForConditionalGeneration,AutoProcessor,RawImage} from './transformers.min.js'
env.allowLocalModels=false
env.backends.onnx.wasm.numThreads=1
env.backends.onnx.wasm.wasmPaths=new URL('./',import.meta.url).href
const revisions={'base-ft':'e88a44eaf3791a35eae0c5a47b3dbcd36e67eb6f','large-ft':'04ace74913c28d7ec94af32cee5c111a10126b6f','base':'d59e079711c57174f29265539fb4cc9f0f335916'}
let processor,model
self.onmessage=async({data:{key,url,questions}})=>{
 try{
  if(key){
   const id='onnx-community/Florence-2-'+key
   const revision=revisions[key]
   if(!revision)throw Error('unknown model')
   const loaded={}
   let last=0
   const progress_callback=e=>{
    if(e.status!=='progress')return
    loaded[e.file]=e.loaded
    if(Date.now()-last>500){
     last=Date.now()
     postMessage({status:'已读取 '+Math.round(Object.values(loaded).reduce((a,b)=>a+b,0)/1e6)+' MB'})
    }
   }
   processor=await AutoProcessor.from_pretrained(id,{revision})
   model=await Florence2ForConditionalGeneration.from_pretrained(id,{revision,dtype:'q8',device:'wasm',progress_callback})
   postMessage({ready:true})
   return
  }
  const image=await RawImage.read(url)
  const points=[],times=[]
  const encode=model.encode_image
  let features
  model.encode_image=async args=>features??=await encode.call(model,args)
  try{
  for(const [i,q] of questions.entries()){
   postMessage({status:'正在定位第 '+(i+1)+' / '+questions.length+' 个元素'})
   const t=performance.now()
   const task='<OPEN_VOCABULARY_DETECTION>'
   const text=q.replace(/^(?:click(?: on)?|select|go to|navigate to|open|tap|find|view) (?:the )?/i,'').trim()
   const inputs=await processor(image,processor.construct_prompts(task+(text||q)))
   const ids=await model.generate({...inputs,max_new_tokens:32,do_sample:false,num_beams:1})
   const answer=processor.batch_decode(ids,{skip_special_tokens:false})[0]
   // Decode only the first predicted region, without consulting the reference.
   const region=answer.match(/<poly>((?:<loc_\d+>){6,})|((?:<loc_\d+>){4})/)
   const coords=Array.from((region?.[1]||region?.[2]||'').matchAll(/<loc_(\d+)>/g),m=>Number(m[1]))
   const xs=coords.filter((_,i)=>i%2===0),ys=coords.filter((_,i)=>i%2===1)
   const x=Math.min(...xs),y=Math.min(...ys),r=Math.max(...xs),b=Math.max(...ys)
   points.push(coords.length%2===0&&x<r&&y<b&&r<1000&&b<1000?[Math.floor((x+r+1)*image.width/2000),Math.floor((y+b+1)*image.height/2000)]:null)
   times.push(Math.round(performance.now()-t))
  }
  }finally{model.encode_image=encode;features=null}
  postMessage({points,times})
 }catch(e){postMessage({error:String(e.message||e).slice(0,220)})}
}
