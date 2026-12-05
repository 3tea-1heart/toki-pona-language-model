import {getLlama,LlamaText,SpecialTokensText} from 'node-llama-cpp';
import {readFileSync,appendFileSync,writeFileSync} from 'node:fs';
const [weights,itemsFile,out]=process.argv.slice(2);
const rows=readFileSync(itemsFile,'utf8').trim().split('\n').map(JSON.parse);
const llama=await getLlama({gpu:false});
const model=await llama.loadModel({modelPath:weights,gpuLayers:0});
const ctx=await model.createContext({contextSize:512,threads:6});
const seq=ctx.getSequence();
const labels=['A','B','U'];
const labelTokens=labels.map(l=>{const t=model.tokenize(l);if(t.length!==1)throw Error('Label not a single token');return t[0]});
const system='Read the given Toki Pona context. Answer the question using only facts reported in that context. Choose exactly A, B, or U. Choose U when the context does not determine either A or B. Do not translate or explain.';
async function raw(r,mode){
 const flipped=mode==='swap', a=flipped?r.B:r.A,b=flipped?r.A:r.B;
 const user='Context:\n'+(mode==='none'?'(none)':r.context)+'\n\nQuestion: '+r.question+'\nA. '+a+'\nB. '+b+'\nU. Cannot determine.\n/no_think';
 const p=new LlamaText(new SpecialTokensText('<|im_start|>system\n'),system,new SpecialTokensText('<|im_end|>\n<|im_start|>user\n'),user,new SpecialTokensText('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'));
 const tokens=p.tokenize(model.tokenizer),last=tokens.pop();
 await seq.clearHistory();
 const all=await seq.controlledEvaluate([...tokens,[last,{generateNext:{logits:{filter:{tokens:labelTokens}}}}]]);
 const scores=all.at(-1).next.logits, values=labelTokens.map(t=>scores.get(t));
 if(!values.every(Number.isFinite))throw Error('Nonfinite score '+r.id);
 return values;
}
writeFileSync(out,'');
for(const r of rows){
 const full=await raw(r,'full'),swap=await raw(r,'swap'),none=await raw(r,'none');
 const aligned=[(full[0]+swap[1])/2,(full[1]+swap[0])/2,(full[2]+swap[2])/2];
 const pick=x=>labels[x.indexOf(Math.max(...x))];
 appendFileSync(out,JSON.stringify({id:r.id,full,swap,none,raw:pick(full),corrected:pick(aligned),no_context:pick(none)})+'\n');
}
await ctx.dispose();await model.dispose();await llama.dispose();
