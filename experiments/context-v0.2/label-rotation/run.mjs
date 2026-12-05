import {getLlama,LlamaText,SpecialTokensText} from 'node-llama-cpp';
import {readFileSync,writeFileSync,appendFileSync} from 'node:fs';

const [weights, itemsFile, out] = process.argv.slice(2);
const rows=readFileSync(itemsFile,'utf8').trim().split('\n').map(JSON.parse);
const labels=['A','B','C'];
const orders=['ABU','AUB','BAU','BUA','UAB','UBA'];
const llama=await getLlama({gpu:false});
const model=await llama.loadModel({modelPath:weights,gpuLayers:0});
const ctx=await model.createContext({contextSize:512,threads:Number(process.env.JAN_THREADS||6)});
const seq=ctx.getSequence();
const labelTokens=labels.map(label=>{
 const t=model.tokenize(label);
 if(t.length!==1)throw Error('Label must be one token');
 return t[0];
});
const system='Read the '+(process.env.JAN_LANGUAGE||'Toki Pona')+' context. Choose the option supported by that context. Choose the option “Cannot determine” if the context does not establish either answer. Return only the letter of your choice (A, B, or C).';
const noContextCache=new Map();
async function run(r,order,present){
 const option={A:r.A,B:r.B,U:'Cannot determine'};
 const menu=[...order].map((key,i)=>labels[i]+'. '+option[key]).join('\n');
 const text='Context:\n'+(present?r.context:'(none)')+'\n\nQuestion: '+r.question+'\n'+menu+'\n/no_think';
 if(!present&&noContextCache.has(text))return noContextCache.get(text);
 const p=new LlamaText(new SpecialTokensText('<|im_start|>system\n'),system,new SpecialTokensText('<|im_end|>\n<|im_start|>user\n'),text,new SpecialTokensText('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'));
 const tokens=p.tokenize(model.tokenizer),last=tokens.pop();
 await seq.clearHistory();
 const evaluated=await seq.controlledEvaluate([...tokens,[last,{generateNext:{logits:{filter:{tokens:labelTokens}}}}]]);
 const raw=evaluated.at(-1).next.logits, d=labelTokens.map(t=>raw.get(t));
 if(!d.every(Number.isFinite))throw Error('Nonfinite score '+r.id);
 if(!present)noContextCache.set(text,d);
 return d;
}
writeFileSync(out,'');
for(const r of rows){
 const runs=[];
 for(const order of orders){
    const full=await run(r,order,true), none=await run(r,order,false);
    runs.push([order,full,none]);
 }
 appendFileSync(out,JSON.stringify({id:r.id,runs})+'\n');
}
console.log(JSON.stringify({items:rows.length,full:rows.length*orders.length,noContextDistinct:noContextCache.size}));
await ctx.dispose();await model.dispose();await llama.dispose();
