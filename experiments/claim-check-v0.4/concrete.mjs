import {getLlama,LlamaText,SpecialTokensText} from 'node-llama-cpp';
import {readFileSync,writeFileSync,appendFileSync} from 'node:fs';
const [weights,itemsFile,priorFile,out] = process.argv.slice(2);
const read=name=>readFileSync(name,'utf8').trim().split('\n').map(JSON.parse);
const rows=read(itemsFile), prior=new Map(read(priorFile).map(x=>[x.id,x]));
const llama=await getLlama({gpu:false});
const model=await llama.loadModel({modelPath:weights,gpuLayers:0});
const ctx=await model.createContext({contextSize:640,threads:6});
const seq=ctx.getSequence(), [_A,_B]=['A','B'].map(x=>{const z=model.tokenize(x);if(z.length!==1)throw Error('Need single letter tokens');return z[0]});
const labelTokens=[_A,_B];

async function logitDelta(system,text,options){
 const user=text+'\nA. '+options[0]+'\nB. '+options[1]+'\n/no_think';
 const p=new LlamaText(new SpecialTokensText('<|im_start|>system\n'),system,new SpecialTokensText('<|im_end|>\n<|im_start|>user\n'),user,new SpecialTokensText('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'));
 const ids=p.tokenize(model.tokenizer),last=ids.pop();
 await seq.clearHistory();
 const all=await seq.controlledEvaluate([...ids,[last,{generateNext:{logits:{filter:{tokens:labelTokens}}}}]]);
 const logits=all.at(-1).next.logits;
 const a=logits.get(_A),b=logits.get(_B);
 if(!Number.isFinite(a)||!Number.isFinite(b))throw Error('Invalid score');
 return a-b;
}
async function binary(system,text,options){
 const d1=await logitDelta(system,text,options),d2=await logitDelta(system,text,[...options].reverse());
 const margin=(d1-d2)/2;
 return {margins:[d1,d2],choice:margin>0?0:margin<0?1:null};
}
writeFileSync(out,'');
for (const r of rows) {
 const old=prior.get(r.id);
 if (!old || ![0,1].includes(old.rank.choice)) throw Error('Invalid prior rank '+r.id);
 const language=r.lang==='tok'?'Toki Pona':'English';
 const sys='Read the '+language+' question and one sentence. Identify the exact missing value in the question (person or location). Match the event and object, and match the speaker and time when requested. Look for an explicit positive statement of that value in the sentence. A negated statement, a wish, or a search does not establish a positive fact. If any required part is missing, choose No. Output A or B only.';
 const result=await binary(sys,'Question: '+r.question+'\nSentence: '+r.lines[old.rank.choice],['Yes, it states the answer','No, it does not state the answer']);
 appendFileSync(out,JSON.stringify({id:r.id,...result})+'\n');
}
console.log('Completed '+rows.length+' concrete matching gate probes.');
await ctx.dispose(); await model.dispose(); await llama.dispose();
