import {getLlama,LlamaText,SpecialTokensText} from 'node-llama-cpp';
import {readFileSync,writeFileSync,appendFileSync} from 'node:fs';
const [weights,itemsFile,goldFile,out] = process.argv.slice(2);
const read=name=>readFileSync(name,'utf8').trim().split('\n').map(JSON.parse);
const rows=read(itemsFile), oracle=new Map(read(goldFile).map(x=>[x.id,x]));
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
for(const r of rows){
 const language=r.lang==='tok'?'Toki Pona':'English';
 const q='Question: '+r.question;
 const rank=await binary('Read the '+language+' question. Choose the sentence which more directly gives factual support for answering the question. Even if neither fully answers, choose the more relevant sentence. Output A or B only.',q,r.lines);
 if(rank.choice===null)throw Error('Unexpected evidence tie: '+r.id);
 const selected=r.lines[rank.choice];
 const gate=await binary('Read the '+language+' question and the single sentence. Does the sentence by itself state the answer to the question? A wish, a past fact, or a fact attributed to a different speaker does not answer a question about who actually has something now or what another speaker said. Output A or B only.',q+'\nSentence: '+selected,['Yes, it states the answer','No, it does not state the answer']);
 const answer=line=>binary('Answer this '+language+' question using the given sentence. Choose only A or B. Give the option that the sentence supports. If choosing is unavoidable, select the better-supported option.',q+'\nSentence: '+line,r.choices);
 const chosen=await answer(selected), expected=oracle.get(r.id);
 if(!expected)throw Error('Absent oracle row');
 const supplied=expected.evidence===null?null:expected.evidence===rank.choice?chosen:await answer(r.lines[expected.evidence]);
 appendFileSync(out,JSON.stringify({id:r.id,rank,gate,chosen,supplied})+'\n');
}
console.log('Completed '+rows.length+' evidence and answer probes.');
await ctx.dispose();await model.dispose();await llama.dispose();
