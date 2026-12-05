import {getLlama,LlamaCompletion,LlamaText,SpecialTokensText} from 'node-llama-cpp';
import {readFileSync,writeFileSync,appendFileSync,mkdirSync} from 'node:fs';
import {resolve,join} from 'node:path';

const [weights, itemsFile, outPath] = process.argv.slice(2);
const items=readFileSync(itemsFile,'utf8').trim().split('\n').map(JSON.parse);
mkdirSync(outPath,{recursive:true});
const llama=await getLlama({gpu:false});
const model=await llama.loadModel({modelPath:weights,gpuLayers:0});
const ctx=await model.createContext({contextSize:512,threads:6});
const sequence=ctx.getSequence();
const comp=new LlamaCompletion({contextSequence:sequence});
const grammar=await llama.createGrammar({grammar:'root ::= "A" | "B"'});
let hits=0;
for (const mode of (process.env.JAN_MODES || 'full,none,flipped_choices').split(',')){
  const path=join(outPath,mode+'.csv'); const raw=join(outPath,mode+'.jsonl');
  writeFileSync(path,'id,answer\n');writeFileSync(raw,'');
  for(const r of items){
    const [a,b]=mode==='flipped_choices'?[r.B,r.A]:[r.A,r.B];
    const en='Read the given '+(process.env.JAN_LANG||'Toki Pona')+' context and answer the multiple-choice question. Choose exactly A or B. If there is insufficient information, guess. Do not translate or explain.';
    const user='Context:\n'+(mode==='none'?'(none)':r.context)+'\n\nQuestion: '+r.question+'\nA. '+a+'\nB. '+b+'\n/no_think';
    const prompt=new LlamaText(new SpecialTokensText('<|im_start|>system\n'),en,new SpecialTokensText('<|im_end|>\n<|im_start|>user\n'),user,new SpecialTokensText('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'));
    await sequence.clearHistory();
    const str=await comp.generateCompletion(prompt,{temperature:0,maxTokens:4,grammar,repeatPenalty:false});
    const rawChoice=str.trim();
    if(!/^[AB]$/.test(rawChoice)) throw Error('Unexpected grammar output: '+JSON.stringify(str));
    const answer=mode==='flipped_choices'?({A:'B',B:'A'})[rawChoice]:rawChoice;
    appendFileSync(path,r.id+','+answer+'\n');
    appendFileSync(raw,JSON.stringify({id:r.id,displayed_choice:rawChoice,original_choice:answer})+'\n');
  }
  console.log(mode+': '+items.length+' predictions.');
}
await ctx.dispose();
await model.dispose();
await llama.dispose();
