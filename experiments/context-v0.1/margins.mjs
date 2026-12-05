import {getLlama,LlamaText,SpecialTokensText} from 'node-llama-cpp';
import {readFileSync,appendFileSync,writeFileSync} from 'node:fs';
const [weights,itemsFile,out]=process.argv.slice(2);
const rows=readFileSync(itemsFile,'utf8').trim().split('\n').map(JSON.parse);
const llama=await getLlama({gpu:false});
const model=await llama.loadModel({modelPath:weights,gpuLayers:0});
const ctx=await model.createContext({contextSize:512,threads:6});
const seq=ctx.getSequence(), [[tokA],[tokB]]= ['A','B'].map(x=>model.tokenize(x));
if(tokA===tokB||tokA==null||tokB==null)throw Error('A and B tokens are not distinct');
const system='Read the given Toki Pona context and answer the multiple-choice question. Choose exactly A or B. If there is insufficient information, guess. Do not translate or explain.';
function prompt(r,flip){
  const user='Context:\n'+r.context+'\n\nQuestion: '+r.question+'\nA. '+(flip?r.B:r.A)+'\nB. '+(flip?r.A:r.B)+'\n/no_think';
  return new LlamaText(new SpecialTokensText('<|im_start|>system\n'),system,new SpecialTokensText('<|im_end|>\n<|im_start|>user\n'),user,new SpecialTokensText('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'));
}
async function compare(r,flip){
  const ids=prompt(r,flip).tokenize(model.tokenizer);
  const last=ids.pop();
  await seq.clearHistory();
  const result=await seq.controlledEvaluate([...ids,[last,{generateNext:{logits:{filter:{tokens:[tokA,tokB]}}}}]]);
  const scores=result[result.length-1].next.logits;
  const A=scores.get(tokA),B=scores.get(tokB);
  if(!Number.isFinite(A)||!Number.isFinite(B))throw Error('Unable to read scores');
  return A-B;
}
writeFileSync(out,'id,original_a_minus_b,swapped_a_minus_b,order_corrected_margin,answer\n');
for(const r of rows){
  const x=await compare(r,false),y=await compare(r,true),margin=(x-y)/2;
  appendFileSync(out,[r.id,x,y,margin,margin>0?'A':margin<0?'B':''].join(',')+'\n');
}
console.log('Saved both A/B token margins for each item.');
await ctx.dispose();await model.dispose();await llama.dispose();
