// Re-score already saved native jan lili runs using only Node.js.
const fs = require("node:fs");
function analyze(cases, probe, shortcutItem) {
  if (cases.length !== 64 || probe.rows.length !== 64) throw Error("Expected 64 rows");
  const outs = probe.rows.map(r => r.text.trim());
  const ok = cases.map((r,i) => r.answer === outs[i]);
  if (ok.filter(Boolean).length !== probe.correct || ok.some((x,i)=>x!==probe.rows[i].correct)) throw Error("Row mismatch");
  const different = cases.map((r,i)=>[r,i]).filter(([r]) => r.events[0][2]!==r.events[1][2]);
  if (different.length!==32) throw Error("Unexpected owner balance");
  const rule = r => {
    const [a,b]=r.events.map(e=>e[2]);
    const pick = a===b ? a : r.item===shortcutItem ? r.speaker : r.people.find(p=>p!==r.speaker);
    return "jan " + pick + ".";
  };
  const out = {
    total:probe.correct,
    sameOwnerCorrect:cases.filter((r,i)=>r.events[0][2]===r.events[1][2] && ok[i]).length,
    shortcutAgreement:cases.filter((r,i)=>rule(r)===outs[i]).length,
    shortcutCorrect:cases.filter(r=>rule(r)===r.answer).length
  };
  const views = [
    ["questionOnly", r=>[r.people,r.events,r.speaker], 16, 2],
    ["speakerOnly", r=>[r.people,r.events,r.item], 16, 2],
    ["questionAndSpeaker", r=>[r.people,r.events], 8, 4],
    ["questionSpeakerAndEventOrder", r=>[r.people,[...r.events].sort()], 4, 8],
    ["eventOrderOnly", r=>[r.people,[...r.events].sort(),r.item,r.speaker], 16, 2]
  ];
  for (const [name,key,ng,nr] of views) {
    const g = new Map();
    for (const [r,i] of different) {
      const k = JSON.stringify(key(r));
      if (!g.has(k)) g.set(k,[]);
      g.get(k).push(i);
    }
    if (g.size!==ng || [...g.values()].some(x=>x.length!==nr)) throw Error("Unexpected group size: "+name);
    if (name === "eventOrderOnly") {
      for (const [a,b] of g.values()) {
        if (JSON.stringify(cases[a].events)!==JSON.stringify([...cases[b].events].reverse()) ||
          cases[a].answer!==cases[b].answer) throw Error("Invalid event-order control");
      }
    }
    if (name === "questionOnly") {
      for (const [a,b] of g.values()) {
        if (cases[a].item===cases[b].item || cases[a].answer===cases[b].answer) throw Error("Invalid question control");
      }
    }
    if (name === "speakerOnly") {
      const mask=s=>s.replace(/jan \S+ li toki\./, "SPEAKER");
      for (const [a,b] of g.values()) {
        if (cases[a].speaker===cases[b].speaker || cases[a].prompt===cases[b].prompt ||
            mask(cases[a].prompt)!==mask(cases[b].prompt) || cases[a].answer!==cases[b].answer) throw Error("Invalid speaker control");
      }
    }
    out[name]=[...g.values()].filter(ids=>ids.every(i=>ok[i])).length;
    if (name==="speakerOnly" || name==="eventOrderOnly") out[name+"Invariant"]=[...g.values()].filter(ids=>ids.every(i=>outs[i]===outs[ids[0]])).length;
  }
  return out;
}

function audit(read, paths) {
  const primary = read("experiments/transfer-v2/cases.json");
  const words = {len:"ilo",poki:"kiwen"};
  const secondary = primary.map(r => ({...r, item:words[r.item],
    events:r.events.map(([a,b,c]) => [a,words[b],c]),
    prompt:r.prompt.replace(/\b(len|poki)\b/g, m => words[m])}));
  return paths.map(path => {
    const r=read(path), p=r.probes;
    return {input:path,mode:r.mode,seed:r.seed,primary:analyze(primary,p["len+poki"],"poki"),
      secondary:analyze(secondary,p["ilo+kiwen"],"kiwen")};
  });
}
const defaults = ["two-classes","triangle"].flatMap(mode => [41,42,43].map(seed =>
  "experiments/graph-v5/"+mode+"-"+seed+".json"));

const paths=process.argv.slice(2);
if (require.main===module) {
  const read = p => JSON.parse(fs.readFileSync(p,"utf8"));
  console.log(JSON.stringify(audit(read,paths.length ? paths : defaults),null,2));
}
module.exports={audit,defaults};
