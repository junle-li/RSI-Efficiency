// The official v6 parser, guard, admission, execution and certificates stay intact.
import readline from 'node:readline';
import {ExecutableSubdag} from './vendor/js/sar_v2.mjs';
import {parseBank, schemaMatches} from './vendor/js/cot_jev.mjs';
const policy = {version:6,enabled:true,maximum_candidates:16,maximum_fast_steps:8,maximum_public_bytes:2097152};
// Closed supported JSON-schema subset; unsupported constraints cannot disappear.
function unsupportedSchema(s) {
  if(!s||typeof s!=='object'||Array.isArray(s))return true;
  const known=['type','$ref','$defs','definitions','title','description','default','examples',
    'enum','const','allOf','anyOf','oneOf','minimum','maximum','minLength','maxLength','pattern',
    'minItems','maxItems','items','properties','required','additionalProperties'];
  if(Object.keys(s).some(k=>!known.includes(k)))return true;
  if(s.type && (Array.isArray(s.type)?s.type:[s.type]).some(t=>!['object','array','string','number','integer','boolean','null'].includes(t)))return true;
  for(const k of ['properties','$defs','definitions'])if(s[k]&&Object.values(s[k]).some(unsupportedSchema))return true;
  for(const k of ['allOf','anyOf','oneOf'])if(s[k]&&s[k].some(unsupportedSchema))return true;
  return (s.items&&unsupportedSchema(s.items)) || (typeof s.additionalProperties==='object'&&unsupportedSchema(s.additionalProperties));
}
function authorInstruction(p, authored, carrier='text') {
  if(!['text','required_text','tool_argument','tau_turn','python_turn'].includes(carrier))throw Error('Unknown native authoring carrier');
  const wire=carrier==='tau_turn'
    ? 'Emit exactly ONE author_native_tau_turn tool call containing the complete native assistant_content, zero or one native tool action, and candidates. A user reply has no tool calls. Follow the public policy for confirmation and price disclosure; defer to the user whenever required. Use candidates:[] when no safe future callback is already decided. Do not emit bank tags or controller fields inside native content/arguments. '
    : carrier==='python_turn'
    ? 'Emit exactly ONE author_native_python_action tool call. root_response contains the complete ORIGINAL native response including Python fences; candidates contains optional already-decided future callbacks. An empty candidate array is legal. Preserve the complete original native action unit, with no artificial splitting. No CHISEL_PLAN tags in root_response. '
    : carrier==='tool_argument'
    ? 'On a native tool-call turn, include __hmm_bank:{"candidates":[...]} alongside the ORIGINAL native arguments of exactly ONE root tool call. This field is controller-only and removed before execution. Use {"candidates":[]} when no safe future decision is already made. Ordinary user replies need no metadata. Do not emit bank tags in assistant content. '
    : (carrier==='required_text'?'Emit exactly ONE visible ':'Emit at most ONE visible ')
      +'<CHISEL_PLAN>{"candidates":[...]}</CHISEL_PLAN>. ';
  if(authored?.authoring_detail==='compact' && (carrier==='python_turn' || carrier==='tau_turn'))
    return wire+'Use the tool schema. Each successor must be a literal already-decided action with an exact immediate receipt guard. Unknown facts, changed context or user confirmation require the native actor. Never split an action.';
  return 'HarnessMM native EDG authoring (project deterministic-v6/'+(carrier==='text'?'native-v2':'native-v3')+'). '
    +wire
    +'An empty bank is legal. Author 0..'+p.maximum_candidates+' useful future native callbacks, never repeat or split the root. '
    +'Each node has exactly candidate_id (A-P within the bound), predecessor_id (root or an earlier ID), '
    +'tool (an actual native name), arguments (a complete literal JSON object), '
    +'guard, required_receipt_fields, expected_local_cost:{"selector_upper_tokens":8192}, dependency_ids:[]. '
    +'The separate root executes normally. Guards check the immediate predecessor receipt: return_code:0, '
    +'stdout_contains/string, stdout_equals/string, stderr_empty/boolean or json_equals:{path:[string],value:literal}. '
    +'List every used receipt field (return_code/stdout/stderr) in required_receipt_fields. '
    +'Only ONE eligible candidate can execute: declare a sequential chain or provably mutually exclusive guards; '
    +'two siblings guarded only by return_code:0 are ambiguous and will fall back. '
    +'No unknown IDs, guessed defaults, semantic guards, hidden facts or new interpretation. '
    +'At most '+p.maximum_fast_steps+' consecutive callback substitutions; then native reasoning resumes. '
    +(authored?.authoring_detail==='explicit'?'Check each literal parameter, predecessor and guard before emitting; all required native fields must be present. ':'Keep metadata compact. ')
    +(authored?.topology==='chain'?'Prefer one useful sequential chain. ':'Use mutually exclusive branches only when their exact receipt guards are already determined. ')
    +'Preserve native tools, permissions, deadlines, user turns, action units and output format.';
}
for await (const line of readline.createInterface({input:process.stdin})) {
  const events=[];
  try {
    const input=JSON.parse(line);
    const selected={...policy,maximum_candidates:input.policy?.maximum_candidates??policy.maximum_candidates,
      maximum_fast_steps:input.policy?.maximum_fast_steps??policy.maximum_fast_steps};
    const c=new ExecutableSubdag({policy:selected,model:'qwen3.8-27b',record:e=>events.push(e),
      request:()=>{throw Error('Network forbidden in graph controller');}});
    const old=input.state??{};
    for(const k of ['slowTokens','slowSequence','actorSequence','authors','fallback'])if(k in old)c[k]=old[k];
    c.pending=new Map(old.pending??[]);c.done=new Set(old.done??[]);
    // Protocol restriction: official deterministic v6 path only. Never invoke
    // the official one-token/no-thinking/logprobs provider contract.
    const prepare=c.prepare.bind(c);
    c.prepare=context=>{
      events.push({kind:'hmm/public-state',encoding:'native-evidence-json/v2',public_bytes:context.public_bytes,maximum_public_bytes:selected.maximum_public_bytes});
      const next=prepare(context);
      if(next&&!next.deterministicLabel){events.push({kind:'hmm/abstain',reason:'ambiguous_candidates'});c.fallback=true;return null;}
      return next;
    };
    let result;
    if(input.op==='instruction')result=authorInstruction(selected,input.policy,input.carrier);
    else if(input.op==='register'||input.op==='validate'){
      try {
        result=parseBank(input.message,selected,input.tools);
        if(result)for(const call of [result.root,...result.candidates]){
          const tool=input.tools.find(t=>t.name===call.name||t.name===call.tool);
          if(!tool||unsupportedSchema(tool.parameters))throw Error('schema_unsupported');
          const args=typeof call.arguments==='string'?JSON.parse(call.arguments):call.arguments;
          if(!schemaMatches(args,tool.parameters))throw Error('native_arguments_invalid');
        }
      }
      catch(e){throw Error('ActorBankContractError: '+e.message);}
      if(input.op==='register')c.slowTokens=input.tokens??0;
      if(result)events.push({kind:'sar/bank-authored',bank_sha256:result.sha256,author_callback_id:input.callback,candidates:result.candidates,root_id:result.root.id});
    }else if(input.op==='decide'){
      let slow=false;const chunks=[];
      const next=async function*(){slow=true;};
      c.boundary={bypassed_slow_callback_id:input.callback,predecessor_callback_id:input.messages?.at(-1)?.toolCallId};
      for await(const chunk of c.router.stream({model:'qwen3.8-27b',tools:input.tools,messages:input.messages},next,input.callback))chunks.push(chunk);
      const rejection=events.findLast(x=>x.kind==='hmm/rejected'||x.kind==='hmm/abstain')||events.findLast(x=>x.kind==='sar/pre-admission')?.rejected?.[0];
      result={slow,reason:rejection?.reason??'no_eligible_graph',call:chunks.find(x=>x.type==='block-end'&&x.block.type==='tool-call')?.block??null};
    }else if(input.op==='slow'){
      if(c.slowSequence.includes(input.callback))throw Error('Duplicate logical slow callback');
      c.slowSequence.push(input.callback);c.actorSequence.push({kind:'slow',id:input.callback});
      events.push({kind:'sar/slow-call',native_attempt_id:input.callback});result=true;
    }else if(input.op==='observe'){c.observeTool(input.receipt);result=true;}
    else throw Error('Unknown bridge operation');
    const state=Object.fromEntries(['slowTokens','slowSequence','actorSequence','authors','fallback'].map(k=>[k,c[k]]));
    state.pending=[...c.pending];state.done=[...c.done];
    process.stdout.write(JSON.stringify({ok:true,result,state,events})+'\n');
  }catch(e){process.stdout.write(JSON.stringify({ok:false,error:e.message,events})+'\n');}
}
