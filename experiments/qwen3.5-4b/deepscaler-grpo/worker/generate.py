import sys,random,subprocess
from common import *
import pyarrow.parquet as pq
from transformers import AutoTokenizer
step=int(sys.argv[1]);worker=int(os.environ['GRPO_WORKER']);p=config();state=api('/state')
rows=pq.read_table(BASE/'data/data/train-00000-of-00001.parquet').to_pylist()
order=list(range(len(rows)));random.Random(p['seed']).shuffle(order)
tok=AutoTokenizer.from_pretrained(BASE/'model',local_files_only=True);tok.chat_template=(CODE/'chat-template.jinja').read_text()
import maxtext.integration.vllm.maxtext_vllm_adapter as adapter
from vllm import LLM,SamplingParams
adapter.register();args=p['engine'].copy();args['additional_config']={'maxtext_config':dict(args['additional_config']['maxtext_config'],load_parameters_path=state['weights'])}
phase('GENERATION_ENGINE_INIT',optimizer_step=step,worker=worker)
llm=LLM(**args);sampling=SamplingParams(**p['sampling'])
while True:
 task=api('/task',{'worker':worker,'step':step})
 if task.get('done'):break
 if task.get('wait'):time.sleep(1);continue
 cursor=task['cursor'];row=rows[order[cursor%len(order)]]
 rendered=tok.apply_chat_template([{'role':'user','content':row['messages'][0]['content'].strip()}],tokenize=False,add_generation_prompt=True)
 prompt=tok(rendered,add_special_tokens=False)['input_ids'];assert len(prompt)<=2048
 phase('GENERATING',optimizer_step=step,cursor=cursor,worker=worker)
 results=llm.generate([{'prompt_token_ids':prompt} for _ in range(16)],sampling,use_tqdm=False)
 assert len(results)==16 and all(list(r.prompt_token_ids)==prompt and len(r.outputs)==1 for r in results)
 cs=[]
 for r in results:
  q=r.outputs[0];ids=list(q.token_ids);assert 0<len(ids)<=8192 and q.logprobs is not None and len(q.logprobs)==len(ids)
  cs.append(dict(tokens=ids,behavior_logps=[float(lp[t].logprob) for t,lp in zip(ids,q.logprobs)],text=tok.decode(ids,skip_special_tokens=True),finish_reason=q.finish_reason))
 scored=subprocess.run([str(T/'scorer-venv/bin/python'),str(CODE/'score_batch.py')],input=json.dumps([dict(text=c['text'],label=row['ground_truth']) for c in cs]),text=True,capture_output=True,check=True,timeout=600)
 for c,reward in zip(cs,json.loads(scored.stdout)):c.update(reward)
 group=dict(row_index=order[cursor%len(order)],prompt=prompt,label=row['ground_truth'],completions=cs,protocol_hash=p['protocol_hash'],cursor=cursor)
 save(R/f'step-{step:05d}'/f'group-{cursor:08d}.json',group)
 api('/group',{'step':step,'worker':worker,'cursor':cursor,'group':group})
phase('ROLLOUT_COMPLETE',optimizer_step=step,worker=worker)
os._exit(0)
