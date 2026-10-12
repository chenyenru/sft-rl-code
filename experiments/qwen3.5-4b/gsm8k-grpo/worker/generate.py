import sys,time
from common import *
import pyarrow.parquet as pq
from transformers import AutoTokenizer
step=int(sys.argv[1]);worker=int(os.environ['GRPO_WORKER']);p=config();state=api('/state')
began=time.time()
rows=pq.read_table(BASE/'data'/p['data']['parquet']).to_pylist();assert len(rows)==p['data']['rows']
batches=json.loads((CODE/'data/gsm8k-order.json').read_text())['batches'];assert len(batches)==p['training']['training_steps']
G=p['training']['completions_per_prompt']
tok=AutoTokenizer.from_pretrained(BASE/'model',local_files_only=True);tok.chat_template=(CODE/'chat-template.jinja').read_text()
assert [tok.convert_tokens_to_ids(t) for t in ('<|endoftext|>','<|im_start|>','<|im_end|>')]==p['sampling']['stop_token_ids']
import rewards
assert rewards.REWARD_CONFIG==p['reward']['config']
import maxtext.integration.vllm.maxtext_vllm_adapter as adapter
from vllm import LLM,SamplingParams
adapter.register();args=p['engine'].copy();args['additional_config']={'maxtext_config':dict(args['additional_config']['maxtext_config'],load_parameters_path=state['weights'])}
phase('GENERATION_ENGINE_INIT',optimizer_step=step,worker=worker)
engine_began=time.time()
llm=LLM(**args);sampling=SamplingParams(**p['sampling'])
timing=dict(worker=worker,step=step,process_start_s=engine_began-began,engine_init_s=time.time()-engine_began,generate_s=0.,reward_s=0.,groups=0)
per_host=placement()['rollout_groups']
system=p['prompt']['system_prompt'].format(**{k:p['reward']['config'][k] for k in ('reasoning_start_token','reasoning_end_token','solution_start_token','solution_end_token')})
def render(cursor):
 row_index=batches[cursor//p['training']['prompts_per_step']][cursor%p['training']['prompts_per_step']];row=rows[row_index]
 content=p['prompt']['template'].format(system_prompt=system,question=row['question'])
 rendered=tok.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True)
 prompt=tok(rendered,add_special_tokens=False)['input_ids'];assert len(prompt)<=p['max_prompt_tokens']
 return row_index,row,rendered,prompt
while True:
 cursors=[];answer={}
 while len(cursors)<per_host:
  answer=api('/task',{'worker':worker,'step':step})
  if answer.get('done') or answer.get('wait'):break
  cursors.append(answer['cursor'])
 if not cursors:
  if answer.get('done'):break
  time.sleep(1);continue
 work=[(cursor,*render(cursor)) for cursor in cursors]
 phase('GENERATING',optimizer_step=step,cursor=cursors[0],cursors=cursors,worker=worker)
 t=time.time()
 results=llm.generate([{'prompt_token_ids':prompt} for *_,prompt in work for _ in range(G)],sampling,use_tqdm=False)
 timing['generate_s']+=time.time()-t
 assert len(results)==G*len(work)
 for i,(cursor,row_index,row,rendered,prompt) in enumerate(work):
  part=results[G*i:G*i+G]
  assert all(list(r.prompt_token_ids)==prompt and len(r.outputs)==1 for r in part)
  cs=[]
  for r in part:
   q=r.outputs[0];ids=list(q.token_ids);assert 0<len(ids)<=p['max_new_tokens']
   cs.append(dict(tokens=ids,text=q.text,finish_reason=q.finish_reason,stop_reason=q.stop_reason))
  t=time.time()
  scored=rewards.score(row['question'],row['answer'],[rendered]*G,[c['text'] for c in cs])
  timing['reward_s']+=time.time()-t
  for c,s in zip(cs,scored):c.update(s)
  group=dict(row_index=row_index,prompt=prompt,completions=cs,protocol_hash=p['protocol_hash'],cursor=cursor)
  save(R/f'step-{step:05d}'/f'group-{cursor:08d}.json',group)
  api('/group',{'step':step,'worker':worker,'cursor':cursor,'group':group})
  timing['groups']+=1
timing['total_s']=time.time()-began
save(R/f'step-{step:05d}'/f'rollout-timing-{worker}.json',timing)
api('/timing',{'step':step,'worker':worker,'kind':'rollout','timing':timing})
phase('ROLLOUT_COMPLETE',optimizer_step=step,worker=worker)
os._exit(0)
