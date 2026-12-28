"""Two sequential clients. All five categories train, only abnormality is scored."""
import argparse, csv, json, random, gc, hashlib
import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration, set_seed
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict, prepare_model_for_kbit_training
import study as s

ANS={'en':['No','Yes'],'bn':['না','হ্যাঁ']}

def load_model(pixels):
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    proc=AutoProcessor.from_pretrained(s.MODEL,revision=s.REV)
    proc.image_processor.size={'shortest_edge':32*32*16,'longest_edge':pixels**2}
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
        bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype,
        llm_int8_skip_modules=['lm_head','visual'])
    base=Qwen3VLForConditionalGeneration.from_pretrained(s.MODEL,revision=s.REV,
        quantization_config=quant,device_map={'':0},dtype=dtype,attn_implementation='sdpa')
    base.config.use_cache=False
    base=prepare_model_for_kbit_training(base,gradient_checkpointing_kwargs={'use_reentrant':False})
    # Keep frozen vision and large embedding/output matrices in reduced precision.
    base.model.visual.to(dtype=dtype)
    base.get_input_embeddings().to(dtype=dtype)
    base.get_output_embeddings().to(dtype=dtype)
    config=LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,bias='none',
        target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM')
    model=get_peft_model(base,config)
    model.print_trainable_parameters()
    return model,proc,dtype

def state(model):
    return {k:v.detach().float().cpu().clone() for k,v in get_peft_model_state_dict(model).items()}

def average(updates):
    n=sum(size for size,_ in updates)
    return {k:sum(size*u[k] for size,u in updates)/n for k in updates[0][1]}

def encode(proc,row,lang,answer,device='cuda'):
    messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':row['question_'+lang]}]}]
    prompt=proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    with Image.open(s.CACHE/(row['image_id']+'.png')) as image:
        x=proc(text=[prompt],images=[image.convert('RGB')],return_tensors='pt')
    ids=x['input_ids']
    target=proc.tokenizer.encode(answer,add_special_tokens=False)+[proc.tokenizer.convert_tokens_to_ids('<|im_end|>')]
    y=torch.tensor([target])
    x['input_ids']=torch.cat([ids,y],1)
    x['attention_mask']=torch.ones_like(x['input_ids'])
    x['labels']=torch.cat([torch.full_like(ids,-100),y],1)
    return {k:v.to(device) for k,v in x.items() if k in ['input_ids','attention_mask','labels','pixel_values','image_grid_thw']}

def train(model,proc,dtype,rows,args):
    model.train()
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr)
    scaler=torch.amp.GradScaler('cuda',enabled=dtype==torch.float16)
    total=0.
    for start in range(0,len(rows),args.accum):
        batch=rows[start:start+args.accum]
        opt.zero_grad(set_to_none=True)
        for r in batch:
            lang=r['language']
            answer=ANS[lang][s.binary(r['selected_answer'])] if r['category']=='abnormality' else r['selected_answer']
            x=encode(proc,r,lang,answer)
            with torch.autocast('cuda',dtype=dtype):
                loss=model(**x,use_cache=False).loss
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
            total+=loss.item()
            scaler.scale(loss/len(batch)).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        scaler.step(opt)
        scaler.update()
        if start%(args.accum*10)==0: print(start+len(batch),len(rows),'mean loss',round(total/(start+len(batch)),4),flush=True)
    opt.zero_grad(set_to_none=True)
    return state(model)

@torch.inference_mode()
def evaluate(model,proc,dtype,test,train_rows,out,name):
    model.eval()
    results=[]
    for r in test:
        record=dict(image_id=r['image_id'],patient=r['patient'],truth=s.binary(r['answer_en']))
        for lang in ANS:
            scores=[]
            for candidate in ANS[lang]:
                x=encode(proc,r,lang,candidate)
                with torch.autocast('cuda',dtype=dtype):
                    loss=model(**x,use_cache=False).loss
                scores.append(-loss.item()*int((x['labels']!=-100).sum()))
            if not all(map(s.np.isfinite,scores)): raise FloatingPointError('Invalid candidate score')
            record[lang]=int(scores[1]>scores[0])
            record[lang+'_yes_score']=torch.tensor(scores).softmax(0)[1].item()
        results.append(record)
    s.write(out/(name+'.csv'),results)
    report=s.metrics(results,train_rows)
    (out/(name+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False))
    print(name,report,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['smoke','fed','pooled'],default='smoke')
    p.add_argument('--rounds',type=int,default=10)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--pixels',type=int,default=384)
    p.add_argument('--accum',type=int,default=8)
    p.add_argument('--lr',type=float,default=1e-4)
    args=p.parse_args()
    assert args.rounds>0 and args.accum>0 and args.pixels>=128
    if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required. Check nvidia-smi and CUDA PyTorch.')
    set_seed(args.seed)
    if not all((s.CACHE/f).exists() for f in ['train.csv','test.csv']): s.prepare()
    def read(f):
        with (s.CACHE/f).open(encoding='utf-8-sig') as h: return list(csv.DictReader(h))
    data,test=read('train.csv'),read('test.csv')
    smoke=args.mode=='smoke'
    if smoke: test=[next(r for r in test if s.binary(r['answer_en'])==v) for v in [0,1]]
    out=s.ROOT/'runs'/f'{args.mode}_{args.seed}_{args.pixels}'
    out.mkdir(exist_ok=True,parents=True)
    manifest=dict(vars(args),model=s.MODEL,revision=s.REV,data=s.DATA_REV,
                  csv_sha256=hashlib.sha256(s.CSV.read_bytes()).hexdigest(),torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name())
    config=out/'config.json'
    if config.exists() and json.loads(config.read_text())!=manifest: raise ValueError('Config changed. Archive previous run directory first.')
    config.write_text(json.dumps(manifest,indent=2))
    model,proc,dtype=load_model(args.pixels)
    ck=out/'last.pt'
    start=0
    if ck.exists():
        saved=torch.load(ck,map_location='cpu',weights_only=True)
        start,global_weights=saved['round'],saved['weights']
    else:
        global_weights=state(model)
        evaluate(model,proc,dtype,test,data,out,'pretrained')
    for rnd in range(start+1,(1 if smoke else args.rounds)+1):
        updates=[]
        for client in (['all'] if args.mode=='pooled' else ['A','B']):
            set_seed(args.seed+rnd*10+ord(client[0]))
            rows=[r for r in data if client=='all' or r['hospital']==client]
            random.shuffle(rows)
            if smoke: rows=rows[:2]
            print('Round',rnd,'client',client,len(rows),flush=True)
            set_peft_model_state_dict(model,global_weights)
            updated=train(model,proc,dtype,rows,args)
            change=sum((updated[k]-global_weights[k]).square().sum().item() for k in updated)**0.5
            print("Adapter change L2",change,flush=True)
            if not 0 < change < float("inf"): raise RuntimeError("Invalid or unchanged adapter")
            updates.append((len(rows),updated))
            gc.collect()
            torch.cuda.empty_cache()
        global_weights=average(updates)
        set_peft_model_state_dict(model,global_weights)
        torch.save(dict(round=rnd,weights=global_weights),out/'tmp.pt')
        (out/'tmp.pt').replace(ck)
    set_peft_model_state_dict(model,global_weights)
    model.save_pretrained(out/'adapter')
    evaluate(model,proc,dtype,test,data,out,'global' if args.mode!='pooled' else 'pooled')
    print('Peak allocated GiB',torch.cuda.max_memory_allocated()/2**30)

if __name__=='__main__': main()
