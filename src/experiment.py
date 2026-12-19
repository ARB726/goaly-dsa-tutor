"""Paid work requires an explicit --execute flag and valid project/model settings."""
import argparse, asyncio, json, os, random, math, logging, hashlib
from pathlib import Path
from src.prepare_dataset import audit_splits, read_jsonl, write_jsonl
from src.reliability import create_ready, resume_outputs, validate_outputs

def encode_chat(tokenizer, messages):
    prompt = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    full = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=False,
        add_generation_prompt=False,
        enable_thinking=False
    )

    if not isinstance(prompt, list) or not isinstance(full, list):
        raise ValueError("Expected token lists")

    if not prompt or full[:len(prompt)] != prompt or len(full) <= len(prompt):
        raise ValueError("Chat template is not prefix-aligned")

    weights = [0] * len(prompt) + [1] * (len(full) - len(prompt))

    return full, weights


def chunks(rows, batch_size, token_budget):
    batch, count = [], 0
    for row in rows:
        n=len(row.tokens)
        if n>token_budget:
            raise ValueError("Datum exceeds configured token budget")
        if batch and (len(batch)>=batch_size or count+n>token_budget):
            yield batch
            batch,count=[],0
        batch.append(row)
        count+=n
    if batch:
        yield batch

async def run(args, cfg):
    from dotenv import load_dotenv
    load_dotenv()
    from looper_sdk import (ServiceClient, TrainingConfig, Lora, AdamW, Datum, CrossEntropy,
                            SamplerConfig, SamplingParams)
    from transformers import AutoTokenizer
    model=os.environ.get("LOOPER_MODEL")
    if not model:
        raise ValueError("Set LOOPER_MODEL to a supported Goaly catalog model.")
    if args.execute and not all(os.environ.get(v) for v in ["LOOPER_PROJECT","LOOPER_API_KEY"]):
        raise ValueError("Set LOOPER_PROJECT and LOOPER_API_KEY locally.")
    tokenizer=AutoTokenizer.from_pretrained(model, trust_remote_code=False)
    rows=read_jsonl(args.data_dir/("train.jsonl" if args.mode=="train" else f"{args.split}.jsonl"))
    if all((args.data_dir / f"{split}.jsonl").exists() for split in ("train", "validation", "test")):
        audit_splits({split: read_jsonl(args.data_dir / f"{split}.jsonl") for split in ("train", "validation", "test")})
    if not rows:
        raise ValueError("Empty dataset")
    if args.mode=="train":
        datums=[]
        for r in rows:
            tokens, weights=encode_chat(tokenizer,r["messages"])
            if len(tokens)>cfg["max_seq_len"]:
                raise ValueError(f"Long training example: {r['id']}; inspect and adjust config")
            datums.append(Datum(tokens=tokens,weights=weights,datum_id=r["id"]))
        batches=[]
        rng=random.Random(cfg["seed"])
        for epoch in range(cfg["epochs"]):
            shuffled=datums[:]
            rng.shuffle(shuffled)
            batches.extend(chunks(shuffled,cfg["batch_size"],cfg["tokens_per_step"]))
        batches=batches[:cfg["max_steps"]]
        print("Planned steps:",len(batches),"total input tokens:",sum(len(d.tokens) for b in batches for d in b))
    else:
        prompts=[]
        for r in rows:
            prompt=tokenizer.apply_chat_template(r["messages"][:-1],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
            if not isinstance(prompt,list) or not prompt or len(prompt)+cfg["max_new_tokens"]>cfg["max_seq_len"]:
                raise ValueError(f"Invalid evaluation prompt length: {r['id']}")
            prompts.append((r,prompt))
        print("Planned completions:",len(prompts))
    if not args.execute:
        print("Dry run only: no Looper API calls made.")
        return
    if args.mode == "train" and (args.checkpoint == "dsa-tutor-v1" or args.output.exists()):
        raise ValueError("Use a fresh checkpoint and training output")
    if args.mode != "train":
        outputs = resume_outputs(args.output, rows, cfg["max_new_tokens"])
        manifest = args.output.with_suffix(".manifest.json")
        identity = hashlib.sha256(json.dumps({"model": model, "mode": args.mode,
            "project": os.environ["LOOPER_PROJECT"], "checkpoint": args.checkpoint, "split": args.split, "config": cfg, "rows": rows, "prompts": prompts}, sort_keys=True).encode()).hexdigest()
        if manifest.exists():
            if manifest.read_text() != identity:
                raise ValueError("Inference manifest mismatch")
        elif outputs:
            raise ValueError("Existing output has no provenance manifest; use a fresh path")
        else:
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text(identity)
        completed = {row["id"] for row in outputs}
        prompts = [(row, prompt) for row, prompt in prompts if row["id"] not in completed]
        if not prompts:
            print("All completions already validated.")
            return
    async with await ServiceClient.Config(project=os.environ["LOOPER_PROJECT"],display_name="dsa-"+args.mode).build() as svc:
        if args.mode=="train":
            from looper_sdk.errors import NotFound
            try:
                await svc.get_checkpoint_by_name(args.checkpoint)
            except NotFound:
                pass
            else:
                raise ValueError("Checkpoint already exists")
            trainer=await create_ready(svc.create_training_client, TrainingConfig(model=model,kind=Lora(rank=cfg["rank"]),tokens_per_step=cfg["tokens_per_step"],max_seq_len=cfg["max_seq_len"],optimizer=AdamW(learning_rate=cfg["learning_rate"],max_grad_norm=1.0)),args.gpu_timeout,args.creation_attempts,args.retry_delay)
            results=[]
            for batch in batches:
                await (await trainer.forward_backward(batch,CrossEntropy())).result()
                step=await (await trainer.optim_step()).result()
                loss=step.loss_sum/step.denominator if step.denominator else None
                if loss is None or not math.isfinite(loss):
                    raise RuntimeError("Invalid loss; stop and investigate")
                record={"step":step.step,"loss":loss,"grad_norm":step.grad_norm,"num_tokens":step.num_tokens}
                results.append(record)
                write_jsonl(args.output,results)
                print(record,flush=True)
            cp=await (await trainer.save_weights(args.checkpoint)).result()
            print("Checkpoint save accepted; waiting for readiness:", cp.id, flush=True)
            await svc.wait_checkpoint(cp.id, timeout_s=args.gpu_timeout)
            print("Ready checkpoint:",args.checkpoint,cp.id)
        else:
            name=f"base:{model}" if args.mode=="baseline" else args.checkpoint
            sampler=await create_ready(svc.create_sampling_client, SamplerConfig(checkpoint_name=name,max_seq_len=cfg["max_seq_len"],max_concurrent_sequences=1),args.gpu_timeout,args.creation_attempts,args.retry_delay)
            try:
                params=SamplingParams(max_tokens=cfg["max_new_tokens"],temperature=0,stop_token_ids=[tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else [])
                for r,prompt in prompts:
                    result=await (await sampler.sample(prompt,params=params)).result()
                    seq=result.sequences[0]
                    outputs.append({"id":r["id"],"group":r["group"],"prompt":r["messages"][:-1],"reference":r["messages"][-1]["content"],"response":tokenizer.decode(seq.token_ids,skip_special_tokens=True),"finish_reason":str(seq.finish_reason),"generated_tokens":len(seq.token_ids)})
                    validate_outputs(outputs, rows, cfg["max_new_tokens"])
                    write_jsonl(args.output,outputs)
                    print(f"Completed {len(outputs)}/{len(rows)}", flush=True)
            except BaseException as error:
                try:
                    await sampler.stop()
                except Exception as cleanup_error:
                    error.add_note(f"Sampler cleanup failed: {type(cleanup_error).__name__}")
                raise
            else:
                await sampler.stop()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["baseline","train","finetuned"])
    p.add_argument("--execute",action="store_true",help="Enable remote GPU calls only after credits are approved")
    p.add_argument("--config",type=Path,default=Path("configs/experiment.json"))
    p.add_argument("--data-dir",type=Path,default=Path("data/prepared"))
    p.add_argument("--split",choices=["validation","test"],default="test")
    p.add_argument("--checkpoint",default="dsa-tutor-v2")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--gpu-timeout", type=float, default=900)
    p.add_argument("--creation-attempts", type=int, default=2)
    p.add_argument("--retry-delay", type=float, default=15)
    args=p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(run(args,json.loads(args.config.read_text())))

if __name__=="__main__":
    main()
