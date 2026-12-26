"""Exploratory larger-grid SDPA forward benchmark, warm vs rotating inputs."""
import argparse,json,statistics,time
from pathlib import Path
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);args=p.parse_args()
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    rows=[]
    cases=[(2,8,2048),(4,16,2048),(4,16,4096),(8,16,4096)]
    for b,h,n in cases:
        g=torch.Generator().manual_seed(21+b+h+n)
        sets=[tuple(torch.randn((b,h,n,64),generator=g,dtype=torch.float32).to('cuda',torch.bfloat16) for _ in range(3)) for _ in range(4)]
        def call(i):return sdpa(*sets[i],is_causal=True,dropout_p=0.)
        with torch.inference_mode():
            for variant in ['hot','rotate']:
                # Sustained warmup, no clock or power-limit changes.
                begin=time.perf_counter()
                while time.perf_counter()-begin<.25:
                    for i in range(4): call(i if variant=='rotate' else 0)
                    torch.cuda.synchronize()
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                    check=call(0);torch.cuda.synchronize();assert torch.isfinite(check).all()
                ops=sorted({e.key for e in prof.key_averages() if 'scaled_dot_product' in e.key})
                del check
                samples=[];wall=[]
                for _ in range(7):
                    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize();t=time.perf_counter();start.record()
                    for i in range(10):call(i%4 if variant=='rotate' else 0)
                    end.record();end.synchronize();wall.append((time.perf_counter()-t)*100)
                    samples.append(start.elapsed_time(end)/10)
                r=dict(b=b,h=h,n=n,variant=variant,median_ms=statistics.median(samples),wall_median_ms=statistics.median(wall),samples_ms=samples,wall_samples_ms=wall,operators=ops,unique_input_mib=3*b*h*n*64*2* (4 if variant=='rotate' else 1)/2**20)
                rows.append(r);print(r,flush=True)
                out=dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,protocol='BF16 causal SDPA default forward, same seeds, 250ms warmup, 7 groups of 10, hot vs cyclic four inputs, not true cold-cache control',runs=rows)
                path=Path(args.out);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2),encoding='utf-8');tmp.replace(path)
        del sets
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
