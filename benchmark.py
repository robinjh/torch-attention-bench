import argparse, contextlib, json, math, platform, statistics, time, warnings
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

def ctx(name):
    return contextlib.nullcontext() if name=='auto' else sdpa_kernel(SDPBackend.MATH)

def inputs(n,dtype):
    g=torch.Generator(device='cpu').manual_seed(20261226+n)
    base=[torch.randn((2,8,n,64),generator=g,dtype=torch.float32) for _ in range(4)]
    return [x.to('cuda',dtype=dtype) for x in base]

def step(q,k,v,dy,mode):
    if mode=='forward':
        with torch.no_grad(): return (F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.),)
    o=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)
    return (o,*torch.autograd.grad(o,(q,k,v),dy))

def error(x,y):
    x=x.float();y=y.float();diff=x-y
    return dict(rel_l2=float(torch.linalg.vector_norm(diff)/torch.linalg.vector_norm(y).clamp_min(1e-12)),max_abs=float(diff.abs().max()))

def test(n,dtype_name,backend,mode,reference):
    dtype={'fp32':torch.float32,'bf16':torch.bfloat16}[dtype_name]
    q,k,v,dy=inputs(n,dtype)
    if mode!='forward':
        for x in (q,k,v):x.requires_grad_(True)
    with ctx(backend):
        for _ in range(3): step(q,k,v,dy,mode)
        torch.cuda.synchronize()
        got=step(q,k,v,dy,mode)
        errors=[error(x,y) for x,y in zip(got,reference)]
        assert all(math.isfinite(e['rel_l2']) for e in errors)
        del got
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            step(q,k,v,dy,mode)
            torch.cuda.synchronize()
        kernels=sorted({e.key for e in prof.key_averages() if 'scaled_dot_product' in e.key or 'flash_attention' in e.key})
        torch.cuda.reset_peak_memory_stats()
        base=torch.cuda.memory_allocated()
        samples=[]
        reps=10
        for _ in range(5):
            beg=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            beg.record()
            for _ in range(reps):step(q,k,v,dy,mode)
            end.record();end.synchronize();samples.append(beg.elapsed_time(end)/reps)
        extra=max(0,torch.cuda.max_memory_allocated()-base)/2**20
    return dict(n=n,dtype=dtype_name,backend=backend,mode=mode,median_ms=statistics.median(samples),samples_ms=samples,peak_extra_mib=extra,errors=errors,operators=kernels)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);args=p.parse_args()
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(4)
    info=torch.cuda.get_device_properties(0)
    out=dict(gpu=info.name,capability=list(torch.cuda.get_device_capability(0)),vram_mib=info.total_memory/2**20,torch=torch.__version__,cuda=torch.version.cuda,python=platform.python_version(),protocol='B=2 H=8 head_dim=64 causal dropout=0, seed fixed CPU input, FP32 math reference, 3 warmups and 5*10 CUDA-event repeats',results=[])
    start=time.perf_counter()
    for n in [128,512,1024,2048]:
        for mode in ['forward','forward_backward']:
            q,k,v,dy=inputs(n,torch.float32)
            if mode!='forward':
                for x in (q,k,v): x.requires_grad_(True)
            with ctx('math'):ref=tuple(x.detach() for x in step(q,k,v,dy,mode))
            del q,k,v,dy
            for dtype in ['fp32','bf16']:
                for backend in ['math','auto']:
                    try:
                        r=test(n,dtype,backend,mode,ref)
                        assert r['median_ms']>0
                        r['status']='ok'
                        print(n,mode,dtype,backend,round(r['median_ms'],4),round(r['peak_extra_mib'],1),round(max(e['rel_l2'] for e in r['errors']),5),r['operators'],flush=True)
                    except (RuntimeError,AssertionError) as e:
                        r=dict(n=n,mode=mode,dtype=dtype,backend=backend,status='failed',reason=str(e).splitlines()[0][:240]);print(r,flush=True)
                        torch.cuda.empty_cache()
                    out['results'].append(r);out['elapsed_sec']=time.perf_counter()-start
                    path=Path(args.out);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2),encoding='utf-8');tmp.replace(path)
            del ref
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
