"""Independent tiny causal attention reference, no SDPA in the oracle."""
import math,json
from pathlib import Path
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa
from torch.nn.attention import sdpa_kernel, SDPBackend
def main():
    g=torch.Generator().manual_seed(1234)
    q,k,v,dy=[torch.randn(1,2,9,8,generator=g,dtype=torch.float64) for _ in range(4)]
    q.requires_grad_();k.requires_grad_();v.requires_grad_()
    logits=(q@k.transpose(-1,-2))/math.sqrt(8)
    mask=torch.ones(9,9,dtype=torch.bool).triu(1)
    ref=logits.masked_fill(mask,-torch.inf).softmax(-1)@v
    rg=torch.autograd.grad(ref,(q,k,v),dy); ref=(ref.detach(),*(x.detach() for x in rg))
    rows=[]
    for name,dt in [('fp32',torch.float32),('bf16',torch.bfloat16)]:
        xs=[x.detach().to('cuda',dtype=dt).requires_grad_(True) for x in [q,k,v]]
        dg=dy.to('cuda',dtype=dt)
        with sdpa_kernel(SDPBackend.MATH):
            a=sdpa(*xs,is_causal=True,dropout_p=0)
            ag=torch.autograd.grad(a,xs,dg)
        errs=[]
        for u,w in zip((a,*ag),ref):
            u=u.detach().cpu().double();errs.append(float(torch.linalg.vector_norm(u-w)/torch.linalg.vector_norm(w)))
        assert max(errs)<({'fp32':1e-5,'bf16':.02}[name]),errs
        with torch.no_grad():
            a=sdpa(*xs,is_causal=True,dropout_p=0)
            z=[x.detach().clone() for x in xs]
            for x in z:x[:,:,5:]+=10
            b=sdpa(*z,is_causal=True,dropout_p=0)
            prefix_err=float((a[:,:,:5]-b[:,:,:5]).abs().max())
            assert prefix_err<.01
        rows.append(dict(dtype=name,math_reference_relative_errors=errs,causal_prefix_max_abs=prefix_err))
    report=dict(gpu=torch.cuda.get_device_name(0),checks=rows)
    print(json.dumps(report,indent=2));Path('tiny-reference.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
if __name__=='__main__':main()
