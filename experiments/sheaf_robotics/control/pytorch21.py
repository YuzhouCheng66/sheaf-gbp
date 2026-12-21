"""PyTorch 2.1 compatibility for an upstream multi-axis Boolean reduction."""
import torch, runpy, sys
def adapt():
    original=torch.Tensor.any
    try:original(torch.zeros(1,1,dtype=torch.bool),dim=(0,1))
    except TypeError:
        def reduce_any(x,*args,**kwargs):
            axes=kwargs.get('dim')
            if not isinstance(axes,tuple):return original(x,*args,**kwargs)
            assert axes==(1,2,3) and x.ndim==4 and not args and len(kwargs)==1
            return original(x.flatten(1),dim=1)
        torch.Tensor.any=reduce_any
if __name__=='__main__':
    adapt()
    runpy.run_path(sys.argv[1] if len(sys.argv)>1 else 'compact_tree.py',run_name='__main__')
