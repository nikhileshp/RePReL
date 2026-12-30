"""Runs the authors' generalized_learning.py unchanged on Python 3.12: TensorFlow, pygraphviz,
pydot and bokeh, which GRL never calls, become empty modules. python main.py generalized_learning.py ..."""
# ruff: noqa
import sys,types,runpy,importlib.machinery,warnings
warnings.simplefilter("ignore")
class E(types.ModuleType):
    __path__=[]
    def __getattr__(s,n):
        if n.startswith("__"): raise AttributeError(n)
        if n=="is_tensor": return lambda x: False
        if n=="Tensor": return type("T",(),{})
        return object if n=="Sequence" else E(n)
    def __call__(s,*a,**k): return s
for n in ("tensorflow","tensorflow.keras","tensorflow.keras.utils"):
    sys.modules[n]=E(n); sys.modules[n].__spec__=importlib.machinery.ModuleSpec(n,None)
import importlib.abc
class F(importlib.abc.MetaPathFinder,importlib.abc.Loader):
    def find_spec(s,n,p=None,t=None):
        return importlib.machinery.ModuleSpec(n,s,is_package=True) if n.split(".")[0] in ("tensorflow","pygraphviz","pydot","bokeh") else None
    def create_module(s,spec): return E(spec.name)
    def exec_module(s,m): pass
sys.meta_path.append(F())
import yaml
_l=yaml.load; yaml.load=lambda s,Loader=yaml.FullLoader: _l(s,Loader)
if not hasattr(yaml,"YAMLLoadWarning"): yaml.YAMLLoadWarning=UserWarning
import os; sys.path.insert(0,os.getcwd())
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name="__main__")

