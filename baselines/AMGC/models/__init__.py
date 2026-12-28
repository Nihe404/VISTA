from baselines.AMGC.utils.registry import MODEL_REGISTRY
from baselines.AMGC.utils.misc import scandir
import importlib
from copy import deepcopy
from os import path as osp

__all__ = ['build_model']

                                                          
                                                                                        
model_folder = osp.dirname(osp.abspath(__file__))
model_filenames = [osp.splitext(osp.basename(v))[0] for v in scandir(model_folder) if v.endswith('.py')]
                              
_model_modules = [importlib.import_module(f'baselines.AMGC.models.{file_name}') for file_name in model_filenames]

def build_model(args):
                                
         
                                                   
                                         
       
                                
    model = MODEL_REGISTRY.get(args.method)(args)
    print(f'Model [{model.__class__.__name__}] is created.')
    return model
