from baselines.AMGC.utils.registry import TRAIN_REGISTRY
from baselines.AMGC.utils.misc import scandir
import importlib
from copy import deepcopy
from os import path as osp

__all__ = ['pre_train']

                                                          
                                                                                        
model_folder = osp.dirname(osp.abspath(__file__))
model_filenames = [osp.splitext(osp.basename(v))[0] for v in scandir(model_folder) if v.endswith('.py')]
                              
_model_modules = [importlib.import_module(f'baselines.AMGC.trains.{file_name}') for file_name in model_filenames]

def pre_train(args):
                                
         
                                                   
                                         
       
    if args.method in ['GCN', 'GAT', 'GraphSAGE']:
        train_func = TRAIN_REGISTRY.get("Train_base_gnn")
    else:
        opt = deepcopy(vars(args))
        train_func = TRAIN_REGISTRY.get("Train_"+ opt['method'])
    print(f'Function [{train_func.__name__}] is created.')
    return train_func
