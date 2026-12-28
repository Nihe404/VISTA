from .autoencoder import run_dcrn, run_dfcn, run_sdcn
from .common import build_parser
from .configs import resolved_config
from .contrastive import run_coco, run_hsan, run_ragc
from .dgac import run_dgac
from .thesaurus import run_thesaurus


RUNNERS = {
    "SDCN": run_sdcn,
    "DFCN": run_dfcn,
    "DCRN": run_dcrn,
    "HSAN": run_hsan,
    "THESAURUS": run_thesaurus,
    "DGAC": run_dgac,
    "RAGC": run_ragc,
    "CoCo": run_coco,
}


def run(method):
    parser = build_parser(method)
    args = parser.parse_args()
    return RUNNERS[method](args, resolved_config(method, args))
