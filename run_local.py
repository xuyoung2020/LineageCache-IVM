"""Run one study with local resources. For the offline evidence check use verify.py."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CHOICES = {
    'r6-e1':'exp1',
    'r6-e2':'exp2',
    'r6-high':'exp2',
    'legacy-e1':'exp1_prefixbatch_ivm_end_to_end_and_cross_model',
    'legacy-e2':'exp2_mechanisms_ablations_and_systems_laws',
}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiment', choices=CHOICES)
    p.add_argument('--out',type=Path,required=True,help='New output directory')
    p.add_argument('--gpu',action='store_true',help='Use local GPU and three evaluation seeds. Default is simulated CPU smoke.')
    a=p.parse_args()
    if not __debug__:
        p.error('Use normal Python without optimization.')
    folder=a.out.resolve()
    if folder.exists() or folder.is_relative_to(ROOT/'src') or folder.is_relative_to(ROOT/'evidence'):
        p.error('Use a fresh output directory outside src and evidence.')
    for stem in ('fever','multitable'):
        if not (ROOT/'src'/'lineagecache_ivm'/'data'/f'real_prose_{stem}.sqlite').is_file():
            p.error('First run tools/prepare_data.py as described in README.md.')
    env=os.environ.copy()
    for key in ('VLLM_BASE_URL','LC_BASELINE_ISOLATION_PASSED','LC_IDENTICAL_INPUTS_VERIFIED','PYTHONOPTIMIZE','PYTHONPATH'):
        env.pop(key,None)
    env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_DO_NOT_TRACK='1',
               PYTHONDONTWRITEBYTECODE='1',VLLM_GPU_UTIL='0.78',VLLM_BLOCK_SIZE='16',
               VLLM_MAX_NUM_SEQS='32',VLLM_MAX_MODEL_LEN='8192')
    if a.gpu:
        required=['VLLM_MODEL_7B','BGE_MODEL_PATH']
        if a.experiment.startswith('legacy'):
            required.extend(['VLLM_MODEL_3B','HF_PROXY_MODEL'])
        for key in required:
            if not env.get(key) or not Path(env[key]).is_absolute() or not Path(env[key]).is_dir():
                p.error(f'Provide {key} as an absolute local model directory.')
    def invoke(*args):
        subprocess.run([sys.executable,'-B','-m',*args],cwd=ROOT,env=env,check=True)
    invoke('src.lineagecache_ivm.audit')
    invoke('unittest','discover','-s','tests','-t','.','-p','test_*.py')
    if a.experiment.startswith('r6-'):
        invoke('unittest','-v','tests.check_freshness')
    env.update(LC_BASELINE_ISOLATION_PASSED='1',LC_IDENTICAL_INPUTS_VERIFIED='1')
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'artifacts').mkdir()
    (folder/'raw_traces').mkdir()
    module='tools.high' if a.experiment=='r6-high' else 'src.lineagecache_ivm.main'
    invoke(module,'--experiment',CHOICES[a.experiment],
           '--seeds','3' if a.gpu else '1','--target','local' if a.gpu else 'cpu',
           '--execution','gpu' if a.gpu else 'cpu','--concurrency','6',
           '--run-dir',str(folder),*([] if a.gpu else ['--smoke']))

if __name__=='__main__':
    main()
