"""Prepare benchmark embeddings and run the paper configurations."""
import argparse, hashlib, json, os, re, subprocess, sys, tempfile, zipfile, shlex
from pathlib import Path
MANIFEST=Path(__file__).with_name('paper_embeddings_manifest.json')
M=json.loads(MANIFEST.read_text(encoding='utf-8'))
CASES=M['configurations']

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def prepare(a):
    root=Path(a.repo).resolve(); root.mkdir(parents=True,exist_ok=True)
    if not (root/'DeepDP_TGMM.py').is_file(): raise SystemExit('DeepDP-TGMM repository not found: '+str(root))
    selected=[(k,c) for k,c in CASES.items() if (not a.case or k in a.case)]
    if not selected: raise SystemExit('No eligible case.')
    if a.case and set(a.case)-{k for k,c in selected}: raise SystemExit('Unknown or ineligible case.')
    with zipfile.ZipFile(a.zip) as z:
        # Reject duplicate ZIP members, missing files and changed pre-existing outputs.
        names=z.namelist()
        if len(set(names))!=len(names): raise SystemExit('Duplicate ZIP member names')
        plan=[]
        for k,c in selected:
            for f in c['public_files']:
                member=c['canonical_path']+'/'+f
                if member not in names: raise SystemExit('Missing ZIP member: '+member)
                dst=root/c['local_path']/f; expected=M['files'][member]['sha256']
                if dst.exists() and (not dst.is_file() or digest(dst)!=expected): raise SystemExit('Refusing to overwrite changed output: '+str(dst))
                plan.append((member,dst,expected))
        # Validate source bytes before extracting any new output.
        for member,dst,expected in plan:
            h=hashlib.sha256()
            with z.open(member) as src:
                for b in iter(lambda:src.read(2**20),b''):h.update(b)
            if h.hexdigest()!=expected: raise SystemExit('Unexpected SHA256: '+member)
        for member,dst,expected in plan:
            if dst.exists(): continue
            dst.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as tmp:
                temp=Path(tmp.name)
                try:
                    with z.open(member) as src:
                        for b in iter(lambda:src.read(2**20),b''):tmp.write(b)
                    tmp.close()
                    if digest(temp)!=expected: raise ValueError('Output SHA256 mismatch: '+str(dst))
                    if dst.exists(): raise FileExistsError(dst)
                    temp.replace(dst)
                finally:
                    if temp.exists():temp.unlink()
        for k,c in selected: print('READY',k,c['local_path'])
    print('PREPARE_OK',len(selected),'cases;',len(plan),'verified files')
    print('Embedding files verified.')

def metrics(text,split):
    marker='=== '+('TRAIN' if split=='train' else 'TEST')+' SPLIT EVALUATION ==='
    if marker not in text: raise ValueError('Missing final '+split+' evaluation')
    block=text.rsplit(marker,1)[-1].split('===',1)[0]
    out={}
    for key in ('ACC','NMI','ARI'):
        match=re.search(r'\b'+key+r'\s*\('+split+r'\)\s*:\s*([0-9.]+)',block)
        if not match: raise ValueError('Missing '+key+' for '+split)
        out[key]=float(match.group(1))
    match=re.search(r'Predicted Clusters\s*\('+split+r'(?:_K)?\)\s*:\s*(\d+)',block)
    if not match:raise ValueError('Missing K for '+split)
    out['K']=int(match.group(1));return out

def run(a):
    root=Path(a.repo).resolve(); entry=root/'DeepDP_TGMM.py';c=CASES[a.case]
    if not entry.is_file():raise SystemExit('DeepDP-TGMM repository not found: '+str(root))
    data=root/c['local_path']
    for name in c['public_files'][:4]:
        p=data/name
        if not p.is_file() or digest(p)!=M['files'][c['canonical_path']+'/'+name]['sha256']:raise SystemExit('Missing or altered embedding: '+str(p))
    py=Path(a.python).absolute() if a.python else Path(sys.executable)
    cmd=[str(py),str(entry),*c['historical_args'],'--dir',str(data),'--gpus',str(a.gpu),'--num-workers',str(a.workers),'--seed',str(a.seed)]
    print('CASE:',a.case,'PAPER SPLIT:',c['evaluation_split']);print('COMMAND:',shlex.join(cmd),flush=True)
    if a.dry_run:return
    if not py.is_file():raise SystemExit('Python not found: '+str(py))
    logdir=Path(a.logs).resolve()/a.case.replace('/','_')/f'seed_{a.seed}';logdir.mkdir(parents=True,exist_ok=True)
    log=logdir/'stdout.log'; report=logdir/'result.json'
    if log.exists() or report.exists():raise SystemExit('Run output already exists; choose another --logs folder or seed.')
    (logdir/'command.json').write_text(json.dumps(cmd,indent=2),encoding='utf-8')
    env=dict(os.environ,PYTHONUNBUFFERED='1')
    with log.open('w',encoding='utf-8') as f:
        p=subprocess.Popen(cmd,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',bufsize=1)
        for line in p.stdout:
            f.write(line)
            f.flush()
            if any(s in line for s in ('INTO SPLIT','INTO MERGE','Current number of clusters','New number of clusters K','split decisions has been made','Merging clusters','Suppressing clusters','Cluster Labels:','SPLIT EVALUATION','ACC (','NMI (','ARI (','Predicted Clusters','Finished training')):print(line.rstrip(),flush=True)
        code=p.wait()
    if code!=0:raise SystemExit(f'Run failed ({code}); inspect {log}')
    text=log.read_text(encoding='utf-8');both={s:metrics(text,s) for s in ('train','test')};chosen=both[c['evaluation_split']]
    result={'case':a.case,'seed':a.seed,'evaluation_split':c['evaluation_split'],'metrics':chosen,'both_splits':both,'paper_mean':c['paper_mean'],'difference_vs_paper_mean':{k:chosen[k]-c['paper_mean'][k] for k in chosen},'split_step_log_count':text.count('INTO SPLIT'),'merge_step_log_count':text.count('INTO MERGE'),'warning':'One new seed is not a historical mean. Logged entry into split/merge is not proof of accepted moves.'}
    report.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print('RUN_OK',json.dumps(result,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    s=sub.add_parser('prepare');s.add_argument('--zip',required=True);s.add_argument('--repo',required=True);s.add_argument('--case',choices=CASES,action='append');s.set_defaults(func=prepare)
    s=sub.add_parser('run');s.add_argument('--repo',required=True);s.add_argument('--python');s.add_argument('--case',choices=CASES,required=True);s.add_argument('--seed',type=int,required=True);s.add_argument('--gpu',type=int,default=0);s.add_argument('--workers',type=int,default=0);s.add_argument('--logs',default='outputs/paper_runs');s.add_argument('--dry-run',action='store_true');s.set_defaults(func=run)
    a=p.parse_args();a.func(a)
if __name__=='__main__':main()
