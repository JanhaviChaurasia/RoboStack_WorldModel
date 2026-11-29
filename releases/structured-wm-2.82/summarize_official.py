"""Read evaluator-written JSONs without modifying them."""
import argparse,json
from pathlib import Path
import numpy as np

def read(folder,n,seeds,planner):
    reports={}
    for p in Path(folder).glob('*.json'):
        r=json.loads(p.read_text()); ep=r.get('episodes')
        if not isinstance(ep,list) or len(ep)!=n:continue
        if r.get('split')!='val' or r.get('task',{}).get('horizon')!=1795 or r.get('task',{}).get('target_count')!=4:continue
        if planner=='structured':
            if r.get('kind')!='df' or r.get('config')!={'planner':'structured_frozen'}:continue
        elif r.get('kind')!='goal' or r.get('config')!={'candidates':16,'generate':16,'execute':1,'tau':.25}:continue
        k=int(r['sample_seed']); assert k not in reports,(folder,k)
        reports[k]=r
    assert set(reports)==set(seeds),(folder,list(reports))
    from assignment.training.data.signals import scene_split
    expected=[]; s=100000
    while len(expected)<n:
        if scene_split(s)=='val':expected.append(s)
        s+=1
    for k,r in reports.items():
        ep=r['episodes']; assert [x['scene_seed'] for x in ep]==expected
        assert all(0<=x['max_placed']<=4 for x in ep)
        assert abs(np.mean([x['max_placed'] for x in ep])-r['summary']['mean_max_placed'])<1e-9
    return reports

def stats(reports):
    ep=[x for r in reports.values() for x in r['episodes']]
    return dict(episodes=len(ep),mean_peak_boxes=float(np.mean([x['max_placed'] for x in ep])),mean_final_count=float(np.mean([x['final_count'] for x in ep])),mean_agent_s=float(np.mean([x['agent_s'] for x in ep])),reached={str(k):float(np.mean([x['max_placed']>=k for x in ep])) for k in range(1,5)},success=float(np.mean([x['success'] for x in ep])))

def main():
    p=argparse.ArgumentParser();p.add_argument('method');p.add_argument('baseline');p.add_argument('--scenes',type=int,default=300);p.add_argument('--seeds',type=int,nargs='+',default=[0,2,3]);p.add_argument('--timing-gate',action='store_true');p.add_argument('--archived-baseline',action='store_true');a=p.parse_args()
    m=read(a.method,a.scenes,a.seeds,'structured');b=read(a.baseline,a.scenes,a.seeds,'baseline')
    ms,bs=stats(m),stats(b); ratio=ms['mean_agent_s']/bs['mean_agent_s']
    result=dict(method=ms,baseline=bs,agent_s_ratio=ratio,archived_baseline=a.archived_baseline,per_seed={str(k):dict(method=stats({k:m[k]}),baseline=stats({k:b[k]})) for k in a.seeds})
    print(json.dumps(result,indent=2));print('[MEAN PEAK BOXES]',ms['mean_peak_boxes']);print('[AGENT TIME RATIO]',ratio)
    if a.archived_baseline:print('[NOTE] Archived baseline hardware/worker conditions must be verified before claiming official compute eligibility')
    if a.timing_gate:assert ratio<=3.,'Smoke timing exceeds 3x; investigate before full run'
if __name__=='__main__':main()
