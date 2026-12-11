"""Bounded fixed-data fit including route/near-wall states; not navigation performance."""
import argparse
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from util import OnlineOccupancyMap,ContinuousSubgoalSpace,FrontierTeacher,high_state,state_tensors,action_from_parameters
from sim2d_env import Sim2DEnv,SCENARIOS,IdealSubgoalExecutor
from ppo_agent import HighLevelAgent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=2000)
    parser.add_argument('--output',type=Path,default=ROOT/'tests/imitation_result.json')
    args=parser.parse_args()
    if not 1<=args.steps<=2000:parser.error('steps must be in [1,2000]')
    torch.set_num_threads(1);torch.manual_seed(3)
    profile=json.loads((ROOT/'robot_profile.json').read_text())
    env=Sim2DEnv(profile);env.show_memory=False
    space=ContinuousSubgoalSpace(env.scan_angle_min,env.scan_angle_increment)
    teacher=FrontierTeacher();mapping=OnlineOccupancyMap(env.scan_angle_min,env.scan_angle_increment)
    executor=IdealSubgoalExecutor(.15,1.);pool=[]
    for i in range(80):
        seed=9100000+i;kind=SCENARIOS[i%5]
        env.reset(kind,seed);mapping.reset();mapping.observe(env.ranges,env.position,env.yaw)
        for segment in range(3):
            state=high_state(mapping,env.position,env.yaw,env.goal_xy,env.ranges)
            recommendation=teacher.recommend(state,space)
            if not recommendation.valid:break
            pool.append(dict(state=state,label=recommendation.action.copy(),scenario=kind,seed=seed,
                             segment=segment,min_scan=float(state['scan'].min())))
            point=space.to_world(recommendation.action*3.5,state['robot'])
            env.set_subgoal(point);executor.execute(env,point,mapping)
            if env.info['outcome']!='running':break
    # Fixed task pool and deterministic selection, with genuine intermediate states.
    selected=[]
    for indices,limit in (([i for i,s in enumerate(pool) if s['min_scan']<.45],24),
                          ([i for i,s in enumerate(pool) if s['segment']>0],24),
                          ([i for i,s in enumerate(pool) if s['segment']==0],16),
                          (list(range(len(pool))),64)):
        fresh=[i for i in indices if i not in selected]
        selected.extend(fresh[:min(limit,64-len(selected))])
    if len(selected)<64:raise RuntimeError('Fixed dataset supplied only {} valid teachers'.format(len(selected)))
    samples=[pool[i] for i in selected];labels=torch.tensor(np.array([s['label'] for s in samples]))
    states=state_tensors({key:np.stack([s['state'][key] for s in samples]) for key in ('map','scan','robot')},'cpu')
    agent=HighLevelAgent(dict(device='cpu',guidance='on',high_actor_lr=1e-4,high_critic_lr=1e-4,
                              replay_capacity=64,demo_replay_ratio=.25,imitation_initial=.5,imitation_final=.1,
                              teacher_demo_decisions=50000),profile)
    batch=dict(states=states,teacher_actions=labels,teacher_valid=torch.ones(64,dtype=torch.bool))
    def metrics():
        with torch.no_grad():
            pred=action_from_parameters(agent.actor(*states),states[2]).numpy()*3.5
        truth=labels.numpy()*3.5;errors=np.linalg.norm(pred-truth,axis=-1)
        angular=np.abs((np.arctan2(pred[:,1],pred[:,0])-np.arctan2(truth[:,1],truth[:,0])+np.pi)%(2*np.pi)-np.pi)*180/np.pi
        safe=sum(bool(space.is_safe(point,s['state']['scan'])[0]) for point,s in zip(pred,samples))
        return dict(mean_error_m=float(errors.mean()),median_error_m=float(np.median(errors)),
                    p95_error_m=float(np.percentile(errors,95)),max_error_m=float(errors.max()),
                    mean_angle_error_deg=float(angular.mean()),safe_proposals=safe,finite=bool(np.isfinite(pred).all()))
    initial=metrics();started=time.perf_counter()
    with patch.object(agent.critic.q1,'forward',side_effect=AssertionError('RL entered pure-BC fitting')):
        for step in range(args.steps):
            objective=agent.actor_objective(batch,1.)
            agent.actor_optimizer.zero_grad(set_to_none=True);objective['loss'].backward()
            torch.nn.utils.clip_grad_norm_(agent.actor.parameters(),.5);agent.actor_optimizer.step()
            if (step+1)%500==0:print(json.dumps(dict(update=step+1,**metrics())),flush=True)
    final=metrics()
    passed=final['mean_error_m']<=.1 and final['p95_error_m']<=.25 and final['safe_proposals']>=63
    report=dict(version=3,actor_objective='0.5*(normalized radial MSE + 1-cosine); no RL',
                samples=64,fixed_tasks=80,pool_samples=len(pool),updates=args.steps,device='cpu',initial=initial,final=final,
                fit_acceptance_passed=passed,wall_seconds=time.perf_counter()-started,
                route_samples=sum(s['segment']>0 for s in samples),near_wall_samples=sum(s['min_scan']<.45 for s in samples),
                tasks=[{k:v for k,v in s.items() if k not in ('state','label')} for s in samples],
                note='Fixed-data supervised fit only; not held-out performance or navigation success')
    args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='tasks'},indent=2))
    env.close()


if __name__=='__main__':main()
