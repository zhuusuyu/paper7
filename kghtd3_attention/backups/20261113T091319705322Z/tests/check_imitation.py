"""Bounded Actor fit check, not a navigation success-rate experiment."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from util import (HighActor,OnlineOccupancyMap,ContinuousSubgoalSpace,FrontierTeacher,high_state,state_tensors,polar_to_cartesian)
from sim2d_env import Sim2DEnv,SCENARIOS
from ppo_agent import HighLevelAgent
from unittest.mock import patch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=500)
    parser.add_argument('--output',type=Path,default=ROOT/'tests/imitation_result.json')
    args=parser.parse_args()
    if not 1<=args.steps<=500:parser.error('steps must be in [1,500]')
    torch.set_num_threads(1);torch.manual_seed(3)
    profile=json.loads((ROOT/'robot_profile.json').read_text())
    env=Sim2DEnv(profile);env.show_memory=False
    space=ContinuousSubgoalSpace(env.scan_angle_min,env.scan_angle_increment)
    teacher=FrontierTeacher();mapping=OnlineOccupancyMap(env.scan_angle_min,env.scan_angle_increment)
    samples=[];labels=[];seeds=[]
    # A fixed finite dataset: no resampling until a favorable label appears.
    for i in range(80):
        seed=9100000+i;kind=SCENARIOS[i%5]
        env.reset(kind,seed);mapping.reset();mapping.observe(env.ranges,env.position,env.yaw)
        state=high_state(mapping,env.position,env.yaw,env.goal_xy,env.velocity)
        recommendation=teacher.recommend(state,space,env.ranges)
        if recommendation.valid:
            samples.append(state);labels.append(recommendation.action);seeds.append(dict(scenario=kind,seed=seed))
    if len(samples)<64:raise RuntimeError('Fixed dataset supplied only {} valid teachers'.format(len(samples)))
    valid_total=len(samples);samples=samples[:64];labels=torch.tensor(np.array(labels[:64]),dtype=torch.float32)
    states=state_tensors(dict(map=np.stack([s['map'] for s in samples]),robot=np.stack([s['robot'] for s in samples])),
                         'cpu',(profile['v_max'],profile['w_max']))
    agent=HighLevelAgent(dict(device='cpu',guidance='on',high_actor_lr=1e-4,high_critic_lr=1e-4,
                              replay_capacity=64,demo_replay_ratio=.25,imitation_initial=.5),profile)
    actor,optimizer=agent.actor,agent.actor_optimizer
    batch=dict(states=states,teacher_actions=labels,teacher_valid=torch.ones(64,dtype=torch.bool))
    def errors():
        with torch.no_grad():
            return (polar_to_cartesian(actor(*states),states[1])-labels).norm(dim=-1).numpy()*3.5
    initial=errors();started=time.perf_counter()
    with patch.object(agent.critic.q1,'forward',side_effect=AssertionError('RL entered pure-BC fitting')):
        for _ in range(args.steps):
            objective=agent.actor_objective(batch,1.)
            optimizer.zero_grad(set_to_none=True);objective['loss'].backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(),.5);optimizer.step()
    final=errors()
    report=dict(version=2,actor_objective='0.5*BC; RL branch forbidden',samples=64,fixed_tasks=80,valid_teacher_tasks=valid_total,updates=args.steps,device='cpu',
                initial_mean_error_m=float(initial.mean()),final_mean_error_m=float(final.mean()),
                final_median_error_m=float(np.median(final)),final_p95_error_m=float(np.percentile(final,95)),
                final_max_error_m=float(final.max()),finite=bool(np.isfinite(final).all()),
                wall_seconds=time.perf_counter()-started,tasks=seeds[:64],note='Supervised fit only; not navigation performance or TD3 convergence')
    args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='tasks'},indent=2))
    env.close()


if __name__=='__main__':main()
