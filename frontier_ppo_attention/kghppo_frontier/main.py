#!/usr/bin/env python3
"""Frontier knowledge, attention and hypernetwork-fused hierarchical PPO."""
import argparse
import csv
import json
import math
import time
from collections import deque
from contextlib import ExitStack
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import torch

from ppo_agent import HighLevelAgent,FrozenPPOController
from sim2d_env import Sim2DEnv,IdealSubgoalExecutor,SCENARIOS,make_layout,export_world
from util import (OnlineOccupancyMap,ContinuousSubgoalSpace,SubgoalProgress,FrontierKnowledge,
                  empty_knowledge,high_state,HIGH_SPEC,subgoal_reach_radius,subgoal_switch_event)

ROOT=Path(__file__).resolve().parent
BUNDLE_ROOT=ROOT.parent
DEFAULT_LOW=BUNDLE_ROOT/'models/step_180000.pt'
OUTCOMES=('success','collision','timeout','invalid_subgoal')
TRACE_FIELDS=('scenario','seed','high_decision','executor','sampled_x','sampled_y','proposed_x','proposed_y','selected_x','selected_y',
              'world_x','world_y','alpha','preference','floor','knowledge_available','knowledge_reason',
              'proposal_invalid_reason','safety_corrected','correction_distance','invalid_reason',
              'duration','equivalent_low_steps','reason','r_arrival','r_step','r_dist','r_collision','r_invalid','reward')


def reset_episode(env,mapping,kind,seed):
    env.reset(kind,seed);env.seed=seed
    if not OnlineOccupancyMap.inside(np.array([env.position,env.goal_xy])).all():
        raise ValueError('Task outside fixed map [-6,6)x[-6,6)')
    mapping.reset();mapping.observe(env.ranges,env.position,env.yaw)
    if env.info['outcome']!='running':raise ValueError('Task starts in a terminal state')
    env.goal_seen=env.goal_near=False
    if env.show_memory:
        env.info.update(observed_map=mapping,teacher_frontiers=np.empty((0,2)),teacher_path=np.empty((0,2)),
                        teacher_point=np.empty((0,2)),proposal_point=np.empty((0,2)))
    env.refresh()


class PPOExecutor:
    name='ppo'
    def __init__(self,controller):self.controller=controller

    def execute(self,env,subgoal,mapping,space,exact=False):
        low=env.low_state()
        progress=SubgoalProgress(float(low[362])*5*math.sqrt(2),float(low[363])*math.pi,
                                subgoal_reach_radius(env.info['distance'],exact),env.v_max,env.w_max)
        elapsed=0.
        display={key:env.info[key] for key in ('proposal_point','teacher_point','teacher_frontiers','teacher_path',
                                              'alpha','preference','floor','knowledge_available','knowledge_reason',
                                              'proposal_invalid_reason','safety_corrected','correction_distance')
                 if key in env.info} if env.show_memory else {}
        for steps in range(1,env.timeout_steps-env.steps+1):
            final,terminated,truncated,info=env.step(self.controller.action(low))
            mapping.observe(env.ranges,env.position,env.yaw)
            low=env.low_state();elapsed+=info['sim_duration']
            reason=progress.update(float(low[362])*5*math.sqrt(2),float(low[363])*math.pi,elapsed)
            event=subgoal_switch_event(env,space,exact)
            if event!='running':reason=event
            if info['outcome']!='running':reason=info['outcome']
            env.info.update(segment_elapsed=elapsed,segment_steps=steps,subgoal_reason=reason,
                            no_progress_time=elapsed-progress.last_progress,segment_time_limit=progress.limit)
            if env.show_memory:env.info.update(display,observed_map=mapping)
            env.refresh()
            if reason!='running':break
        return dict(duration=elapsed,equivalent_low_steps=float(steps),reason=reason)



def run_segment(agent,env,space,mapping,executor,observe,decisions,deterministic=False):
    state=high_state(mapping,env.position,env.yaw,env.goal_xy,env.ranges)
    knowledge=observe(state)
    sample=agent.select_action(state,knowledge,decisions,deterministic)
    proposed=space.enforce_minimum(sample['proposal'],env.info['distance'])
    selected=proposed.copy()
    proposal_invalid_reason=space.invalid_reason(proposed,state)
    invalid_reason=proposal_invalid_reason
    safety_corrected=bool(invalid_reason and knowledge['available'])
    if safety_corrected:
        selected=space.correct_towards_teacher(proposed,state,knowledge['action'])
        invalid_reason=''
    correction_distance=float(np.linalg.norm(selected-proposed))
    world=space.to_world(selected,state['robot'])
    before=env.astar_distance()
    alpha,preference,available=map(float,sample['guidance'])
    if env.show_memory:
        env.info.update(proposal_point=space.to_world(sample['proposal'],state['robot'])[None],
                        teacher_point=space.to_world(knowledge['action'],state['robot'])[None] if available else np.empty((0,2)),
                        teacher_frontiers=knowledge['view']['frontiers'],teacher_path=knowledge['view']['path'],
                        alpha=alpha,preference=preference,floor=sample['floor'],knowledge_available=bool(available),
                        knowledge_reason=knowledge['reason'],proposal_invalid_reason=proposal_invalid_reason,
                        safety_corrected=safety_corrected,correction_distance=correction_distance)
    if invalid_reason:
        env.stop();env.info.update(outcome='invalid_subgoal',reached=False,collision=False,timeout=False)
        motion=dict(duration=0.,equivalent_low_steps=0.,reason='invalid_subgoal')
    else:
        exact=float(np.linalg.norm(world-env.goal_xy))<.1
        env.goal_seen|=space.goal_is_safe(env.state);env.goal_near|=env.info['distance']<.5
        env.set_subgoal(world)
        motion=executor.execute(env,world,mapping,space,exact)
    info=env.info
    parts=dict(r_arrival=100. if info['reached'] else 0.,r_step=-1.,r_dist=5.*(before-env.astar_distance()),
               r_collision=-100. if info['collision'] else 0.,r_invalid=-100. if invalid_reason else 0.)
    reward=float(sum(parts.values()))
    next_state=high_state(mapping,env.position,env.yaw,env.goal_xy,env.ranges)
    terminated=info['outcome'] in ('success','collision','invalid_subgoal');truncated=info['timeout']
    record=dict(executor=executor.name,sampled_x=float(sample['proposal'][0]),sampled_y=float(sample['proposal'][1]),
                proposed_x=float(proposed[0]),proposed_y=float(proposed[1]),
                selected_x=float(selected[0]),selected_y=float(selected[1]),world_x=float(world[0]),world_y=float(world[1]),
                alpha=alpha,preference=preference,floor=sample['floor'],knowledge_available=bool(available),
                knowledge_reason=knowledge['reason'],proposal_invalid_reason=proposal_invalid_reason,
                safety_corrected=safety_corrected,correction_distance=correction_distance,
                invalid_reason=invalid_reason,reward=reward,**motion,**parts)
    env.info.update(record,segment_reward=reward,segment_steps=motion['equivalent_low_steps'],
                    segment_elapsed=motion['duration'],subgoal_reason=motion['reason'],action_valid=not invalid_reason)
    if env.show_memory:
        env.info.update(observed_map=mapping,proposal_point=space.to_world(sample['proposal'],state['robot'])[None],teacher_frontiers=knowledge['view']['frontiers'],
                        teacher_path=knowledge['view']['path'],
                        teacher_point=space.to_world(knowledge['action'],state['robot'])[None] if available else np.empty((0,2)))
    env.refresh()
    transition=dict(state=state,next_state=next_state,raw_action=sample['raw_action'],log_prob=sample['log_prob'],
                    floor=sample['floor'],knowledge=knowledge,guidance=sample['guidance'],reward=reward,
                    terminated=terminated,truncated=truncated)
    return transition,record


def evaluate(agent,env,space,config,executor,observe,decisions,suite='validation',trace=None):
    mapping=OnlineOccupancyMap(env.scan_angle_min,env.scan_angle_increment);rows=[]
    count=100 if suite=='test' else config['eval_episodes']
    for i in range(count):
        kind=SCENARIOS[i%5] if config['scenario']=='all' else config['scenario']
        seed=(5000000 if suite=='validation' else 7000000)+i
        reset_episode(env,mapping,kind,seed)
        reward=0.;records=[]
        while True:
            t,r=run_segment(agent,env,space,mapping,executor,observe,decisions,True)
            reward+=t['reward'];records.append(r)
            if trace is not None:trace.writerow(dict(r,scenario=kind,seed=seed,high_decision=len(records)))
            if t['terminated'] or t['truncated']:break
        reference=env.initial_distance if isinstance(env,Sim2DEnv) else None
        spl=min(1.,reference/max(reference,env.path_length)) if reference is not None and reference>0 and env.info['reached'] else 0. if reference is not None else None
        rows.append(dict(policy='fused',evaluation_protocol='safe_waypoints_v2',executor=executor.name,
                         scenario=kind,seed=seed,outcome=env.info['outcome'],high_decisions=len(records),
                         duration=sum(r['duration'] for r in records),equivalent_low_steps=sum(r['equivalent_low_steps'] for r in records),
                         distance=env.info['distance'],path_length=env.path_length,reference_distance=reference,spl=spl,reward=reward,
                         alpha=float(np.mean([r['alpha'] for r in records])),
                         invalid_proposals=sum(bool(r['proposal_invalid_reason']) for r in records),
                         safety_corrections=sum(r['safety_corrected'] for r in records),
                         correction_distance=sum(r['correction_distance'] for r in records)))
    rates={name:sum(r['outcome']==name for r in rows)/count for name in OUTCOMES}
    diagnostic=' diagnostic_v1=True' if config.get('diagnostic_v1',False) else ''
    print(('eval policy=fused executor=ppo protocol=safe_waypoints_v2'+diagnostic+
           ' episodes={} success={:.1%} collision={:.1%} timeout={:.1%} invalid_subgoal={:.1%}').format(count,*[rates[k] for k in OUTCOMES]),flush=True)
    return rates,rows


def write_rows(path,rows):
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)


def save_evaluate(agent,env,space,config,executor,observe,counters,outcomes,run_dir,records,writer,final):
    step=counters['high_decisions'];counters['recent_outcomes']=list(outcomes)
    path=run_dir/'high_{:06d}.pt'.format(step);agent.save(path,counters)
    if final:agent.save(run_dir/'last.pt',counters)
    row=dict(checkpoint=path.name,high_decisions=step,updates=agent.updates,policy='fused',evaluation_protocol='safe_waypoints_v2',ppo_eval_episodes=0,
             success_rate=None,collision_rate=None,timeout_rate=None,invalid_subgoal_rate=None,spl=None,
             proposal_invalid_rate=None,safety_correction_rate=None,mean_correction_distance=None,
             guidance_floor=agent.guidance_floor(step))
    records.append(row);write_rows(run_dir/'checkpoint_metrics.csv',records)
    started=time.perf_counter()
    rates,rows=evaluate(agent,env,space,config,executor,observe,step)
    counters['eval_seconds']+=time.perf_counter()-started
    row.update(ppo_eval_episodes=len(rows),spl=float(np.mean([r['spl'] for r in rows])),
               proposal_invalid_rate=sum(r['invalid_proposals'] for r in rows)/sum(r['high_decisions'] for r in rows),
               safety_correction_rate=sum(r['safety_corrections'] for r in rows)/sum(r['high_decisions'] for r in rows),
               mean_correction_distance=sum(r['correction_distance'] for r in rows)/sum(r['high_decisions'] for r in rows),
               **{name+'_rate':value for name,value in rates.items()})
    records.sort(key=lambda r:(r['success_rate'] if r['ppo_eval_episodes'] else -1.,r['spl'] if r['ppo_eval_episodes'] else -1.,r['high_decisions']),reverse=True)
    write_rows(run_dir/'checkpoint_metrics.csv',records);write_rows(run_dir/'ppo_tasks_high_{:06d}.csv'.format(step),rows)
    writer.add_scalars('eval/outcome_rate',rates,step);writer.add_scalar('eval/spl',row['spl'],step)
    agent.save(path,counters)
    if final:agent.save(run_dir/'last.pt',counters)
    (run_dir/'progress.json').write_text(json.dumps(dict(counters,updates=agent.updates),indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('train','eval'),default='train')
    parser.add_argument('--backend',choices=('sim2d','gazebo'),default='sim2d')
    parser.add_argument('--train-executor',choices=('ideal','ppo'),default=None,
                        help='Training executor (default: ideal; resume keeps the saved executor). Evaluation always uses PPO.')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--guidance',choices=('on','off'),default='on')
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--low-checkpoint',type=Path)
    parser.add_argument('--robot-profile',type=Path,default=ROOT/'robot_profile.json')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'runs')
    parser.add_argument('--max-high-decisions',type=int,default=200000)
    parser.add_argument('--eval-interval-high',type=int,default=10000)
    parser.add_argument('--eval-episodes',type=int,default=20)
    parser.add_argument('--eval-suite',choices=('validation','test'),default='validation')
    parser.add_argument('--scenario',choices=('all',)+SCENARIOS,default='all')
    parser.add_argument('--seed',type=int,default=3)
    parser.add_argument('--timeout-steps',type=int,default=800)
    parser.add_argument('--render',choices=('on','off'),default='off')
    parser.add_argument('--trace',choices=('on','off'),default='off')
    parser.add_argument('--horizon',type=int,default=256)
    parser.add_argument('--batch-size',type=int,default=64)
    parser.add_argument('--epochs',type=int,default=10)
    parser.add_argument('--actor-lr',type=float,default=3e-4)
    parser.add_argument('--critic-lr',type=float,default=3e-4)
    parser.add_argument('--gamma',type=float,default=.99)
    parser.add_argument('--gae-lambda',type=float,default=.95)
    parser.add_argument('--clip-ratio',type=float,default=.2)
    parser.add_argument('--max-grad-norm',type=float,default=.5)
    parser.add_argument('--guidance-floor-initial',type=float,default=.8)
    parser.add_argument('--guidance-floor-steps',type=int,default=10000)
    parser.add_argument('--imitation-coef',type=float,default=1.)
    parser.add_argument('--attention-prior-scale',type=float,default=1.)
    parser.add_argument('--initial-log-std',type=float,default=-3.)
    parser.add_argument('--frontier-weights',type=float,nargs=3,default=(1.,1.,1.))
    parser.add_argument('--teacher-min-progress',type=float,default=.05)
    parser.add_argument('--robot-model-name',default='turtlebot3')
    parser.add_argument('--sensor-timeout',type=float,default=10.)
    parser.add_argument('--start',type=float,nargs=2)
    parser.add_argument('--goal',type=float,nargs=2)
    parser.add_argument('--yaw',type=float,default=180.)
    parser.add_argument('--export-world',type=Path)
    parser.add_argument('--scenario-seed',type=int,default=3)
    args=parser.parse_args();profile=json.loads(args.robot_profile.read_text())
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False) if args.checkpoint else None
    if saved is not None:
        if (saved.get('algorithm')!='FRONTIER_PPO_ATTENTION' or saved['version'] not in (1,2)
                or saved['input_spec']!=HIGH_SPEC or saved['map_config']!=OnlineOccupancyMap.config):
            parser.error('Requires FRONTIER_PPO_ATTENTION v2 (v1 only for diagnostic evaluation); no TD3/DDQN migration')
        if args.mode=='train' and saved['version']!=2:
            parser.error('Version-1 checkpoints are diagnostic evaluation only; train the version-2 policy from scratch')
        if saved['robot_profile']!=profile:parser.error('Robot profile differs from checkpoint')
        if args.mode=='train':
            for key in ('seed','scenario','timeout_steps','guidance','eval_episodes'):
                if getattr(args,key)!=saved['config'][key]:parser.error('Resume requires unchanged --'+key.replace('_','-'))
        for key in ('horizon','batch_size','epochs','actor_lr','critic_lr','gamma','gae_lambda','clip_ratio','max_grad_norm',
                    'guidance_floor_initial','guidance_floor_steps','imitation_coef','attention_prior_scale','initial_log_std',
                    'frontier_weights','teacher_min_progress','guidance'):
            setattr(args,key,saved['config'][key])
    saved_executor=saved['config'].get('train_executor','ppo') if saved is not None else None
    if saved is not None and args.mode=='train' and args.train_executor is not None and args.train_executor!=saved_executor:
        parser.error('Resume requires the saved training executor; start a new run to change executor')
    if args.train_executor is None:args.train_executor=saved_executor if saved is not None else 'ideal'
    saved_low = (BUNDLE_ROOT / saved['config']['low_checkpoint']).resolve() if saved is not None else DEFAULT_LOW
    low_checkpoint = args.low_checkpoint.resolve() if args.low_checkpoint is not None else saved_low
    if saved is not None and args.mode=='train' and low_checkpoint != saved_low:
        parser.error('Resume requires the same frozen low checkpoint')
    for key in ('max_high_decisions','eval_interval_high','eval_episodes','timeout_steps','horizon','batch_size','epochs',
                'actor_lr','critic_lr','max_grad_norm','guidance_floor_steps','sensor_timeout'):
        if not np.isfinite(getattr(args,key)) or getattr(args,key)<=0:parser.error('Invalid '+key)
    if args.batch_size>args.horizon:parser.error('batch-size must not exceed horizon')
    if not 0<=args.gamma<=1 or not 0<=args.gae_lambda<=1 or not 0<args.clip_ratio<1:parser.error('Invalid PPO discount/lambda/clip')
    if not np.isfinite(args.guidance_floor_initial) or not 0<=args.guidance_floor_initial<=1:parser.error('Invalid guidance floor')
    for key in ('imitation_coef','attention_prior_scale','teacher_min_progress'):
        if not np.isfinite(getattr(args,key)) or getattr(args,key)<0:parser.error('Invalid '+key)
    if not np.isfinite(args.initial_log_std):parser.error('Invalid initial-log-std')
    if not np.isfinite(args.frontier_weights).all() or min(args.frontier_weights)<0 or sum(args.frontier_weights)<=0:parser.error('Invalid Frontier weights')
    for key in ('v_max','w_max','action_duration'):
        if not np.isfinite(profile[key]) or profile[key]<=0:parser.error('Invalid profile '+key)
    if (profile['scan_beams']!=360 or profile['scan_max']!=3.5 or profile['sensor_offset']!=-.032 or profile['collision_radius']!=.105
            or not np.isfinite([profile['scan_angle_min'],profile['scan_angle_increment']]).all()
            or not math.isclose(abs(profile['scan_angle_increment'])*359,2*math.pi,abs_tol=.05)):
        parser.error('Incompatible LiDAR/collision profile')
    if args.seed<0 or args.scenario_seed<0:parser.error('Seeds must be nonnegative')
    if (args.start is None)!=(args.goal is None) or not np.isfinite([args.yaw]+(args.start or [])+(args.goal or [])).all():parser.error('Invalid route')
    if args.start is not None and (args.start==args.goal or not OnlineOccupancyMap.inside(np.array([args.start,args.goal])).all()):parser.error('Invalid fixed route')
    if args.export_world:
        if args.scenario=='all':parser.error('Export requires a single scenario')
        start,goal,yaw=export_world(args.export_world,args.scenario,args.scenario_seed)
        print('world={} start={} goal={} yaw={}'.format(args.export_world.resolve(),start.tolist(),goal.tolist(),math.degrees(yaw)));return
    if args.mode=='train' and (args.backend!='sim2d' or args.eval_suite!='validation'):parser.error('Training requires Sim2D and validation suite')
    if args.mode=='eval' and saved is None:parser.error('Evaluation requires a high checkpoint')
    if args.backend=='gazebo' and args.start is None and args.scenario=='all':parser.error('Gazebo requires a fixed route or single scenario')
    if args.backend=='sim2d' and args.start is not None:parser.error('Explicit route requires Gazebo')
    if args.device=='cuda' and not torch.cuda.is_available():parser.error('CUDA unavailable; select cpu')
    config={key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()}
    config['low_checkpoint'] = str(low_checkpoint.relative_to(BUNDLE_ROOT) if BUNDLE_ROOT in low_checkpoint.parents else low_checkpoint)
    config['diagnostic_v1']=bool(saved is not None and saved['version']==1)
    np.random.seed(args.seed);torch.manual_seed(args.seed);torch.set_num_threads(1)
    agent=HighLevelAgent(config,profile)
    counters=dict(high_decisions=0,episodes=0,tasks=0,recent_outcomes=[],sampling_seconds=0.,update_seconds=0.,eval_seconds=0.,
                  invalid_proposals=0,safety_corrections=0,correction_distance=0.)
    if saved is not None and args.mode=='train':counters=dict(saved['counters'])
    if args.mode=='train' and counters['high_decisions']>=args.max_high_decisions:parser.error('Budget must exceed restored count')
    controller=FrozenPPOController(low_checkpoint,profile,args.device);eval_executor=PPOExecutor(controller)
    executor=(IdealSubgoalExecutor(.75*profile['v_max'],(2./3.)*profile['w_max'],.2,profile['collision_radius'])
              if args.train_executor=='ideal' else eval_executor)
    if saved is not None:
        if args.mode=='train':agent.restore(saved)
        else:
            for name in ('actor','fusion','value'):getattr(agent,name).load_state_dict(saved[name])
    space=ContinuousSubgoalSpace(profile['scan_angle_min'],profile['scan_angle_increment'])
    observe=FrontierKnowledge(profile,space,args.frontier_weights,args.teacher_min_progress).observe if args.guidance=='on' else lambda state:empty_knowledge()
    with ExitStack() as resources:
        if args.backend=='sim2d':env=Sim2DEnv(profile,args.timeout_steps,args.render=='on')
        else:
            import rospy
            from turtlebot3_env import HighGazeboEnv
            rospy.init_node('frontier_ppo',anonymous=True)
            if args.start is None:_,start,goal,yaw=make_layout(args.scenario,args.scenario_seed)
            else:start,goal,yaw=args.start,args.goal,math.radians(args.yaw)
            env=HighGazeboEnv(profile,start,goal,yaw,args.timeout_steps,args.robot_model_name,args.sensor_timeout)
        resources.callback(env.close);env.show_memory=args.backend=='sim2d' and args.render=='on'
        if args.mode=='eval':
            args.output_dir.mkdir(parents=True,exist_ok=True);stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            trace=None
            if args.trace=='on':
                handle=resources.enter_context((args.output_dir/('evaluation_segments_'+stamp+'.csv')).open('w',newline=''))
                trace=csv.DictWriter(handle,fieldnames=TRACE_FIELDS);trace.writeheader()
            step=saved['counters']['high_decisions']
            rates,rows=evaluate(agent,env,space,config,eval_executor,observe,step,args.eval_suite,trace)
            write_rows(args.output_dir/('evaluation_tasks_'+stamp+'.csv'),rows)
            write_rows(args.output_dir/('evaluation_summary_'+stamp+'.csv'),[dict(checkpoint=str(args.checkpoint),
                       checkpoint_version=saved['version'],evaluation_protocol='safe_waypoints_v2',
                       diagnostic_v1=config['diagnostic_v1'],high_decisions=step,**rates)])
            return
        from torch.utils.tensorboard import SummaryWriter
        run_dir=args.output_dir/('frontier_ppo_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));run_dir.mkdir(parents=True)
        writer=resources.enter_context(SummaryWriter(str(run_dir)))
        (run_dir/'config.json').write_text(json.dumps(config,indent=2)+'\n')
        trace=None
        if args.trace=='on':
            handle=resources.enter_context((run_dir/'segments.csv').open('w',newline=''))
            trace=csv.DictWriter(handle,fieldnames=TRACE_FIELDS);trace.writeheader()
        eval_env=Sim2DEnv(profile,args.timeout_steps,False);eval_env.show_memory=False;resources.callback(eval_env.close)
        mapping=OnlineOccupancyMap(env.scan_angle_min,env.scan_angle_increment)
        outcomes=deque(counters['recent_outcomes'],maxlen=100);records=[];needs_reset=True
        while counters['high_decisions']<args.max_high_decisions:
            if needs_reset:
                kind=SCENARIOS[counters['tasks']%5] if args.scenario=='all' else args.scenario
                reset_episode(env,mapping,kind,args.seed+counters['tasks']);counters['tasks']+=1
                episode_reward=0.
            n=counters['high_decisions'];tick=time.perf_counter()
            transition,record=run_segment(agent,env,space,mapping,executor,observe,n)
            counters['sampling_seconds']+=time.perf_counter()-tick;counters['high_decisions']+=1
            counters['invalid_proposals']+=bool(record['proposal_invalid_reason'])
            counters['safety_corrections']+=record['safety_corrected'];counters['correction_distance']+=record['correction_distance']
            step=counters['high_decisions'];final=step==args.max_high_decisions
            if final and not (transition['terminated'] or transition['truncated']):transition['truncated']=True
            agent.buffer.add(**transition);episode_reward+=transition['reward']
            if trace is not None:trace.writerow(dict(record,scenario=env.kind,seed=env.seed,high_decision=step))
            needs_reset=env.info['outcome']!='running'
            if needs_reset:
                counters['episodes']+=1;outcomes.append(env.info['outcome'])
                writer.add_scalar('episode/reward',episode_reward,counters['episodes'])
                writer.add_scalars('episode/outcome_rate_100',{name:outcomes.count(name)/len(outcomes) for name in OUTCOMES},counters['episodes'])
            if agent.buffer.size==args.horizon or (final and agent.buffer.size):
                tick=time.perf_counter();result=agent.update();counters['update_seconds']+=time.perf_counter()-tick
                writer.add_scalars('optimization/loss',result['loss'],step);writer.add_scalars('guidance/weights',result['guidance'],step)
            if step%args.eval_interval_high==0 or final:
                save_evaluate(agent,eval_env,space,config,eval_executor,observe,counters,outcomes,run_dir,records,writer,final)
        (run_dir/'timing.json').write_text(json.dumps(counters,indent=2)+'\n')


if __name__=='__main__':main()
