#!/usr/bin/env python3
"""Continuous high-level TD3, Frontier demonstrations, and frozen PPO execution."""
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
from util import (OnlineOccupancyMap,ContinuousSubgoalSpace,SubgoalProgress,FrontierTeacher,
                  TeacherRecommendation,high_state,HIGH_SPEC)

ROOT=Path(__file__).resolve().parent
DEFAULT_LOW=ROOT.parent/'kghppo_attention_v5/runs/attention_paper/step_180000.pt'
OUTCOMES=('success','collision','timeout','invalid_subgoal')
TRACE_FIELDS=('executor','scenario','seed','high_decision','behavior_source','student_collection','actor_proposal_safe',
              'teacher_execution_probability','guidance_factor','imitation_coefficient',
              'rl_weight',
              'teacher_queried','teacher_valid','teacher_reason','teacher_detail','teacher_fallback',
              'actor_x','actor_y','teacher_x','teacher_y','proposal_x','proposal_y','executed_x','executed_y',
              'action_valid','shortened','shortening_distance','proposal_world_x','proposal_world_y',
              'executed_world_x','executed_world_y','x_start','y_start','yaw_start','x_end','y_end','yaw_end',
              'duration','equivalent_low_steps','path_length','reason','r_arrival','r_collision','r_step','r_dist','r_invalid_subgoal','reward')


def reset_episode(env,space,mapping,kind,seed):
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
                                .1 if exact else .3,env.v_max,env.w_max)
        elapsed=0.
        for steps in range(1,env.timeout_steps-env.steps+1):
            final,terminated,truncated,info=env.step(self.controller.action(low))
            mapping.observe(env.ranges,env.position,env.yaw)
            low=env.low_state();elapsed+=info['sim_duration']
            reason=progress.update(float(low[362])*5*math.sqrt(2),float(low[363])*math.pi,elapsed)
            visible=space.goal_is_safe(final);near=info['distance']<.5
            if not exact:
                if visible and not env.goal_seen:reason='goal_visible'
                elif near and not env.goal_near:reason='goal_near'
            env.goal_seen|=visible;env.goal_near|=near
            if info['outcome']!='running':reason=info['outcome']
            env.info.update(segment_elapsed=elapsed,segment_steps=steps,subgoal_reason=reason,
                            no_progress_time=elapsed-progress.last_progress,segment_time_limit=progress.limit)
            if env.show_memory:env.info['observed_map']=mapping
            env.refresh()
            if reason!='running':break
        return dict(duration=elapsed,equivalent_low_steps=float(steps),reason=reason)


def run_segment(agent,env,space,mapping,executor,decisions,teacher=None,deterministic=False,teacher_only=False,student_collection=False):
    state=high_state(mapping,env.position,env.yaw,env.goal_xy,env.ranges)
    factor=0. if deterministic else agent.guidance_factor(decisions)
    queried=teacher_only or factor>0.
    recommendation=teacher.recommend(state,space) if queried else TeacherRecommendation.unavailable()
    actor=np.zeros(2,np.float32) if teacher_only else agent.select_action(state,deterministic or student_collection)
    probability=0. if student_collection else factor
    source='teacher' if teacher_only or (recommendation.valid and np.random.random()<probability) else 'student'
    proposal=recommendation.action.copy() if source=='teacher' else actor.copy()
    abstain=teacher_only and not recommendation.valid
    executed,valid,shortened=(np.zeros(2,np.float32),False,False) if abstain else space.project(proposal,state['scan'],env.info['distance'])
    proposal_world=space.to_world(proposal*space.radius,state['robot'])
    executed_world=space.to_world(executed,state['robot'])
    teacher_world=space.to_world(recommendation.action*space.radius,state['robot'])
    start,yaw_start,before,path_before=env.position.copy(),float(env.yaw),env.astar_distance(),env.path_length
    if abstain:
        env.info.update(outcome='teacher_abstain',reached=False,collision=False,timeout=False)
        env.stop();motion=dict(duration=0.,equivalent_low_steps=0.,reason='teacher_abstain')
    elif valid:
        exact=np.linalg.norm(executed_world-env.goal_xy)<.1
        env.goal_seen|=space.goal_is_safe(env.state);env.goal_near|=env.info['distance']<.5
        env.set_subgoal(executed_world)
        motion=executor.execute(env,executed_world,mapping,space,exact)
    else:
        env.info.update(outcome='invalid_subgoal',reached=False,collision=False,timeout=False)
        env.stop();motion=dict(duration=0.,equivalent_low_steps=0.,reason='invalid_subgoal')
    info=env.info;terminated=info['outcome'] in ('success','collision','invalid_subgoal','teacher_abstain');truncated=info['timeout']
    parts=dict(r_arrival=100. if info['reached'] else 0.,r_collision=-100. if info['collision'] else 0.,
               r_step=-.1*motion['equivalent_low_steps'],r_dist=5*(before-env.astar_distance()),r_invalid_subgoal=-100. if not valid and not abstain else 0.)
    reward=float(sum(parts.values()))
    next_state=high_state(mapping,env.position,env.yaw,env.goal_xy,env.ranges)
    record=dict(executor=executor.name,behavior_source=source,student_collection=student_collection,
                actor_proposal_safe=None if teacher_only else bool(space.is_safe(actor*space.radius,state['scan'])[0]),
                teacher_execution_probability=1. if teacher_only else probability,guidance_factor=factor,imitation_coefficient=agent.config['imitation_initial']*factor,
                rl_weight=0. if deterministic else 1.-factor,
                teacher_queried=queried,teacher_valid=recommendation.valid,teacher_reason=recommendation.reason,
                teacher_detail=recommendation.view['detail'],teacher_fallback=not teacher_only and not student_collection and factor>0. and not recommendation.valid,
                actor_x=None if teacher_only else float(actor[0]*3.5),actor_y=None if teacher_only else float(actor[1]*3.5),
                teacher_x=float(recommendation.action[0]*3.5),teacher_y=float(recommendation.action[1]*3.5),
                proposal_x=float(proposal[0]*3.5),proposal_y=float(proposal[1]*3.5),executed_x=float(executed[0]),executed_y=float(executed[1]),
                action_valid=valid,shortened=shortened,shortening_distance=float(np.linalg.norm(proposal*3.5)-np.linalg.norm(executed)) if valid else 0.,
                proposal_world_x=float(proposal_world[0]),proposal_world_y=float(proposal_world[1]),
                executed_world_x=float(executed_world[0]) if valid else None,executed_world_y=float(executed_world[1]) if valid else None,
                x_start=float(start[0]),y_start=float(start[1]),yaw_start=yaw_start,x_end=float(env.position[0]),y_end=float(env.position[1]),yaw_end=float(env.yaw),
                path_length=env.path_length-path_before,reward=reward,**motion,**parts)
    env.info.update(record,segment_reward=reward,segment_steps=motion['equivalent_low_steps'],segment_elapsed=motion['duration'],subgoal_reason=motion['reason'])
    if env.show_memory:
        env.info.update(observed_map=mapping,proposal_point=proposal_world[None],teacher_frontiers=recommendation.view['frontiers'],
                        teacher_path=recommendation.view['path'],teacher_point=teacher_world[None] if recommendation.valid else np.empty((0,2)))
    env.refresh()
    transition=dict(state=state,proposal=proposal,executed_action=executed/space.radius,action_valid=valid,reward=reward,next_state=next_state,
                    terminated=terminated,truncated=truncated,duration=motion['duration'],equivalent_low_steps=motion['equivalent_low_steps'],
                    teacher_action=recommendation.action,teacher_valid=recommendation.valid,behavior_source=source)
    return (None if abstain else transition),record


def evaluate(agent,env,space,config,executor,suite='validation',trace_writer=None,policy='actor',teacher=None):
    if policy=='teacher' and teacher is None:teacher=FrontierTeacher(config['frontier_weights'],config['teacher_min_progress'])
    mapping=OnlineOccupancyMap(env.scan_angle_min,env.scan_angle_increment);rows=[]
    count=100 if suite=='test' else config['eval_episodes']
    for i in range(count):
        kind=SCENARIOS[i%5] if config['scenario']=='all' else config['scenario'];seed=(5000000 if suite=='validation' else 7000000)+i
        reset_episode(env,space,mapping,kind,seed)
        records=[];reward=0.
        while True:
            transition,record=run_segment(agent,env,space,mapping,executor,0,teacher,deterministic=True,teacher_only=policy=='teacher')
            records.append(record)
            if trace_writer is not None:trace_writer.writerow(dict(record,scenario=kind,seed=seed,high_decision=len(records)))
            if transition is None:break
            reward+=transition['reward']
            if transition['terminated'] or transition['truncated']:break
        reference=env.initial_distance if isinstance(env,Sim2DEnv) else None
        spl=min(1.,reference/max(reference,env.path_length)) if reference is not None and reference>0 and env.info['reached'] else 0. if reference is not None else None
        rows.append(dict(policy=policy,executor=executor.name,scenario=kind,seed=seed,outcome=env.info['outcome'],high_decisions=len(records),
                         equivalent_low_steps=sum(r['equivalent_low_steps'] for r in records),duration=sum(r['duration'] for r in records),
                         distance=env.info['distance'],path_length=env.path_length,reference_distance=reference,spl=spl,reward=reward,
                         stalled=sum(r['reason']=='stalled' for r in records),shortened=sum(r['shortened'] for r in records)))
    rates={name:sum(r['outcome']==name for r in rows)/count for name in OUTCOMES+(('teacher_abstain',) if policy=='teacher' else ())}
    message=('teacher_eval' if policy=='teacher' else 'eval')+' executor={} episodes={} success={:.1%} collision={:.1%} timeout={:.1%} invalid_subgoal={:.1%}'
    message=message.format(executor.name,count,*[rates[name] for name in OUTCOMES])
    if policy=='teacher':message+=' teacher_abstain={:.1%}'.format(rates['teacher_abstain'])
    print(message,flush=True)
    return rates,rows


def write_rows(path,rows):
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)


def teacher_baseline(agent,env,space,config,executor,run_dir,teacher=None):
    """A separate deterministic Teacher reference, never a training rollout."""
    baseline=agent.guidance_state['teacher_baseline']
    elapsed=0.
    if baseline is None:
        started=time.perf_counter()
        rates,rows=evaluate(agent,env,space,config,executor,policy='teacher',teacher=teacher)
        elapsed=time.perf_counter()-started
        baseline=dict(rates=rates,rows=rows,spec=dict(executor=executor.name,scenario=config['scenario'],
                      episodes=config['eval_episodes'],timeout_steps=config['timeout_steps'],seed_base=5000000,
                      low_checkpoint=str(Path(config['low_checkpoint']).resolve())))
        agent.guidance_state['teacher_baseline']=baseline
    write_rows(run_dir/'teacher_baseline_tasks.csv',baseline['rows'])
    (run_dir/'teacher_baseline.json').write_text(json.dumps(baseline,indent=2)+'\n')
    return elapsed


def save_evaluate(agent,env,space,config,counters,outcomes,run_dir,records,writer,executor,final):
    counters['recent_outcomes']=list(outcomes);step=counters['high_decisions'];path=run_dir/'high_{:06d}.pt'.format(step)
    agent.save(path,counters)
    if final:agent.save(run_dir/'last.pt',counters)
    row=dict(checkpoint=path.name,high_decisions=step,gradient_updates=agent.updates,actor_updates=agent.actor_updates,
             selection_metric='ppo',ppo_eval_episodes=0,ppo_integrated_success_rate=None,ppo_spl=None,
             ppo_collision_rate=None,ppo_timeout_rate=None,ppo_invalid_subgoal_rate=None,
             teacher_success_rate=None,success_gap_to_teacher=None,phase=agent.phase(step),guidance_factor=agent.guidance_factor(step),
             readiness_passed=False,readiness_streak=agent.guidance_state['readiness_streak'],fade_start=agent.guidance_state['fade_start'])
    row.update({name+'_rate_100':outcomes.count(name)/len(outcomes) if outcomes else None for name in OUTCOMES})
    records.append(row);write_rows(run_dir/'checkpoint_metrics.csv',records)
    started=time.perf_counter()
    with ExitStack() as stack:
        trace=None
        if config['trace']=='on':
            handle=stack.enter_context((run_dir/'ppo_segments_high_{:06d}.csv'.format(step)).open('w',newline=''))
            trace=csv.DictWriter(handle,fieldnames=TRACE_FIELDS);trace.writeheader()
        rates,rows=evaluate(agent,env,space,config,executor,trace_writer=trace)
    counters['eval_seconds']+=time.perf_counter()-started;counters['eval_high_decisions']+=sum(r['high_decisions'] for r in rows)
    agent.observe_evaluation(step,rates)
    baseline=agent.guidance_state['teacher_baseline']
    row.update(ppo_eval_episodes=len(rows),ppo_integrated_success_rate=rates['success'],ppo_spl=float(np.mean([r['spl'] for r in rows])),
               teacher_success_rate=baseline['rates']['success'] if baseline is not None else None,
               success_gap_to_teacher=rates['success']-baseline['rates']['success'] if baseline is not None else None,
               phase=agent.phase(step),guidance_factor=agent.guidance_factor(step),
               readiness_passed=agent.guidance_state['readiness_passed'],readiness_streak=agent.guidance_state['readiness_streak'],
               fade_start=agent.guidance_state['fade_start'],
               **{'ppo_'+name+'_rate':rates[name] for name in OUTCOMES if name!='success'})
    records.sort(key=lambda r:(r['ppo_integrated_success_rate'] if r['ppo_eval_episodes'] else -1.,r['ppo_spl'] if r['ppo_eval_episodes'] else -1.,r['high_decisions']),reverse=True)
    write_rows(run_dir/'checkpoint_metrics.csv',records);write_rows(run_dir/'ppo_tasks_high_{:06d}.csv'.format(step),rows)
    for name,value in rates.items():writer.add_scalar('eval/ppo_'+name+'_rate',value,step)
    writer.add_scalar('eval/ppo_spl',row['ppo_spl'],step)
    for kind in SCENARIOS:
        subset=[r for r in rows if r['scenario']==kind]
        if subset:writer.add_scalar('eval/ppo_'+kind+'_success_rate',sum(r['outcome']=='success' for r in subset)/len(subset),step)
    if baseline is not None:
        writer.add_scalar('guidance/success_gap_to_teacher',row['success_gap_to_teacher'],step)
        writer.add_scalar('guidance/teacher_success_rate',row['teacher_success_rate'],step)
    writer.add_scalar('guidance/readiness_streak',row['readiness_streak'],step)
    writer.add_scalar('guidance/readiness_passed',float(row['readiness_passed']),step)
    writer.add_scalar('guidance/phase',('imitation','fade','rl').index(row['phase']),step)
    # Persist the completed evaluation/gate state without another update or CSV row.
    agent.save(path,counters)
    if final:agent.save(run_dir/'last.pt',counters)
    (run_dir/'progress.json').write_text(json.dumps(dict(counters,phase=agent.phase(step),guidance_state=agent.guidance_state),indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('train','eval'),default='train')
    parser.add_argument('--backend',choices=('sim2d','gazebo'),default='sim2d')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--guidance',choices=('on','off'),default='on')
    parser.add_argument('--high-train-executor',choices=('ideal','ppo'),default='ideal')
    parser.add_argument('--eval-executor',choices=('ideal','ppo','both'),default='ppo')
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--low-checkpoint',type=Path)
    parser.add_argument('--robot-profile',type=Path,default=ROOT/'robot_profile.json')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'runs')
    parser.add_argument('--max-high-decisions',type=int,default=200000)
    parser.add_argument('--eval-interval-high',type=int,default=10000)
    parser.add_argument('--eval-episodes',type=int,default=20)
    parser.add_argument('--eval-suite',choices=('validation','test'),default='validation')
    parser.add_argument('--eval-policy',choices=('actor','teacher','both'),default='actor')
    parser.add_argument('--scenario',choices=('all',)+SCENARIOS,default='all')
    parser.add_argument('--seed',type=int,default=3)
    parser.add_argument('--scenario-seed',type=int,default=3)
    parser.add_argument('--timeout-steps',type=int,default=800)
    parser.add_argument('--render',choices=('on','off'),default='off')
    parser.add_argument('--trace',choices=('on','off'),default='off')
    parser.add_argument('--high-actor-lr',type=float,default=1e-4)
    parser.add_argument('--high-critic-lr',type=float,default=1e-4)
    parser.add_argument('--batch-size',type=int,default=64)
    parser.add_argument('--replay-capacity',type=int,default=50000)
    parser.add_argument('--demo-replay-ratio',type=float,default=.25)
    parser.add_argument('--demo-sample-initial',type=float,default=.75)
    parser.add_argument('--warmup',type=int,default=256)
    parser.add_argument('--policy-delay',type=int,default=2)
    parser.add_argument('--tau',type=float,default=.005)
    parser.add_argument('--gamma',type=float,default=.99)
    parser.add_argument('--discount-reference-steps',type=float,default=25.)
    parser.add_argument('--max-grad-norm',type=float,default=.5)
    parser.add_argument('--exploration-noise',type=float,default=.1)
    parser.add_argument('--policy-noise',type=float,default=.1)
    parser.add_argument('--noise-clip',type=float,default=.2)
    parser.add_argument('--teacher-demo-decisions',type=int,default=50000)
    parser.add_argument('--student-collection-start',type=int,default=5000)
    parser.add_argument('--student-collection-interval',type=int,default=10)
    parser.add_argument('--guidance-decay-decisions',type=int,default=70000)
    parser.add_argument('--imitation-initial',type=float,default=.5)
    parser.add_argument('--frontier-weights',type=float,nargs=3,default=(1.,1.,1.))
    parser.add_argument('--teacher-min-progress',type=float,default=.05)
    parser.add_argument('--ideal-v-reference',type=float)
    parser.add_argument('--ideal-w-reference',type=float)
    parser.add_argument('--ideal-observation-interval',type=float,default=.2)
    parser.add_argument('--robot-model-name',default='turtlebot3')
    parser.add_argument('--sensor-timeout',type=float,default=10.)
    parser.add_argument('--start',type=float,nargs=2)
    parser.add_argument('--goal',type=float,nargs=2)
    parser.add_argument('--yaw',type=float,default=180.)
    parser.add_argument('--export-world',type=Path)
    parser.set_defaults(readiness=dict(success_gap=.05,minimum_success=.05,max_invalid=.05,collision_gap=.05,consecutive=2))
    args=parser.parse_args();profile=json.loads(args.robot_profile.read_text())
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False) if args.checkpoint else None
    if saved is not None:
        if (saved.get('algorithm')!='FRONTIER_TD3' or saved['version']!=3 or saved['input_spec']!=HIGH_SPEC or saved['map_config']!=OnlineOccupancyMap.config):
            parser.error('Requires FRONTIER_TD3 version3; use the backed-up entrypoint for older high models')
        if saved['robot_profile']!=profile:parser.error('Robot profile differs from checkpoint')
        if args.mode=='train':
            for key in ('seed','scenario','timeout_steps','guidance','high_train_executor','eval_episodes'):
                if getattr(args,key)!=saved['config'][key]:parser.error('Resume requires unchanged --'+key.replace('_','-'))
        for key in ('high_actor_lr','high_critic_lr','batch_size','replay_capacity','demo_replay_ratio','warmup','policy_delay','tau','gamma',
                    'discount_reference_steps','max_grad_norm','exploration_noise','policy_noise','noise_clip','teacher_demo_decisions',
                    'imitation_initial','frontier_weights','teacher_min_progress','ideal_v_reference','ideal_w_reference','ideal_observation_interval'):
            setattr(args,key,saved['config'][key])
        for key in ('guidance_decay_decisions','demo_sample_initial','readiness','student_collection_start','student_collection_interval'):
            setattr(args,key,saved['config'][key])
    if args.low_checkpoint is None:args.low_checkpoint=Path(saved['config']['low_checkpoint']) if saved is not None else DEFAULT_LOW
    if saved is not None and args.mode=='train' and args.low_checkpoint.resolve()!=Path(saved['config']['low_checkpoint']).resolve():
        parser.error('Resume requires the same frozen low checkpoint and Teacher/PPO reference')
    if args.ideal_v_reference is None:args.ideal_v_reference=.75*profile['v_max']
    if args.ideal_w_reference is None:args.ideal_w_reference=2*profile['w_max']/3
    for key in ('v_max','w_max','action_duration'):
        if not np.isfinite(profile[key]) or profile[key]<=0:parser.error('Invalid profile '+key)
    if (profile['scan_beams']!=360 or profile['scan_max']!=3.5 or profile['sensor_offset']!=-.032 or profile['collision_radius']!=.105
            or not np.isfinite([profile['scan_angle_min'],profile['scan_angle_increment']]).all()
            or not math.isclose(abs(profile['scan_angle_increment'])*359,2*math.pi,abs_tol=.05)):
        parser.error('Incompatible LiDAR/collision profile')
    for key in ('max_high_decisions','eval_interval_high','eval_episodes','timeout_steps','high_actor_lr','high_critic_lr','batch_size','replay_capacity',
                'warmup','policy_delay','tau','discount_reference_steps','max_grad_norm','ideal_v_reference','ideal_w_reference','ideal_observation_interval','sensor_timeout','guidance_decay_decisions','student_collection_interval'):
        if not np.isfinite(getattr(args,key)) or getattr(args,key)<=0:parser.error('Invalid '+key)
    if not args.batch_size<=args.warmup<=args.replay_capacity or args.replay_capacity<2:parser.error('Require batch <= warmup <= capacity, capacity >= 2')
    if not 0<=args.gamma<=1 or not 0<args.tau<=1 or not 0<=args.demo_replay_ratio<1:parser.error('Invalid discount/tau/demo ratio')
    if not 0<=args.demo_sample_initial<=1:parser.error('demo-sample-initial must be in [0,1]')
    for key in ('exploration_noise','policy_noise','noise_clip','imitation_initial','teacher_min_progress'):
        if not np.isfinite(getattr(args,key)) or getattr(args,key)<0:parser.error('Invalid '+key)
    if not np.isfinite(args.frontier_weights).all() or min(args.frontier_weights)<0 or sum(args.frontier_weights)<=0:parser.error('Invalid frontier weights')
    if min(args.teacher_demo_decisions,args.student_collection_start)<0:parser.error('Teacher/collection start must be nonnegative')
    if args.ideal_v_reference>profile['v_max'] or args.ideal_w_reference>profile['w_max']:parser.error('Ideal speeds exceed robot limits')
    if args.seed<0 or args.scenario_seed<0:parser.error('Seeds must be nonnegative')
    if (args.start is None)!=(args.goal is None) or not np.isfinite([args.yaw]+(args.start or [])+(args.goal or [])).all():parser.error('Invalid route')
    if args.start is not None and (args.start==args.goal or not OnlineOccupancyMap.inside(np.array([args.start,args.goal])).all()):parser.error('Route outside map or start=goal')
    if args.export_world:
        if args.scenario=='all':parser.error('Export requires a single scenario')
        start,goal,yaw=export_world(args.export_world,args.scenario,args.scenario_seed)
        print('world={} start={} goal={} yaw={}'.format(args.export_world.resolve(),start.tolist(),goal.tolist(),math.degrees(yaw)));return
    if args.mode=='train' and (args.backend!='sim2d' or args.eval_executor!='ppo' or args.eval_suite!='validation' or args.eval_policy!='actor'):parser.error('Training requires Sim2D and periodic Actor/PPO validation')
    if args.mode=='eval' and saved is None and args.eval_policy!='teacher':parser.error('Actor evaluation requires a TD3 checkpoint')
    if args.backend=='gazebo' and (args.eval_executor!='ppo' or args.eval_suite!='validation' or (args.start is None and args.scenario=='all')):parser.error('Gazebo requires PPO, validation, and a fixed route or single scenario')
    if args.backend=='sim2d' and args.start is not None:parser.error('Explicit route requires Gazebo')
    if args.device=='cuda' and not torch.cuda.is_available():parser.error('CUDA unavailable; select --device cpu')
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    np.random.seed(args.seed);torch.manual_seed(args.seed);torch.set_num_threads(1)
    agent=HighLevelAgent(config,profile)
    counters=dict(high_decisions=0,high_transitions=0,episodes=0,tasks=0,recent_outcomes=[],equivalent_low_steps=0.,simulated_time=0.,
                  teacher_queries=0,teacher_valid=0,teacher_executions=0,student_executions=0,shortened=0,invalid_subgoals=0,
                  demo_episodes=0,demo_successes=0,mixed_episodes=0,sampling_seconds=0.,update_seconds=0.,eval_seconds=0.,eval_high_decisions=0,train_seconds=0.,
                  baseline_seconds=0.,baseline_high_decisions=0,collection_eligible_episodes=0,
                  student_collection_episodes=0,student_collection_decisions=0,collection_teacher_queries=0,collection_teacher_valid=0,
                  actor_proposals=0,actor_safe_proposals=0)
    if saved is not None:
        if args.mode=='train':counters=dict(saved['counters'])
        elif args.eval_policy!='teacher':agent.actor.load_state_dict(saved['actor'])
    if args.mode=='train' and counters['high_decisions']>=args.max_high_decisions:parser.error('Budget must exceed restored decisions')
    space=ContinuousSubgoalSpace(profile['scan_angle_min'],profile['scan_angle_increment'])
    ideal=IdealSubgoalExecutor(args.ideal_v_reference,args.ideal_w_reference,args.ideal_observation_interval,profile['collision_radius'])
    ppo=PPOExecutor(FrozenPPOController(args.low_checkpoint,profile,args.device)) if args.mode=='train' or args.eval_executor in ('ppo','both') else None
    # Loading the frozen low network constructs modules and consumes Torch RNG.
    if saved is not None and args.mode=='train':agent.restore(saved)
    teacher=FrontierTeacher(args.frontier_weights,args.teacher_min_progress) if args.mode=='train' and agent.guidance_factor(counters['high_decisions'])>0. else None
    with ExitStack() as resources:
        if args.backend=='sim2d':env=Sim2DEnv(profile,args.timeout_steps,args.render=='on')
        else:
            import rospy
            from turtlebot3_env import HighGazeboEnv
            rospy.init_node('frontier_td3',anonymous=True)
            if args.start is None:_,start,goal,yaw=make_layout(args.scenario,args.scenario_seed)
            else:start,goal,yaw=args.start,args.goal,math.radians(args.yaw)
            env=HighGazeboEnv(profile,start,goal,yaw,args.timeout_steps,args.robot_model_name,args.sensor_timeout)
        resources.callback(env.close);env.show_memory=args.backend=='sim2d' and args.render=='on'
        if args.mode=='eval':
            args.output_dir.mkdir(parents=True,exist_ok=True);stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            rows=[];summary=[]
            executors=('ideal','ppo') if args.eval_executor=='both' else (args.eval_executor,)
            for policy in (('actor','teacher') if args.eval_policy=='both' else (args.eval_policy,)):
                for name in executors:
                    trace=None
                    if args.trace=='on':
                        handle=resources.enter_context((args.output_dir/('evaluation_'+policy+'_'+name+'_segments_'+stamp+'.csv')).open('w',newline=''))
                        trace=csv.DictWriter(handle,fieldnames=TRACE_FIELDS);trace.writeheader()
                    rates,tasks=evaluate(agent,env,space,config,ideal if name=='ideal' else ppo,args.eval_suite,trace,policy=policy)
                    rows.extend(tasks)
                    result=dict(policy=policy,executor=name,checkpoint=str(args.checkpoint),high_decisions=saved['counters']['high_decisions'] if saved is not None else 0,
                                episodes=len(tasks),spl=float(np.mean([r['spl'] for r in tasks])) if args.backend=='sim2d' else None)
                    result.update({key:rates.get(key,0.) for key in OUTCOMES+('teacher_abstain',)})
                    summary.append(result)
            write_rows(args.output_dir/('evaluation_tasks_'+stamp+'.csv'),rows);write_rows(args.output_dir/('evaluation_summary_'+stamp+'.csv'),summary)
            if args.eval_policy=='both':
                comparison=[]
                for name in executors:
                    actor_rows=[r for r in rows if r['policy']=='actor' and r['executor']==name]
                    teacher_rows=[r for r in rows if r['policy']=='teacher' and r['executor']==name]
                    paired=list(zip(actor_rows,teacher_rows))
                    actor_rate=sum(a['outcome']=='success' for a in actor_rows)/len(actor_rows)
                    teacher_rate=sum(t['outcome']=='success' for t in teacher_rows)/len(teacher_rows)
                    comparison.append(dict(executor=name,episodes=len(paired),actor_success_rate=actor_rate,teacher_success_rate=teacher_rate,
                                           success_gap=actor_rate-teacher_rate,actor_only_success=sum(a['outcome']=='success' and t['outcome']!='success' for a,t in paired),
                                           teacher_only_success=sum(t['outcome']=='success' and a['outcome']!='success' for a,t in paired),
                                           actor_spl=float(np.mean([r['spl'] for r in actor_rows])) if args.backend=='sim2d' else None,
                                           teacher_spl=float(np.mean([r['spl'] for r in teacher_rows])) if args.backend=='sim2d' else None))
                write_rows(args.output_dir/('evaluation_comparison_'+stamp+'.csv'),comparison)
            return
        from torch.utils.tensorboard import SummaryWriter
        run_dir=args.output_dir/('frontier_td3_v3_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));run_dir.mkdir(parents=True)
        writer=resources.enter_context(SummaryWriter(str(run_dir)))
        (run_dir/'config.json').write_text(json.dumps(config,indent=2)+'\n');(run_dir/'robot_profile.json').write_text(json.dumps(profile,indent=2)+'\n')
        trace=None
        if args.trace=='on':
            handle=resources.enter_context((run_dir/'segments.csv').open('w',newline=''))
            trace=csv.DictWriter(handle,fieldnames=TRACE_FIELDS);trace.writeheader()
        executor=ideal if args.high_train_executor=='ideal' else ppo
        eval_env=Sim2DEnv(profile,args.timeout_steps,False);eval_env.show_memory=False;resources.callback(eval_env.close)
        started=time.perf_counter()
        if args.guidance=='on':
            counters['baseline_seconds']+=teacher_baseline(agent,eval_env,space,config,ppo,run_dir,teacher)
            reference=agent.guidance_state['teacher_baseline']
            counters['baseline_high_decisions']=sum(r['high_decisions'] for r in reference['rows'])
            writer.add_scalar('guidance/teacher_success_rate',reference['rates']['success'],counters['high_decisions'])
        mapping=OnlineOccupancyMap(env.scan_angle_min,env.scan_angle_increment)
        outcomes=deque(counters['recent_outcomes'],maxlen=100);records=[]
        needs_reset=True;train_started=time.perf_counter()
        while counters['high_decisions']<args.max_high_decisions:
            n=counters['high_decisions']
            if needs_reset:
                kind=SCENARIOS[counters['tasks']%5] if args.scenario=='all' else args.scenario
                reset_episode(env,space,mapping,kind,args.seed+counters['tasks']);counters['tasks']+=1
                collection=False
                if n>=args.student_collection_start and agent.guidance_factor(n)>0.:
                    counters['collection_eligible_episodes']+=1
                    block,slot=divmod(counters['collection_eligible_episodes']-1,args.student_collection_interval)
                    # Rotate the slot: a fixed period of 10 aliases the five-scene cycle.
                    collection=slot==(args.student_collection_interval-1+block)%args.student_collection_interval
                counters['student_collection_episodes']+=int(collection)
                episode_reward=0.;sources=set();needs_reset=False
            tick=time.perf_counter()
            collecting=collection and agent.guidance_factor(n)>0.
            transition,record=run_segment(agent,env,space,mapping,executor,n,teacher,student_collection=collecting)
            counters['sampling_seconds']+=time.perf_counter()-tick;counters['high_decisions']+=1;counters['high_transitions']+=1
            final=counters['high_decisions']==args.max_high_decisions
            if final and not (transition['terminated'] or transition['truncated']):transition['truncated']=True;record['reason']='training_budget'
            agent.replay.add(**transition);episode_reward+=transition['reward'];sources.add(record['behavior_source'])
            counters['equivalent_low_steps']+=transition['equivalent_low_steps'];counters['simulated_time']+=transition['duration']
            counters[record['behavior_source']+'_executions']+=1
            counters['student_collection_decisions']+=int(collecting)
            counters['collection_teacher_queries']+=int(collecting and record['teacher_queried'])
            counters['collection_teacher_valid']+=int(collecting and record['teacher_valid'])
            counters['actor_proposals']+=1;counters['actor_safe_proposals']+=int(record['actor_proposal_safe'])
            counters['teacher_queries']+=int(record['teacher_queried']);counters['teacher_valid']+=int(record['teacher_valid'])
            counters['shortened']+=int(record['shortened']);counters['invalid_subgoals']+=int(not record['action_valid'])
            step=counters['high_decisions']
            if trace is not None:trace.writerow(dict(record,scenario=env.kind,seed=env.seed,high_decision=step))
            if agent.replay.size>=args.warmup:
                tick=time.perf_counter()
                for key,value in agent.update(n).items():writer.add_scalar('optimization/'+key,value,step)
                counters['update_seconds']+=time.perf_counter()-tick
            complete=env.info['outcome']!='running'
            if complete:
                counters['episodes']+=1;outcomes.append(env.info['outcome']);writer.add_scalar('train/episode_reward',episode_reward,counters['episodes'])
                for name in OUTCOMES:writer.add_scalar('train/'+name+'_rate_100',outcomes.count(name)/len(outcomes),counters['episodes'])
                if sources=={'teacher'}:counters['demo_episodes']+=1;counters['demo_successes']+=int(env.info['reached'])
                elif len(sources)>1:counters['mixed_episodes']+=1
            stats=dict(guidance_factor=record['guidance_factor'],imitation_coefficient=record['imitation_coefficient'],
                       rl_weight=record['rl_weight'],demo_sample_fraction=agent.demo_sample_fraction(n),
                       phase=('imitation','fade','rl').index(agent.phase(n)),
                       teacher_valid_rate=counters['teacher_valid']/counters['teacher_queries'] if counters['teacher_queries'] else 0.,
                       teacher_execution_rate=counters['teacher_executions']/step,shortened_rate=counters['shortened']/step,
                       invalid_subgoal_rate=counters['invalid_subgoals']/step,equivalent_low_steps=counters['equivalent_low_steps'],
                       simulated_time=counters['simulated_time'],shortening_distance=record['shortening_distance'],
                       actor_safe_proposal_rate=counters['actor_safe_proposals']/counters['actor_proposals'],
                       student_collection_fraction=counters['student_collection_decisions']/step,
                       student_collection_teacher_valid_rate=counters['collection_teacher_valid']/counters['collection_teacher_queries'] if counters['collection_teacher_queries'] else 0.,
                       teacher_execution_probability=record['teacher_execution_probability'])
            for key,value in stats.items():writer.add_scalar('train/'+key,value,step)
            writer.add_scalar('replay/demo_count',agent.replay.demo_count,step);writer.add_scalar('replay/student_count',agent.replay.student_count,step)
            if counters['demo_episodes']:writer.add_scalar('teacher/demo_success_rate',counters['demo_successes']/counters['demo_episodes'],step)
            if step%args.eval_interval_high==0 or final:
                counters['train_seconds']+=time.perf_counter()-train_started
                save_evaluate(agent,eval_env,space,config,counters,outcomes,run_dir,records,writer,ppo,final);train_started=time.perf_counter()
            needs_reset=complete
        (run_dir/'timing.json').write_text(json.dumps(dict(total_seconds=time.perf_counter()-started,**counters),indent=2)+'\n')
        phase=agent.phase(counters['high_decisions'])
        status='budget_complete' if phase=='rl' else 'budget_exhausted_before_readiness' if phase=='imitation' else 'budget_exhausted_during_fade'
        result=dict(status=status,phase=phase,fade_start=agent.guidance_state['fade_start'],
                    guidance_factor=agent.guidance_factor(counters['high_decisions']),
                    best_actor_success_rate=max(r['ppo_integrated_success_rate'] for r in records))
        (run_dir/'training_result.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
