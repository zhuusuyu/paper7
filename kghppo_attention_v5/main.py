#!/usr/bin/env python3
"""Fast subgoal DDQN training; final navigation is measured with frozen PPO."""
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
from sim2d_env import SCENARIOS,Sim2DEnv,IdealSubgoalExecutor,export_world,make_layout
from util import OnlineOccupancyMap,FrontierTeacher,SubgoalSpace,SubgoalProgress,high_state,HIGH_SPEC,RouteKnowledge

ROOT=Path(__file__).resolve().parent
OUTCOMES=('success','collision','timeout','no_safe_action')
REASONS=('direct_goal','known_goal_route','frontier_exploration','unavailable')
TRACE_FIELDS=('executor','scenario','seed','high_decision','student_action','student_greedy','executed_action',
              'behavior_source','epsilon','fusion_mode','alpha','knowledge_valid','route_coverage','score_spread',
              'neural_greedy','knowledge_greedy','fused_greedy','knowledge_override','fusion_executed_override','q_neural_mean','q_mix_mean','q_neural_std','q_mix_std','guidance_factor','p_teacher','lambda_value','teacher_queried','teacher_action','teacher_valid','teacher_fallback',
              'teacher_reason','teacher_detail','exact_goal_available','exact_goal_selected',
              'x_start','y_start','yaw_start','x_end','y_end','yaw_end','subgoal_x','subgoal_y',
              'state_v','state_w','next_v','next_w','duration','equivalent_low_steps','path_length','reason','r_arrival','r_collision','r_step','r_dist',
              'r_no_safe_action','reward')


def candidate_state(env,space,mapping):
    points,mask,exact=space.candidates(env.state)
    c,s=math.cos(env.yaw),math.sin(env.yaw)
    world=points@np.array([[c,s],[-s,c]])+env.position
    state=high_state(mapping,env.position,env.yaw,env.goal_xy,env.velocity,exact)
    return state,mask,exact,world


def reset_episode(env,space,mapping,kind,seed):
    env.reset(kind,seed)
    if not OnlineOccupancyMap.inside(np.array([env.position,env.goal_xy])).all():
        raise ValueError('Task outside fixed map [-6,6)x[-6,6)')
    mapping.reset()
    mapping.observe(env.ranges,env.position,env.yaw)
    _,mask,_,_=candidate_state(env,space,mapping)
    if not mask.any():
        raise RuntimeError('Task initialization has no safe action: {} seed={}'.format(kind,seed))
    env.goal_seen=env.goal_near=False
    env.decision_cache=None
    if env.show_memory:
        env.info.update(observed_map=mapping,candidate_points=np.empty((0,2)),teacher_frontiers=np.empty((0,2)),
                        teacher_path=np.empty((0,2)),teacher_point=np.empty((0,2)))
    env.refresh()


def no_safe_action(env,mask):
    if env.info['outcome'] in ('running','timeout') and not mask.any():
        env.info.update(outcome='no_safe_action',reached=False,collision=False,timeout=False)
        env.stop()


class PPOExecutor:
    name='ppo'

    def __init__(self,controller):
        self.controller=controller

    def execute(self,env,subgoal,mapping,space,exact=False):
        low=env.low_state()
        progress=SubgoalProgress(float(low[362])*5*math.sqrt(2),float(low[363])*math.pi,
                                .1 if exact else .3,env.v_max,env.w_max)
        elapsed=0.
        for steps in range(1,env.timeout_steps-env.steps+1):
            final,terminated,truncated,info=env.step(self.controller.action(low))
            mapping.observe(env.ranges,env.position,env.yaw)
            low=env.low_state()
            elapsed+=info['sim_duration']
            reason=progress.update(float(low[362])*5*math.sqrt(2),float(low[363])*math.pi,elapsed)
            _,mask,slot=space.candidates(final)
            no_safe_action(env,mask)
            visible=slot>=0 and bool(mask[slot])
            near=info['distance']<.5
            if not exact:
                if visible and not env.goal_seen:reason='goal_visible'
                elif near and not env.goal_near:reason='goal_near'
            env.goal_seen|=visible
            env.goal_near|=near
            if env.info['outcome']!='running':reason=env.info['outcome']
            env.info.update(segment_elapsed=elapsed,segment_steps=steps,subgoal_reason=reason,
                            no_progress_time=elapsed-progress.last_progress,segment_time_limit=progress.limit)
            if env.show_memory:env.info['observed_map']=mapping
            env.refresh()
            if reason!='running':break
        return dict(duration=elapsed,equivalent_low_steps=float(steps),reason=reason)


def run_segment(agent,env,space,mapping,executor,decisions,teacher=None,deterministic=False,teacher_only=False,
                exploration_decisions=None):
    needed=agent.needs_knowledge(decisions,deterministic,teacher_only)
    if env.decision_cache is None:
        state,mask,exact,world=candidate_state(env,space,mapping)
        knowledge=teacher.evaluate(state,world,mask) if needed else RouteKnowledge.unavailable()
        queried=needed
    else:
        state,mask,exact,world,knowledge,queried=env.decision_cache
    p=agent.teacher_probability(decisions) if not deterministic else 0.
    coefficient=agent.knowledge_coefficient(decisions) if not deterministic else 0.
    selection=dict(student_action=-1,student_greedy=-1,epsilon=0.,guidance_factor=agent.guidance_factor(decisions),
                   p_teacher=p,lambda_value=coefficient,teacher_queried=queried,
                   teacher_action=knowledge.recommended_action,teacher_valid=knowledge.teacher_action_valid,
                   teacher_fallback=False,teacher_reason=knowledge.reason,teacher_detail=knowledge.view['detail'],
                   fusion_mode=agent.config['fusion_mode'],alpha=0.,knowledge_valid=knowledge.valid,
                   route_coverage=knowledge.coverage,score_spread=knowledge.score_spread,
                   neural_greedy=-1,knowledge_greedy=knowledge.recommended_action,fused_greedy=-1,
                   knowledge_override=False,q_neural_mean=0.,q_mix_mean=0.,q_neural_std=0.,q_mix_std=0.)
    view=knowledge.view
    if not teacher_only:
        exploration=decisions if exploration_decisions is None else exploration_decisions
        index,student=agent.select_action(state,mask,exploration,deterministic,knowledge=knowledge)
        selection.update(student)
    source='student'
    if teacher_only:
        if not knowledge.teacher_action_valid:
            env.info['outcome']='teacher_abstain';env.stop()
            return None,dict(selection,executed_action=-1,behavior_source='teacher',reason='teacher_abstain')
        index=knowledge.recommended_action;source='teacher'
    elif knowledge.teacher_action_valid and p>0. and np.random.random()<p:
        index=knowledge.recommended_action;source='teacher'
    selection['teacher_fallback']=not teacher_only and p>0. and not knowledge.teacher_action_valid
    if not mask[index]:raise RuntimeError('Behavior selector chose a masked subgoal')
    selection.update(executed_action=index,behavior_source=source,exact_goal_available=exact>=0 and bool(mask[exact]),
                     exact_goal_selected=index==exact,
                     fusion_executed_override=source=='student' and index==selection['fused_greedy'] and selection['knowledge_override'])
    env.goal_seen|=exact>=0 and bool(mask[exact])
    env.goal_near|=env.info['distance']<.5
    env.set_subgoal(world[index])
    start,yaw_start,before,path_before=env.position.copy(),float(env.yaw),env.astar_distance(),env.path_length
    motion=executor.execute(env,world[index],mapping,space,index==exact)
    next_state,next_mask,next_exact,next_world=candidate_state(env,space,mapping)
    no_safe_action(env,next_mask)
    info=env.info
    terminated=info['outcome'] in ('success','collision','no_safe_action')
    truncated=info['timeout']
    if terminated:next_mask=np.zeros(225,bool)
    next_needed=agent.needs_knowledge(decisions+(not deterministic),deterministic,teacher_only)
    next_knowledge=teacher.evaluate(next_state,next_world,next_mask) if next_needed and not terminated else RouteKnowledge.unavailable('terminal' if terminated else 'not_used')
    env.decision_cache=None if terminated or truncated else (next_state,next_mask,next_exact,next_world,next_knowledge,next_needed)
    reason=info['outcome'] if info['outcome']!='running' else motion['reason']
    parts=dict(r_arrival=100. if info['reached'] else 0.,r_collision=-100. if info['collision'] else 0.,
               r_step=-.1*motion['equivalent_low_steps'],r_dist=5*(before-env.astar_distance()),
               r_no_safe_action=-100. if info['outcome']=='no_safe_action' else 0.)
    reward=float(sum(parts.values()))
    env.info.update(selection,**parts,segment_reward=reward,subgoal_reason=reason,
                    segment_elapsed=motion['duration'],segment_steps=motion['equivalent_low_steps'])
    if env.show_memory:
        label=selection['teacher_action']
        env.info.update(observed_map=mapping,candidate_points=world[mask],teacher_frontiers=view['frontiers'],
                        teacher_path=view['path'],teacher_point=world[label:label+1] if label>=0 else np.empty((0,2)))
    env.refresh()
    transition=dict(state=state,action=index,reward=reward,next_state=next_state,mask=mask,next_mask=next_mask,
                    terminated=terminated,truncated=truncated,duration=motion['duration'],
                    equivalent_low_steps=motion['equivalent_low_steps'],teacher_action=selection['teacher_action'],
                    teacher_valid=selection['teacher_valid'],behavior_source=source,knowledge=knowledge,next_knowledge=next_knowledge)
    record=dict(selection,executor=executor.name,x_start=float(start[0]),y_start=float(start[1]),yaw_start=yaw_start,
                x_end=float(env.position[0]),y_end=float(env.position[1]),yaw_end=float(env.yaw),
                subgoal_x=float(env.subgoal_xy[0]),subgoal_y=float(env.subgoal_xy[1]),
                state_v=float(state['robot'][6]),state_w=float(state['robot'][7]),
                next_v=float(next_state['robot'][6]),next_w=float(next_state['robot'][7]),
                path_length=env.path_length-path_before,reward=reward,**motion,**parts)
    record['reason']=reason
    return transition,record


def evaluate(agent,env,space,config,executor,suite='validation',decisions=0,trace_writer=None,teacher=None):
    teacher_only=config['eval_policy']=='teacher'
    if agent.needs_knowledge(decisions,True,teacher_only) and teacher is None:
        raise ValueError('Evaluation requires the configured knowledge controller; fusion cannot be silently disabled')
    count=100 if suite=='test' else config['eval_episodes']
    mapping=OnlineOccupancyMap(env.scan_angle_min,env.scan_angle_increment)
    rows=[]
    for i in range(count):
        kind=SCENARIOS[i%5] if config['scenario']=='all' else config['scenario']
        seed=(5000000 if suite=='validation' else 7000000)+i
        reset_episode(env,space,mapping,kind,seed)
        reward=0.;records=[]
        while True:
            transition,record=run_segment(agent,env,space,mapping,executor,decisions,teacher,True,teacher_only)
            if trace_writer is not None:trace_writer.writerow(dict(record,scenario=kind,seed=seed,high_decision=len(records)+1))
            if transition is None:break
            reward+=transition['reward'];records.append(record)
            if transition['terminated'] or transition['truncated']:break
        reference=env.initial_distance if isinstance(env,Sim2DEnv) else None
        spl=(min(1.,reference/max(reference,env.path_length)) if env.info['reached'] and reference>0 else 0.) if reference is not None else None
        rows.append(dict(executor=executor.name,scenario=kind,seed=seed,outcome=env.info['outcome'],
                         high_decisions=len(records),equivalent_low_steps=sum(r['equivalent_low_steps'] for r in records),
                         duration=env.sim_time if isinstance(env,Sim2DEnv) else sum(r['duration'] for r in records),
                         distance=env.info['distance'],path_length=env.path_length,reference_distance=reference,spl=spl,reward=reward,
                         stalled=sum(r['reason']=='stalled' for r in records)))
    rates={name:sum(row['outcome']==name for row in rows)/count for name in OUTCOMES+(('teacher_abstain',) if teacher_only else ())}
    message=('teacher_eval' if teacher_only else 'eval')+' executor='+executor.name+' fusion='+agent.config['fusion_mode']
    message+=' episodes={} success={:.1%} collision={:.1%} timeout={:.1%} no_safe_action={:.1%}'
    message=message.format(count,*[rates[name] for name in OUTCOMES])
    if teacher_only:message+=' teacher_abstain={:.1%}'.format(rates['teacher_abstain'])
    print(message,flush=True)
    return rates,rows


def write_rows(path,rows):
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)


def save_evaluate(agent,eval_env,space,config,counters,outcomes,run_dir,records,writer,executor,final,teacher=None):
    counters['recent_outcomes']=list(outcomes)
    path=run_dir/'high_{:06d}.pt'.format(counters['high_decisions'])
    agent.save(path,counters)
    if final:agent.save(run_dir/'last.pt',counters)
    row=dict(checkpoint=path.name,high_decisions=counters['high_decisions'],high_transitions=counters['high_transitions'],
             equivalent_low_steps=counters['equivalent_low_steps'],simulated_time=counters['simulated_time'],
             episodes=counters['episodes'],gradient_updates=agent.updates,fusion_mode=config['fusion_mode'],selection_metric='ppo',
             ppo_eval_episodes=0,ppo_integrated_success_rate=None,ppo_collision_rate=None,ppo_timeout_rate=None,
             ppo_no_safe_action_rate=None,ppo_spl=None)
    row.update({name+'_rate_100':outcomes.count(name)/len(outcomes) if outcomes else None for name in OUTCOMES})
    records.append(row)
    write_rows(run_dir/'checkpoint_metrics.csv',records)
    started=time.perf_counter()
    rates,rows=evaluate(agent,eval_env,space,dict(config,eval_policy='student'),executor,decisions=counters['high_decisions'],teacher=teacher)
    counters['eval_wall_seconds']+=time.perf_counter()-started
    counters['eval_high_decisions']+=sum(r['high_decisions'] for r in rows)
    row.update(ppo_eval_episodes=len(rows),ppo_spl=float(np.mean([r['spl'] for r in rows])),
               ppo_integrated_success_rate=rates['success'],
               **{'ppo_'+name+'_rate':value for name,value in rates.items() if name!='success'})
    records.sort(key=lambda r:(r['ppo_integrated_success_rate'] if r['ppo_eval_episodes'] else -1.,
                               r['ppo_spl'] if r['ppo_eval_episodes'] else -1.,r['high_decisions']),reverse=True)
    write_rows(run_dir/'checkpoint_metrics.csv',records)
    write_rows(run_dir/'ppo_tasks_high_{:06d}.csv'.format(counters['high_decisions']),rows)
    for name,value in rates.items():writer.add_scalar('eval/ppo_'+name+'_rate',value,counters['high_decisions'])
    writer.add_scalar('eval/ppo_spl',row['ppo_spl'],counters['high_decisions'])
    for kind in SCENARIOS:
        subset=[r for r in rows if r['scenario']==kind]
        if subset:writer.add_scalar('eval/ppo_'+kind+'_success_rate',sum(r['outcome']=='success' for r in subset)/len(subset),counters['high_decisions'])
    (run_dir/'progress.json').write_text(json.dumps(counters,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('train','eval'),default='train')
    parser.add_argument('--backend',choices=('sim2d','gazebo'),default='sim2d')
    parser.add_argument('--high-train-executor',choices=('ideal','ppo'),default='ideal')
    parser.add_argument('--eval-executor',choices=('ideal','ppo','both'),default='ppo')
    parser.add_argument('--robot-profile',type=Path,default=ROOT/'robot_profile.json')
    parser.add_argument('--guidance',choices=('on','off'),default=None,help='Legacy alias; cannot combine with the new three switches')
    parser.add_argument('--fusion-mode',choices=('none','fixed','adaptive'),default=None)
    parser.add_argument('--teacher-rollout',choices=('on','off'),default=None)
    parser.add_argument('--teacher-ce',choices=('on','off'),default=None)
    parser.add_argument('--fusion-alpha-max',type=float,default=.8)
    parser.add_argument('--fixed-alpha',type=float,default=.4)
    parser.add_argument('--fusion-c-min',type=float,default=1.)
    parser.add_argument('--fusion-c-max',type=float,default=10.)
    parser.add_argument('--knowledge-std-floor',type=float,default=.1)
    parser.add_argument('--knowledge-min-coverage',type=float,default=.1)
    parser.add_argument('--knowledge-min-spread',type=float,default=.001)
    parser.add_argument('--init-high-from-v3',type=Path)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--low-checkpoint',type=Path,default=ROOT/'runs/attention_paper/step_180000.pt')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'runs')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--render',choices=('on','off'),default='off')
    parser.add_argument('--trace',choices=('on','off'),default='off')
    parser.add_argument('--scenario',choices=('all',)+SCENARIOS,default='all')
    parser.add_argument('--scenario-seed',type=int,default=3)
    parser.add_argument('--seed',type=int,default=3)
    parser.add_argument('--max-high-decisions',type=int,default=200000)
    parser.add_argument('--eval-interval-high',type=int,default=10000)
    parser.add_argument('--eval-episodes',type=int,default=20)
    parser.add_argument('--eval-suite',choices=('validation','test'),default='validation')
    parser.add_argument('--eval-policy',choices=('student','teacher'),default='student')
    parser.add_argument('--timeout-steps',type=int,default=800)
    parser.add_argument('--ideal-v-reference',type=float)
    parser.add_argument('--ideal-w-reference',type=float)
    parser.add_argument('--ideal-observation-interval',type=float,default=.2)
    parser.add_argument('--high-lr',type=float,default=1e-4)
    parser.add_argument('--batch-size',type=int,default=64)
    parser.add_argument('--replay-capacity',type=int,default=50000)
    parser.add_argument('--demo-replay-ratio',type=float,default=.25)
    parser.add_argument('--warmup',type=int,default=256)
    parser.add_argument('--updates-per-decision',type=int,default=1)
    parser.add_argument('--target-sync-decisions',type=int,default=200)
    parser.add_argument('--epsilon-initial',type=float,default=.3)
    parser.add_argument('--epsilon-final',type=float,default=.02)
    parser.add_argument('--epsilon-decay-decisions',type=int,default=2000)
    parser.add_argument('--gamma',type=float,default=.99)
    parser.add_argument('--discount-reference-steps',type=float,default=25.)
    parser.add_argument('--max-grad-norm',type=float,default=.5)
    parser.add_argument('--lambda-initial',type=float,default=.5)
    parser.add_argument('--teacher-demo-decisions',type=int,default=50000)
    parser.add_argument('--teacher-mixed-end',type=int,default=120000)
    parser.add_argument('--teacher-temperature',type=float,default=1.)
    parser.add_argument('--teacher-q-normalization',choices=('on','off'),default='on')
    parser.add_argument('--frontier-weights',type=float,nargs=3,default=(1.,1.,1.))
    parser.add_argument('--teacher-deviation-weight',type=float,default=1.)
    parser.add_argument('--teacher-min-progress',type=float,default=.05)
    parser.add_argument('--start',type=float,nargs=2)
    parser.add_argument('--goal',type=float,nargs=2)
    parser.add_argument('--yaw',type=float,default=180.)
    parser.add_argument('--robot-model-name',default='turtlebot3')
    parser.add_argument('--sensor-timeout',type=float,default=10.)
    parser.add_argument('--export-world',type=Path)
    args=parser.parse_args()
    if args.guidance is not None:
        if any(getattr(args,key) is not None for key in ('fusion_mode','teacher_rollout','teacher_ce')):
            parser.error('--guidance cannot be combined with fusion-mode/teacher-rollout/teacher-ce')
        args.fusion_mode='adaptive' if args.guidance=='on' else 'none'
        args.teacher_rollout='on' if args.guidance=='on' else 'off'
        args.teacher_ce='off'
    if args.init_high_from_v3 is not None and (args.checkpoint is not None or args.mode!='train'):
        parser.error('--init-high-from-v3 is for a new training run and cannot be combined with --checkpoint')
    profile=json.loads(args.robot_profile.read_text())
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False) if args.checkpoint else None
    switched=False
    if saved is not None:
        if (saved.get('algorithm')!='FRONTIER_FUSED_DDQN' or saved['version']!=4 or saved['input_spec']!=HIGH_SPEC
                or saved['map_config']!=OnlineOccupancyMap.config):
            parser.error('Requires FRONTIER_FUSED_DDQN v4; use the backup entry for old evaluation or --init-high-from-v3 for explicit initialization')
        if profile!=saved['robot_profile']:parser.error('Robot profile differs from checkpoint')
        if args.fusion_mode is not None and args.fusion_mode!=saved['config']['fusion_mode']:
            parser.error('fusion-mode differs from checkpoint')
        args.fusion_mode=saved['config']['fusion_mode']
        switched=args.mode=='train' and args.high_train_executor!=saved['config']['high_train_executor']
        if switched and args.high_train_executor!='ppo':parser.error('Executor adaptation only supports ideal -> ppo')
        fixed=('high_lr','batch_size','replay_capacity','demo_replay_ratio','warmup','updates_per_decision',
               'target_sync_decisions','epsilon_initial','epsilon_final','epsilon_decay_decisions','gamma',
               'discount_reference_steps','max_grad_norm','teacher_temperature','teacher_q_normalization',
               'frontier_weights','teacher_deviation_weight','teacher_min_progress','teacher_demo_decisions','teacher_mixed_end',
               'ideal_v_reference','ideal_w_reference','ideal_observation_interval','fusion_alpha_max','fixed_alpha',
               'fusion_c_min','fusion_c_max','knowledge_std_floor','knowledge_min_coverage','knowledge_min_spread','lambda_initial')
        for key in fixed:setattr(args,key,saved['config'][key])
        if not switched:
            for key in ('teacher_rollout','teacher_ce'):
                if args.mode=='train' and getattr(args,key) is not None and getattr(args,key)!=saved['config'][key]:
                    parser.error('Resume requires unchanged --'+key.replace('_','-'))
                if args.mode=='train' or getattr(args,key) is None:setattr(args,key,saved['config'][key])
        if args.mode=='train':
            for key in ('seed','scenario','timeout_steps'):
                if getattr(args,key)!=saved['config'][key]:parser.error('Resume requires unchanged --'+key.replace('_','-'))
    args.fusion_mode=args.fusion_mode or 'adaptive'
    args.teacher_rollout=args.teacher_rollout or ('off' if switched or args.fusion_mode=='none' else 'on')
    args.teacher_ce=args.teacher_ce or 'off'
    if args.ideal_v_reference is None:args.ideal_v_reference=.75*profile['v_max']
    if args.ideal_w_reference is None:args.ideal_w_reference=2*profile['w_max']/3
    for key in ('v_max','w_max','action_duration'):
        if not np.isfinite(profile[key]) or profile[key]<=0:parser.error('Invalid robot profile '+key)
    if (profile['scan_beams']!=360 or profile['scan_max']!=3.5 or profile['sensor_offset']!=-.032
            or profile['collision_radius']!=.105 or not np.isfinite([profile['scan_angle_min'],profile['scan_angle_increment']]).all()
            or not math.isclose(abs(profile['scan_angle_increment'])*359,2*math.pi,abs_tol=.05)):
        parser.error('Robot profile is incompatible with existing LiDAR/collision conventions')
    for key in ('max_high_decisions','eval_interval_high','eval_episodes','timeout_steps','high_lr','batch_size',
                'replay_capacity','warmup','updates_per_decision','target_sync_decisions','epsilon_decay_decisions',
                'discount_reference_steps','max_grad_norm','teacher_temperature',
                'sensor_timeout','ideal_v_reference','ideal_w_reference','ideal_observation_interval',
                'fusion_c_min','fusion_c_max','knowledge_std_floor','knowledge_min_spread'):
        if not np.isfinite(getattr(args,key)) or getattr(args,key)<=0:parser.error('--'+key.replace('_','-')+' must be positive and finite')
    for key in ('fusion_alpha_max','fixed_alpha','knowledge_min_coverage'):
        if not np.isfinite(getattr(args,key)) or not 0<=getattr(args,key)<=1:parser.error('Invalid '+key)
    if args.fusion_c_max<args.fusion_c_min:parser.error('fusion-c-max must be >= fusion-c-min')
    if not args.batch_size<=args.warmup<=args.replay_capacity or args.replay_capacity<2:parser.error('Require batch <= warmup <= replay capacity, capacity >= 2')
    if not 0<=args.demo_replay_ratio<1 or not np.isfinite(args.demo_replay_ratio):parser.error('demo-replay-ratio must be in [0,1)')
    if not 0<=args.gamma<=1 or not 0<=args.epsilon_final<=args.epsilon_initial<=1:parser.error('Invalid gamma/epsilon range')
    for key in ('lambda_initial','teacher_deviation_weight','teacher_min_progress'):
        if not np.isfinite(getattr(args,key)) or getattr(args,key)<0:parser.error('Invalid '+key)
    if args.teacher_demo_decisions<0 or args.teacher_mixed_end<=args.teacher_demo_decisions:parser.error('Require mixed-end > demo-decisions >= 0')
    if not np.isfinite(args.frontier_weights).all() or min(args.frontier_weights)<0 or sum(args.frontier_weights)<=0:parser.error('Invalid frontier weights')
    if args.ideal_v_reference>profile['v_max'] or args.ideal_w_reference>profile['w_max']:parser.error('Ideal reference speeds exceed robot limits')
    if args.seed<0 or args.scenario_seed<0:parser.error('Seeds must be nonnegative')
    if (args.start is None)!=(args.goal is None) or not np.isfinite([args.yaw]+(args.start or [])+(args.goal or [])).all():parser.error('Invalid start/goal/yaw')
    if args.start is not None and (args.start==args.goal or not OnlineOccupancyMap.inside(np.array([args.start,args.goal])).all()):parser.error('Route must be distinct and inside [-6,6)^2')
    if args.export_world:
        if args.scenario=='all':parser.error('Export requires a single scenario')
        start,goal,yaw=export_world(args.export_world,args.scenario,args.scenario_seed)
        print('world={} start={} goal={} yaw={}'.format(args.export_world.resolve(),start.tolist(),goal.tolist(),math.degrees(yaw)))
        return
    if args.mode=='train' and (args.backend!='sim2d' or args.eval_policy!='student' or args.eval_suite!='validation' or args.eval_executor!='ppo'):
        parser.error('Training requires Sim2D and periodic frozen-PPO validation; use --mode eval for other executor comparisons')
    if args.backend=='gazebo' and (args.eval_executor!='ppo' or args.eval_suite!='validation' or (args.scenario=='all' and args.start is None)):
        parser.error('Gazebo requires --eval-executor ppo and a single scenario or explicit route')
    if args.backend=='sim2d' and args.start is not None:parser.error('Explicit routes require Gazebo')
    if args.mode=='eval' and args.eval_policy=='student' and saved is None:parser.error('Student evaluation requires --checkpoint')
    if args.device=='cuda' and not torch.cuda.is_available():parser.error('CUDA unavailable; select --device cpu')
    config={key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()}
    np.random.seed(args.seed);torch.manual_seed(args.seed);torch.set_num_threads(1)
    agent=HighLevelAgent(config,profile)
    if args.init_high_from_v3 is not None:agent.initialize_from_v3(args.init_high_from_v3)
    counters=dict(high_decisions=0,high_transitions=0,stage_decisions=0,stage_origin=0,equivalent_low_steps=0.,
                  simulated_time=0.,episodes=0,tasks=0,recent_outcomes=[],teacher_queries=0,teacher_valid=0,
                  teacher_executions=0,student_executions=0,teacher_agreements=0,teacher_reasons={key:0 for key in REASONS},
                  teacher_fallbacks=0,knowledge_valid_count=0,knowledge_overrides=0,fusion_executed_overrides=0,fused_neural_agreements=0,neural_knowledge_agreements=0,fused_knowledge_agreements=0,teacher_abstains=0,
                  demo_episodes=0,demo_successes=0,demo_collisions=0,mixed_episodes=0,
                  subgoal_distance_sum=0.,train_wall_seconds=0.,eval_wall_seconds=0.,eval_high_decisions=0,
                  sampling_wall_seconds=0.,update_wall_seconds=0.)
    if saved is not None:
        if args.mode=='train':
            agent.restore(saved,load_replay=not switched)
            counters=dict(saved['counters'])
            if switched:
                counters.update(stage_origin=counters['high_decisions'],stage_decisions=0,recent_outcomes=[],
                                demo_episodes=0,demo_successes=0,demo_collisions=0,mixed_episodes=0)
        else:agent.online.load_state_dict(saved['online'])
    if args.mode=='train' and counters['high_decisions']>=args.max_high_decisions:parser.error('Budget must exceed restored decisions')
    space=SubgoalSpace(profile['scan_angle_min'],profile['scan_angle_increment'])
    ideal=IdealSubgoalExecutor(args.ideal_v_reference,args.ideal_w_reference,args.ideal_observation_interval,profile['collision_radius'])
    needs_ppo=args.mode=='train' or args.eval_executor in ('ppo','both')
    ppo=PPOExecutor(FrozenPPOController(args.low_checkpoint,profile,args.device)) if needs_ppo else None
    need_teacher=agent.needs_knowledge(counters['high_decisions'],args.mode=='eval',args.eval_policy=='teacher')
    teacher=FrontierTeacher(args.frontier_weights,args.teacher_deviation_weight,args.teacher_min_progress,args.knowledge_min_coverage,args.knowledge_min_spread) if need_teacher else None
    with ExitStack() as resources:
        if args.backend=='sim2d':env=Sim2DEnv(profile,args.timeout_steps,args.render=='on')
        else:
            import rospy
            from turtlebot3_env import HighGazeboEnv
            rospy.init_node('frontier_ddqn',anonymous=True)
            if args.start is None:_,start,goal,yaw=make_layout(args.scenario,args.scenario_seed)
            else:start,goal,yaw=args.start,args.goal,math.radians(args.yaw)
            env=HighGazeboEnv(profile,start,goal,yaw,args.timeout_steps,args.robot_model_name,args.sensor_timeout)
        resources.callback(env.close)
        env.show_memory=args.backend=='sim2d' and args.render=='on'
        if args.mode=='eval':
            args.output_dir.mkdir(parents=True,exist_ok=True)
            stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            all_rows=[];summary=[]
            metrics=None
            if args.eval_policy=='student':
                from torch.utils.tensorboard import SummaryWriter
                metrics=resources.enter_context(SummaryWriter(str(args.output_dir/('student_evaluation_'+stamp))))
            evaluation_step=saved['counters']['high_decisions'] if saved is not None else 0
            choices=('ideal','ppo') if args.eval_executor=='both' else (args.eval_executor,)
            for name in choices:
                trace=None
                prefix='teacher_diagnostic' if args.eval_policy=='teacher' else 'student_evaluation'
                if args.trace=='on':
                    handle=resources.enter_context((args.output_dir/(prefix+'_'+name+'_segments_'+stamp+'.csv')).open('w',newline=''))
                    trace=csv.DictWriter(handle,fieldnames=TRACE_FIELDS);trace.writeheader()
                rates,rows=evaluate(agent,env,space,config,ideal if name=='ideal' else ppo,args.eval_suite,trace_writer=trace,teacher=teacher)
                all_rows.extend(rows)
                spl=float(np.mean([r['spl'] for r in rows])) if args.backend=='sim2d' else None
                summary.append(dict(executor=name,checkpoint=str(args.checkpoint),high_decisions=evaluation_step,
                                    episodes=len(rows),fusion_mode=args.fusion_mode,spl=spl,ideal_success_rate=rates['success'] if name=='ideal' else None,
                                    ppo_integrated_success_rate=rates['success'] if name=='ppo' else None,**rates))
                if metrics is not None:
                    for key,value in rates.items():metrics.add_scalar('eval/'+name+'_'+key+'_rate',value,evaluation_step)
                    if spl is not None:metrics.add_scalar('eval/'+name+'_spl',spl,evaluation_step)
            write_rows(args.output_dir/(prefix+'_tasks_'+stamp+'.csv'),all_rows)
            write_rows(args.output_dir/(prefix+'_summary_'+stamp+'.csv'),summary)
            return
        from torch.utils.tensorboard import SummaryWriter
        run_dir=args.output_dir/('frontier_fast_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
        run_dir.mkdir(parents=True)
        writer=resources.enter_context(SummaryWriter(str(run_dir)))
        (run_dir/'config.json').write_text(json.dumps(config,indent=2)+'\n')
        (run_dir/'robot_profile.json').write_text(json.dumps(profile,indent=2)+'\n')
        trace=None
        if args.trace=='on':
            handle=resources.enter_context((run_dir/'segments.csv').open('w',newline=''))
            trace=csv.DictWriter(handle,fieldnames=TRACE_FIELDS);trace.writeheader()
        executor=ideal if args.high_train_executor=='ideal' else ppo
        eval_env=Sim2DEnv(profile,args.timeout_steps,False);eval_env.show_memory=False
        resources.callback(eval_env.close)
        mapping=OnlineOccupancyMap(env.scan_angle_min,env.scan_angle_increment)
        outcomes=deque(counters['recent_outcomes'],maxlen=100);records=[]
        kind=SCENARIOS[counters['tasks']%5] if args.scenario=='all' else args.scenario
        reset_episode(env,space,mapping,kind,args.seed+counters['tasks']);counters['tasks']+=1
        episode_reward=0.;episode_sources=set();run_started=time.perf_counter();train_started=run_started
        timing_keys=('train_wall_seconds','eval_wall_seconds','sampling_wall_seconds','update_wall_seconds',
                     'high_decisions','equivalent_low_steps')
        timing_origin={key:counters[key] for key in timing_keys}
        update_origin=agent.updates
        while counters['high_decisions']<args.max_high_decisions:
            sample_started=time.perf_counter()
            guidance_decisions=counters['high_decisions']
            transition,record=run_segment(agent,env,space,mapping,executor,guidance_decisions,teacher,
                                          exploration_decisions=counters['stage_decisions'])
            counters['sampling_wall_seconds']+=time.perf_counter()-sample_started
            counters['high_decisions']+=1;counters['high_transitions']+=1;counters['stage_decisions']+=1
            final=counters['high_decisions']==args.max_high_decisions
            if final and not (transition['terminated'] or transition['truncated']):
                transition['truncated']=True
                record['reason']='training_budget'
            agent.replay.add(**transition)
            episode_reward+=transition['reward'];episode_sources.add(record['behavior_source'])
            counters['equivalent_low_steps']+=transition['equivalent_low_steps'];counters['simulated_time']+=transition['duration']
            counters[record['behavior_source']+'_executions']+=1
            counters['subgoal_distance_sum']+=math.hypot(record['subgoal_x']-record['x_start'],record['subgoal_y']-record['y_start'])
            if record['teacher_queried']:
                counters['teacher_queries']+=1;counters['teacher_valid']+=int(record['teacher_valid'])
                counters['teacher_reasons'][record['teacher_reason']]+=1
                counters['teacher_agreements']+=int(record['teacher_valid'] and record['teacher_action']==record['student_greedy'])
            counters['teacher_fallbacks']+=int(record['teacher_fallback'])
            counters['teacher_abstains']+=int(record['teacher_queried'] and not record['teacher_valid'])
            counters['knowledge_valid_count']+=int(record['knowledge_valid'])
            counters['knowledge_overrides']+=int(record['knowledge_override'])
            counters['fusion_executed_overrides']+=int(record['fusion_executed_override'])
            counters['fused_neural_agreements']+=int(record['fused_greedy']==record['neural_greedy'])
            counters['neural_knowledge_agreements']+=int(record['knowledge_valid'] and record['knowledge_greedy']==record['neural_greedy'])
            counters['fused_knowledge_agreements']+=int(record['knowledge_valid'] and record['knowledge_greedy']==record['fused_greedy'])
            if trace is not None:trace.writerow(dict(record,scenario=env.kind,seed=env.seed,high_decision=counters['high_decisions']))
            if agent.replay.size>=args.warmup:
                update_started=time.perf_counter()
                for name,value in agent.learn(guidance_decisions).items():
                    group='loss' if name in ('td','teacher','weighted_teacher','total') else 'fusion' if name.startswith('alpha_') else 'stability'
                    writer.add_scalar(group+'/'+name,value,counters['high_decisions'])
                counters['update_wall_seconds']+=time.perf_counter()-update_started
            complete=env.info['outcome']!='running'
            if complete:
                counters['episodes']+=1;outcomes.append(env.info['outcome'])
                writer.add_scalar('train/episode_reward',episode_reward,counters['episodes'])
                for name in OUTCOMES:writer.add_scalar('train/'+name+'_rate',outcomes.count(name)/len(outcomes),counters['episodes'])
                if episode_sources=={'teacher'}:
                    counters['demo_episodes']+=1;counters['demo_successes']+=int(env.info['reached']);counters['demo_collisions']+=int(env.info['collision'])
                elif len(episode_sources)>1:counters['mixed_episodes']+=1
            n=counters['high_decisions'];q=counters['teacher_queries'];v=counters['teacher_valid']
            stats=dict(high_decisions=n,stage_decisions=counters['stage_decisions'],high_transitions=counters['high_transitions'],episodes=counters['episodes'],
                       equivalent_low_steps=counters['equivalent_low_steps'],simulated_time=counters['simulated_time'],
                       gradient_updates=agent.updates,teacher_execution_rate=counters['teacher_executions']/n,
                       student_execution_rate=counters['student_executions']/n,teacher_valid_rate=v/q if q else 0.,
                       student_teacher_agreement=counters['teacher_agreements']/v if v else 0.,
                       mean_subgoal_distance=counters['subgoal_distance_sum']/n,
                       mean_transition_duration=counters['simulated_time']/n,mean_equivalent_low_steps=counters['equivalent_low_steps']/n,
                       epsilon=record['epsilon'],guidance_factor=record['guidance_factor'],
                       lambda_knowledge=record['lambda_value'],p_teacher=record['p_teacher'],
                       state_linear_velocity=record['next_v'],state_angular_velocity=record['next_w'])
            for name,value in stats.items():writer.add_scalar('train/'+name,value,n)
            fusion_stats=dict(alpha=record['alpha'],knowledge_valid_rate=counters['knowledge_valid_count']/n,
                              route_coverage=record['route_coverage'],score_spread=record['score_spread'],
                              neural_knowledge_agreement=counters['neural_knowledge_agreements']/counters['knowledge_valid_count'] if counters['knowledge_valid_count'] else 0.,
                              fused_knowledge_agreement=counters['fused_knowledge_agreements']/counters['knowledge_valid_count'] if counters['knowledge_valid_count'] else 0.,
                              fused_neural_agreement=counters['fused_neural_agreements']/n,
                              knowledge_override_rate=counters['knowledge_overrides']/counters['knowledge_valid_count'] if counters['knowledge_valid_count'] else 0.,
                              executed_override_rate=counters['fusion_executed_overrides']/n,
                              q_neural_std=record['q_neural_std'],q_mix_std=record['q_mix_std'],
                              neural_choice=record['neural_greedy'],knowledge_choice=record['knowledge_greedy'],fused_choice=record['fused_greedy'])
            for name,value in fusion_stats.items():writer.add_scalar('fusion/'+name,value,n)
            writer.add_scalar('replay/demo_count',agent.replay.demo_count,n);writer.add_scalar('replay/student_count',agent.replay.student_count,n)
            for reason,label in zip(REASONS,('direct_goal_count','known_goal_route_count','frontier_count','unavailable_count')):
                writer.add_scalar('teacher/'+label,counters['teacher_reasons'][reason],n)
            if counters['demo_episodes']:
                writer.add_scalar('teacher/demo_success_rate',counters['demo_successes']/counters['demo_episodes'],n)
                writer.add_scalar('teacher/demo_collision_rate',counters['demo_collisions']/counters['demo_episodes'],n)
            writer.add_scalar('teacher/demo_episodes',counters['demo_episodes'],n);writer.add_scalar('teacher/mixed_episodes',counters['mixed_episodes'],n)
            writer.add_scalar('teacher/abstain_count',counters['teacher_abstains'],n)
            writer.add_scalar('teacher/invalid_fallback_count',counters['teacher_fallbacks'],n)
            if n%args.eval_interval_high==0 or final:
                counters['train_wall_seconds']+=time.perf_counter()-train_started
                save_evaluate(agent,eval_env,space,config,counters,outcomes,run_dir,records,writer,ppo,final,teacher)
                train_started=time.perf_counter()
            if complete and not final:
                kind=SCENARIOS[counters['tasks']%5] if args.scenario=='all' else args.scenario
                reset_episode(env,space,mapping,kind,args.seed+counters['tasks']);counters['tasks']+=1
                episode_reward=0.;episode_sources=set()
        timing=dict(train_wall_seconds=counters['train_wall_seconds'],eval_wall_seconds=counters['eval_wall_seconds'],
                    total_wall_seconds=time.perf_counter()-run_started,high_decisions=counters['high_decisions'],
                    equivalent_low_steps=counters['equivalent_low_steps'],gradient_updates=agent.updates,
                    sampling_wall_seconds=counters['sampling_wall_seconds'],update_wall_seconds=counters['update_wall_seconds'])
        timing.update({'run_'+key:counters[key]-timing_origin[key] for key in timing_keys})
        timing['run_gradient_updates']=agent.updates-update_origin
        (run_dir/'timing.json').write_text(json.dumps(timing,indent=2)+'\n')


if __name__=='__main__':main()
