"""Numerical and small real-executor regressions, not navigation-performance tests."""
import ast
import contextlib
import copy
import csv
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT.parent/'kghppo_attention_v5'
sys.path.insert(0,str(ROOT))
import main
from ppo_agent import HighLevelAgent,FrozenPPOController
from util import (OnlineOccupancyMap as Map,ContinuousSubgoalSpace,FrontierTeacher,TeacherRecommendation,
                  high_state,state_tensors,action_from_parameters,perturb_action,HighActor,TwinCritic,HighReplayBuffer)
from sim2d_env import Sim2DEnv,IdealSubgoalExecutor,SCENARIOS,raycast
PROFILE=json.loads((ROOT/'robot_profile.json').read_text())


def config(**overrides):
    result=dict(device='cpu',guidance='on',high_actor_lr=1e-4,high_critic_lr=1e-4,batch_size=2,replay_capacity=32,
                demo_replay_ratio=.25,demo_sample_initial=.75,warmup=2,policy_delay=2,tau=.005,gamma=.99,discount_reference_steps=25.,max_grad_norm=.5,
                exploration_noise=.1,policy_noise=.1,noise_clip=.2,teacher_demo_decisions=2,guidance_decay_decisions=4,imitation_initial=.5,imitation_final=.1,
                eval_episodes=1,scenario='all',trace='off',timeout_steps=800,low_checkpoint=str(main.DEFAULT_LOW),
                frontier_weights=(1.,1.,1.),teacher_min_progress=.05)
    result.update(overrides);return result


def state(occupancy=None,position=(.1,.1),goal=(4.1,.1),yaw=0.,ranges=None):
    m=Map(PROFILE['scan_angle_min'],PROFILE['scan_angle_increment'])
    if occupancy is not None:m.seen[:]=occupancy!=-1;m.log_odds[:]=np.where(occupancy==0,-1.,1.)
    return high_state(m,np.array(position),yaw,np.array(goal),np.full(360,3.5) if ranges is None else ranges)


def add(replay,s,**kwargs):
    values=dict(state=s,proposal=np.array([.4,0.],np.float32),executed_action=np.array([.3,0.],np.float32),action_valid=True,
                reward=1.,next_state=s,terminated=False,truncated=False,duration=5.,equivalent_low_steps=25.,
                teacher_action=np.array([.4,.2],np.float32),teacher_valid=True,behavior_source='student')
    values.update(kwargs);replay.add(**values)


def open_environment(timeout=800,walls=None,goal=(4.,4.),yaw=0.):
    env=Sim2DEnv(PROFILE,timeout);env.show_memory=False;env.reset('door',3)
    env.walls=np.array(walls if walls is not None else [[-6.1,-6.1,-5.9,6.1],[5.9,-6.1,6.1,6.1],[-5.9,-6.1,5.9,-5.9],[-5.9,5.9,5.9,6.1]])
    env.position=np.zeros(2);env.goal_xy=np.array(goal);env.yaw=yaw;env.trajectory=[env.position.copy()]
    env.goal_seen=env.goal_near=False;env.state,env.info=env._observe(False)
    m=Map(env.scan_angle_min,env.scan_angle_increment);m.observe(env.ranges,env.position,env.yaw)
    return env,m


def space():return ContinuousSubgoalSpace(PROFILE['scan_angle_min'],PROFILE['scan_angle_increment'])


class StateNetworkTests(unittest.TestCase):
    def test_state_map_normalization_and_bounds(self):
        s=state(position=(-3.,1.),goal=(3.,-2.),yaw=math.pi/2)
        self.assertEqual(sum(s[k].size for k in ('map','scan','robot')),3966)
        m,l,r=state_tensors(s,'cpu');self.assertEqual(m.shape,(1,3,60,60));self.assertEqual(l.shape,(1,360));self.assertEqual(r.shape,(1,6))
        np.testing.assert_allclose(r[0,:2],[-.5,1/6],atol=1e-7)
        np.testing.assert_allclose(Map.centers([[0,0],[59,59]]),[[-5.9,-5.9],[5.9,5.9]])
        np.testing.assert_array_equal(Map.inside([[-6.,-6.],[6.,0.]]),[True,False])
        mapping=Map(0.,2*math.pi/360)
        with self.assertRaisesRegex(ValueError,'no observations were cropped'):
            mapping.observe(np.full(360,3.5),np.array([5.,0.]),0.)

    def test_independent_encoders_batch_1_64_gradients_and_disk(self):
        actor,critic=HighActor(),TwinCritic()
        sets=[{id(p) for p in model.parameters()} for model in (actor,critic.q1,critic.q2)]
        self.assertFalse(sets[0]&sets[1] or sets[1]&sets[2] or sets[0]&sets[2])
        for count in (1,64):
            maps=torch.zeros(count,3,60,60);scan=torch.ones(count,360);robot=torch.zeros(count,6);robot[:,4]=.5
            parameters=actor(maps,scan,robot);actions=action_from_parameters(parameters,robot)
            self.assertEqual(actions.shape,(count,2))
            self.assertTrue((torch.linalg.vector_norm(actions,dim=-1)<=1.+1e-6).all())
            q1,q2=critic(maps,scan,robot,actions);self.assertEqual(q1.shape,(count,))
            (q1+q2).mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in actor.parameters()))
            actor.zero_grad(set_to_none=True);critic.zero_grad(set_to_none=True)

    def test_angle_boundary_near_goal_minimum_and_world_roundtrip(self):
        robot=torch.zeros(3,6);robot[:2,4]=1.;robot[2,4]=.05
        actions=action_from_parameters(torch.tensor([[-20.,-1.,-1e-8],[-20.,-1.,1e-8],[-20.,1.,0.]]),robot)
        torch.testing.assert_close(actions[0],actions[1],atol=1e-6,rtol=0.)
        self.assertAlmostEqual(float(actions[0].norm())*3.5,.5,places=6)
        self.assertAlmostEqual(float(actions[2].norm())*3.5,.1,places=6)
        s=state(position=(1.,2.),yaw=math.pi/2);point=np.array([1.,0.])
        np.testing.assert_allclose(space().to_world(point,s['robot']),[1.,3.],atol=1e-6)
        np.testing.assert_allclose(space().to_local(space().to_world(point,s['robot']),s['robot']),point,atol=1e-6)

    def test_old_low_and_simulator_sources_unchanged(self):
        specs={'util.py':('Actor','Critic','FuzzyKnowledge','HyperFusion','compute_gae','goal_observation','navigation_reward','SubgoalProgress','OnlineOccupancyMap'),
               'ppo_agent.py':('PPOAgent','FrozenPPOController'),
               'sim2d_env.py':('Sim2DEnv','IdealSubgoalExecutor','DistanceField','make_layout','raycast')}
        for file,names in specs.items():
            old,new=ast.parse((BASE/file).read_text()),ast.parse((ROOT/file).read_text())
            for name in names:
                node=lambda tree:next(n for n in tree.body if getattr(n,'name',None)==name)
                self.assertEqual(ast.dump(node(old)),ast.dump(node(new)),name)
        for name in ('turtlebot3_env.py','eval.py','robot_profile.json'):
            self.assertEqual((ROOT/name).read_bytes(),(BASE/name).read_bytes())


class SafetyTeacherTests(unittest.TestCase):
    def test_original_swept_geometry_parity(self):
        tree=ast.parse((BASE/'util.py').read_text());node=next(n for n in tree.body if getattr(n,'name',None)=='SubgoalSpace')
        namespace=dict(np=np,math=math);exec(compile(ast.Module(body=[node],type_ignores=[]),'<original geometry>','exec'),namespace)
        original=namespace['SubgoalSpace'](PROFILE['scan_angle_min'],PROFILE['scan_angle_increment'])
        for walls in (None,[[1.,-.2,1.2,3.]],[[.9,.25,1.1,2.],[.9,-2.,1.1,-.25]]):
            env,_=open_environment(walls=walls);env.state[362]=1.
            _,mask,_=original.candidates(env.state)
            np.testing.assert_array_equal(space().is_safe(original.points,env.state[:360]*3.5)&(original.radii>.5),mask)

    def test_shorten_same_direction_and_minimum_infeasible(self):
        env,_=open_environment(walls=[[1.,-2.,1.2,2.]])
        proposal=np.array([2.,0.])/3.5
        with patch.object(ContinuousSubgoalSpace,'is_safe',autospec=True,side_effect=ContinuousSubgoalSpace.is_safe) as check:
            point,valid,shortened=space().project(proposal,env.ranges,4.)
        self.assertTrue(valid and shortened);self.assertLess(point[0],.85);self.assertGreater(point[0],.5)
        self.assertEqual(float(point[1]),0.);self.assertEqual(check.call_count,14)
        self.assertTrue(space().is_safe(point,env.ranges)[0])
        env,_=open_environment(walls=[[.4,-2.,.6,2.]])
        point,valid,shortened=space().project(proposal,env.ranges,4.)
        self.assertFalse(valid);self.assertFalse(shortened)
        point,valid,shortened=space().project(np.array([-.6,0.])/3.5,env.ranges,4.)
        self.assertTrue(valid) # Same observation has a feasible other direction, but no automatic redirection.

    def test_direct_goal_and_teacher_abstention(self):
        teacher=FrontierTeacher();s=state(goal=(.4,.1))
        result=teacher.recommend(s,space())
        self.assertTrue(result.valid);self.assertEqual(result.reason,'direct_goal')
        np.testing.assert_allclose(result.action,[.3/3.5,0.],atol=1e-6)
        result=teacher.recommend(state(),space())
        self.assertFalse(result.valid);self.assertEqual(result.view['detail'],'robot_not_free')

    def test_far_frontier_backtracking_and_no_corner_cut(self):
        teacher=FrontierTeacher();occ=np.ones((60,60),np.int8);occ[20:46,29:32]=0;occ[46,29:32]=-1
        s=state(occ,position=(.1,-1.5),goal=(.1,-4.1))
        walls=np.array([[-6.1,-6.1,-.2,6.1],[.4,-6.1,6.1,6.1],[-.2,-6.1,.4,-2.]])
        ranges=raycast(np.array([.1-.032,-1.5]),space().directions,walls)
        s['scan']=ranges.astype(np.float32);result=teacher.recommend(s,space())
        self.assertTrue(result.valid);self.assertEqual(result.reason,'frontier_exploration')
        self.assertGreater(result.action[1],0.)
        self.assertGreater(np.linalg.norm(result.view['reference'][0]-s['robot'][:2]),3.5)
        self.assertTrue(space().is_safe(result.action*3.5,ranges)[0])
        free=np.zeros((2,2),bool);free[0,0]=free[1,1]=True
        self.assertTrue(np.isinf(teacher.search(free,(0,0))[0][1,1]))

    def test_invalid_action_is_terminal_proposal_not_teacher_fallback(self):
        env,m=open_environment(walls=[[.4,-2.,.6,2.]],timeout=4)
        agent=HighLevelAgent(config(guidance='off'),PROFILE)
        proposed=np.array([2.,0.],np.float32)/3.5
        with patch.object(agent,'select_action',return_value=proposed),patch.object(IdealSubgoalExecutor,'execute',side_effect=AssertionError('invalid motion')):
            transition,record=main.run_segment(agent,env,space(),m,IdealSubgoalExecutor(.15,1.),0,deterministic=True)
        self.assertTrue(transition['terminated']);self.assertFalse(transition['truncated']);self.assertEqual(transition['reward'],-100.)
        self.assertEqual(env.info['outcome'],'invalid_subgoal');self.assertEqual(record['duration'],0.)
        np.testing.assert_array_equal(transition['proposal'],proposed);np.testing.assert_array_equal(transition['executed_action'],[0.,0.])
        np.testing.assert_array_equal(transition['state']['map'],transition['next_state']['map'])


class ReplayLearningTests(unittest.TestCase):
    def test_replay_sources_snapshots_memory_and_roundtrip(self):
        b=HighReplayBuffer(64,.25);s=state()
        for _ in range(30):add(b,s,behavior_source='teacher')
        for _ in range(60):add(b,s)
        self.assertEqual((b.demo_count,b.student_count,b.size),(16,48,64))
        indices=b.indices(32);self.assertEqual(len(set(indices)),32);self.assertEqual(int(b.data['behavior_source'][indices].sum()),8)
        saved=b.state_dict();s['robot'][:]=10.;s['map'][:]=1
        self.assertNotEqual(b.robots[0,0],10.)
        restored=HighReplayBuffer(64,.25);restored.load_state_dict(saved)
        for k,v in b.data.items():np.testing.assert_array_equal(v,restored.data[k])
        sample=restored.sample(2,'cpu');self.assertEqual(sample['proposals'].shape,(2,2))
        self.assertFalse(torch.equal(sample['proposals'],sample['executed_actions']))
        self.assertLess((b.maps.nbytes+b.next_maps.nbytes+b.robots.nbytes+b.next_robots.nbytes+b.scans.nbytes+b.next_scans.nbytes+sum(v.nbytes for v in b.data.values()))/64*50000,515e6)

    def test_schedule_delay_soft_update_and_imitation_gradient(self):
        agent=HighLevelAgent(config(teacher_demo_decisions=0,imitation_final=0.),PROFILE)
        for n,g in ((0,1.),(2,.5),(4,0.),(6,0.),(200000,0.)):self.assertEqual(agent.guidance_factor(n),g)
        default=HighLevelAgent(config(teacher_demo_decisions=50000,guidance_decay_decisions=70000),PROFILE)
        for n,e in ((49999,1.),(50000,1.),(85000,.5),(119999,1/70000),(120000,0.),(200000,0.)):
            self.assertAlmostEqual(default.guidance_factor(n),e)
        for _ in range(2):add(agent.replay,state())
        actor_before=copy.deepcopy(agent.actor.state_dict());target_before=copy.deepcopy(agent.critic_target.state_dict())
        result=agent.update(0);self.assertEqual(result['actor_updated'],0.)
        for k,v in actor_before.items():self.assertTrue(torch.equal(v,agent.actor.state_dict()[k]))
        for k,v in target_before.items():self.assertTrue(torch.equal(v,agent.critic_target.state_dict()[k]))
        result=agent.update(0);self.assertEqual(result['actor_updated'],1.);self.assertGreater(result['imitation'],0.)
        self.assertTrue(any(not torch.equal(v,agent.actor.state_dict()[k]) for k,v in actor_before.items()))
        for k,v in target_before.items():torch.testing.assert_close(agent.critic_target.state_dict()[k],v*.995+agent.critic.state_dict()[k]*.005,atol=1e-7,rtol=1e-5)
        agent.actor.zero_grad(set_to_none=True);agent.critic.zero_grad(set_to_none=True)
        batch=agent.replay.sample(2,'cpu')
        objective=agent.actor_objective(batch,.5);objective['imitation'].backward()
        self.assertTrue(any(p.grad is not None for p in agent.actor.parameters()))
        self.assertTrue(all(p.grad is None for p in agent.critic.parameters()))
        agent.update(6);result=agent.update(6);self.assertEqual(result['weighted_imitation'],0.)

    def test_td3_min_target_true_proposals_and_truncation(self):
        class ConstantQ(nn.Module):
            def __init__(self,value):super().__init__();self.value=nn.Parameter(torch.tensor(float(value)))
            def forward(self,m,l,r,p):return self.value.expand(len(m))+p[:,0]*0.
        class ConstantTwin(nn.Module):
            def __init__(self,a,b):super().__init__();self.q1,self.q2=ConstantQ(a),ConstantQ(b)
            def forward(self,m,l,r,p):return self.q1(m,l,r,p),self.q2(m,l,r,p)
        agent=HighLevelAgent(config(policy_noise=0.,teacher_demo_decisions=0),PROFILE)
        agent.critic=ConstantTwin(0.,3.);agent.critic_target=ConstantTwin(5.,2.).requires_grad_(False)
        agent.critic_optimizer=torch.optim.Adam(agent.critic.parameters(),lr=1e-4)
        maps,scan,robot=state_tensors(state(),'cpu');states=(maps.expand(3,-1,-1,-1),scan.expand(3,-1),robot.expand(3,-1))
        b=dict(states=states,next_states=states,proposals=torch.tensor([[.4,0.]]*3),executed_actions=torch.zeros(3,2),
               rewards=torch.tensor([1.,1.,-100.]),terminated=torch.tensor([True,False,True]),truncated=torch.tensor([False,True,False]),
               equivalent_low_steps=torch.tensor([25.,37.5,0.]),action_valid=torch.tensor([True,True,False]),teacher_valid=torch.zeros(3,dtype=torch.bool),behavior_source=torch.zeros(3,dtype=torch.uint8))
        with patch.object(agent.replay,'sample',return_value=b),patch.object(agent.critic,'forward',wraps=agent.critic.forward) as used:
            result=agent.update(0)
        expected=torch.tensor([1.,1.+.99**1.5*2.,-100.])
        self.assertAlmostEqual(result['critic1_loss'],float(nn.functional.smooth_l1_loss(torch.zeros(3),expected)),places=3)
        self.assertAlmostEqual(result['critic2_loss'],float(nn.functional.smooth_l1_loss(torch.full((3,),3.),expected)),places=3)
        torch.testing.assert_close(used.call_args.args[3],b['proposals'])

    def test_checkpoint_preserves_all_modules_optimizers_replay_and_rng(self):
        agent=HighLevelAgent(config(teacher_demo_decisions=0),PROFILE)
        for _ in range(2):add(agent.replay,state())
        agent.update(0);agent.update(1)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model.pt';agent.save(path,dict(high_decisions=2))
            saved=torch.load(path,weights_only=False,map_location='cpu');self.assertEqual((saved['algorithm'],saved['version']),('FRONTIER_TD3',5))
            numpy_sample=np.random.random();torch_sample=torch.rand(1)
            restored=HighLevelAgent(config(),PROFILE);restored.restore(saved)
            self.assertEqual(np.random.random(),numpy_sample);torch.testing.assert_close(torch.rand(1),torch_sample)
            for name in ('actor','critic','actor_target','critic_target'):
                for k,v in getattr(agent,name).state_dict().items():self.assertTrue(torch.equal(v,getattr(restored,name).state_dict()[k]))
            self.assertEqual(restored.replay.size,2);self.assertEqual(restored.actor_updates,1)
            self.assertEqual(len(restored.actor_optimizer.state),len(agent.actor_optimizer.state))


class FlowTests(unittest.TestCase):
    def test_all_five_scenes_both_executors_low_frozen_and_pure_actor_eval(self):
        agent=HighLevelAgent(config(),PROFILE);controller=FrozenPPOController(main.DEFAULT_LOW,PROFILE,'cpu')
        weights={n:copy.deepcopy(getattr(controller.agent,n).state_dict()) for n in ('actor','critic','fuzzy','fusion')}
        for i,kind in enumerate(SCENARIOS):
            for executor in (IdealSubgoalExecutor(.15,1.),main.PPOExecutor(controller)):
                env=Sim2DEnv(PROFILE,4);env.show_memory=False;m=Map(env.scan_angle_min,env.scan_angle_increment)
                main.reset_episode(env,space(),m,kind,3+i)
                transition,record=main.run_segment(agent,env,space(),m,executor,0,FrontierTeacher());agent.replay.add(**transition)
                self.assertTrue(np.isfinite(transition['reward']))
        agent.update(0);agent.update(1)
        before=copy.deepcopy(agent.actor.state_dict())
        for executor in (IdealSubgoalExecutor(.15,1.),main.PPOExecutor(controller)):
            env=Sim2DEnv(PROFILE,3);env.show_memory=False
            with patch.object(FrontierTeacher,'__init__',side_effect=AssertionError('Teacher in eval')),patch.object(FrontierTeacher,'search',side_effect=AssertionError('planning in eval')),contextlib.redirect_stdout(io.StringIO()):
                rates,rows=main.evaluate(agent,env,space(),config(),executor)
            self.assertAlmostEqual(sum(rates.values()),1.);self.assertEqual(rows[0]['seed'],5000000)
        for k,v in before.items():self.assertTrue(torch.equal(v,agent.actor.state_dict()[k]))
        for name,values in weights.items():
            module=getattr(controller.agent,name);self.assertTrue(all(not p.requires_grad for p in module.parameters()))
            for k,v in values.items():self.assertTrue(torch.equal(v,module.state_dict()[k]))

    def test_behavior_exits_but_residual_teacher_labels_continue(self):
        agent=HighLevelAgent(config(),PROFILE);env,m=open_environment(timeout=3)
        teacher=FrontierTeacher();original=teacher.recommend
        with patch.object(teacher,'recommend',wraps=original) as recommended:
            _,record=main.run_segment(agent,env,space(),m,IdealSubgoalExecutor(.15,1.),6,teacher)
        self.assertTrue(record['teacher_queried']);self.assertEqual(recommended.call_count,1)
        self.assertEqual(record['behavior_source'],'student');self.assertEqual(record['teacher_execution_probability'],0.)
        self.assertAlmostEqual(record['imitation_coefficient'],.1)
        for overrides in (dict(imitation_final=0.),dict(guidance='off')):
            other=HighLevelAgent(config(**overrides),PROFILE);env,m=open_environment(timeout=3)
            with patch.object(teacher,'recommend',side_effect=AssertionError('Teacher when coefficient is zero')):
                _,record=main.run_segment(other,env,space(),m,IdealSubgoalExecutor(.15,1.),6,teacher)
            self.assertFalse(record['teacher_queried']);self.assertEqual(record['imitation_coefficient'],0.)

    def test_shortened_transition_remembers_both_actions_and_real_next_state(self):
        agent=HighLevelAgent(config(guidance='off'),PROFILE);env,m=open_environment(timeout=800,walls=[[1.,-2.,1.2,2.]])
        proposal=np.array([2.,0.],np.float32)/3.5
        with patch.object(agent,'select_action',return_value=proposal):
            t,r=main.run_segment(agent,env,space(),m,IdealSubgoalExecutor(.15,1.),0,deterministic=True)
        self.assertTrue(r['shortened']);self.assertLess(float(t['executed_action'][0]),float(t['proposal'][0]))
        self.assertGreater(t['duration'],0.);self.assertTrue(np.array_equal(t['next_state']['map'],m.snapshot()))
        self.assertAlmostEqual(r['reward'],sum(r[k] for k in ('r_arrival','r_step','r_dist','r_collision','r_invalid_subgoal')))

    def test_render_offscreen_close_continues(self):
        import matplotlib
        matplotlib.use('Agg')
        with patch.object(matplotlib,'use'):
            env=Sim2DEnv(PROFILE,3,True);env.show_memory=True;m=Map(env.scan_angle_min,env.scan_angle_increment)
            main.reset_episode(env,space(),m,'u_wall',3)
            main.run_segment(HighLevelAgent(config(),PROFILE),env,space(),m,IdealSubgoalExecutor(.15,1.),0,FrontierTeacher())
            env.viewer.figure.savefig('/tmp/frontier_td3_viewer.png');env.viewer.close();env.refresh();env.close()

    def test_real_cli_strict_budget_periodic_ppo_and_v5_restore(self):
        with tempfile.TemporaryDirectory() as d:
            args=['main.py','--device','cpu','--max-high-decisions','6','--eval-interval-high','3','--eval-episodes','1','--timeout-steps','3',
                  '--batch-size','2','--warmup','2','--replay-capacity','32','--teacher-demo-decisions','2','--guidance-decay-decisions','4','--trace','on','--output-dir',d]
            with patch.object(sys,'argv',args),patch.object(main,'FrozenPPOController',wraps=FrozenPPOController) as loaded,contextlib.redirect_stdout(io.StringIO()) as stdout:
                main.main()
            self.assertEqual(loaded.call_count,1);self.assertEqual(sum(line.startswith('eval executor=ppo') for line in stdout.getvalue().splitlines()),2)
            self.assertEqual(sum(line.startswith('teacher_eval executor=ppo') for line in stdout.getvalue().splitlines()),1)
            run=next(Path(d).glob('frontier_td3_*'));saved=torch.load(run/'last.pt',weights_only=False,map_location='cpu')
            self.assertEqual(saved['counters']['high_decisions'],6);self.assertEqual(saved['replay']['size'],4)
            self.assertEqual(saved['updates'],3);self.assertEqual(saved['actor_updates'],2)
            self.assertEqual(saved['imitation_updates'],1)
            rows=list(csv.DictReader(io.StringIO((run/'segments.csv').read_text())))
            self.assertEqual(len(rows),6);self.assertEqual([r['executor'] for r in rows],['ideal']*2+['ppo']*4)
            self.assertTrue(all(r['teacher_queried']=='True' for r in rows))
            self.assertEqual(saved['phase'],'regularized_rl')
            self.assertNotIn('guidance_state',saved)
            self.assertTrue((run/'teacher_baseline.json').exists())
            self.assertEqual(len(list(run.glob('ppo_tasks_high_*.csv'))),2)
            resume=Path(d)/'resume';args[args.index('--output-dir')+1]=str(resume);args[args.index('--max-high-decisions')+1]='8';args+=['--checkpoint',str(run/'last.pt')]
            with patch.object(sys,'argv',args),contextlib.redirect_stdout(io.StringIO()) as resumed_output:main.main()
            self.assertNotIn('teacher_eval',resumed_output.getvalue())
            restored=next(resume.glob('frontier_td3_*'));last=torch.load(restored/'last.pt',weights_only=False,map_location='cpu')
            self.assertEqual(last['replay']['size'],6);self.assertEqual(last['counters']['high_decisions'],8)
            self.assertEqual(last['updates'],5)
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            events=EventAccumulator(str(run));events.Reload()
            self.assertIn('eval/ppo_success_rate',events.Tags()['scalars'])
            self.assertEqual([e.step for e in events.Scalars('eval/ppo_success_rate')],[3,6])


class GuidanceTests(unittest.TestCase):
    def baseline(self):
        return dict(rates=dict(success=.5,collision=0.,timeout=0.,invalid_subgoal=0.,teacher_abstain=.5),
                    rows=[dict(policy='teacher',executor='ppo',scenario='u_wall',seed=5000000,outcome='success',high_decisions=1,spl=.5)],spec={})

    def test_fixed_schedule_boundaries_and_no_readiness_state(self):
        a=HighLevelAgent(config(teacher_demo_decisions=50000,guidance_decay_decisions=70000),PROFILE)
        for n,g,phase in ((0,1.,'imitation'),(49999,1.,'imitation'),(50000,1.,'fade'),
                          (85000,.5,'fade'),(119999,1/70000,'fade'),(120000,0.,'regularized_rl'),(200000,0.,'regularized_rl')):
            self.assertAlmostEqual(a.guidance_factor(n),g);self.assertEqual(a.phase(n),phase)
        a.teacher_baseline=self.baseline()
        self.assertEqual(a.guidance_factor(200000),0.)
        self.assertFalse(hasattr(a,'observe_evaluation'));self.assertFalse(hasattr(a,'guidance_state'))
        off=HighLevelAgent(config(guidance='off'),PROFILE)
        self.assertEqual(off.guidance_factor(0),0.);self.assertEqual(off.phase(0),'rl')

    def test_initial_actor_is_pure_bc_and_q_normalization_detaches_scale(self):
        a=HighLevelAgent(config(imitation_final=0.),PROFILE)
        for _ in range(2):add(a.replay,state())
        b=a.replay.sample(2,'cpu')
        with patch.object(a.critic.q1,'forward',side_effect=AssertionError('RL used during BC')):
            objective=a.actor_objective(b,1.);objective['loss'].backward()
        self.assertEqual(float(objective['weighted_rl']),0.)
        self.assertTrue(any(p.grad is not None for p in a.actor.parameters()))
        self.assertTrue(all(p.grad is None for p in a.critic.parameters()))
        class ScaledQ(nn.Module):
            def __init__(self,value):super().__init__();self.value=value
            def forward(self,m,l,r,p):return self.value*(2.+p[:,0])
        gradients=[]
        for scale in (10.,100.):
            a.critic.q1=ScaledQ(scale);a.actor.zero_grad(set_to_none=True)
            objective=a.actor_objective(b,.5)
            self.assertFalse(objective['q_scale'].requires_grad)
            grad=torch.autograd.grad(objective['actor_rl'],tuple(a.actor.parameters()))
            gradients.append(torch.cat([g.flatten() for g in grad]))
            torch.testing.assert_close(objective['loss'],.5*objective['actor_rl']+.25*objective['imitation'])
        self.assertGreater(float(gradients[0].norm()),0.)
        torch.testing.assert_close(gradients[0],gradients[1],atol=1e-6,rtol=1e-4)
        b['teacher_actions'][:]=float('nan')
        objective=a.actor_objective(b,0.)
        self.assertTrue(torch.isfinite(objective['loss']));self.assertEqual(float(objective['weighted_imitation']),0.)

    def test_unlabelled_bc_batch_skips_actor_and_critic(self):
        a=HighLevelAgent(config(teacher_demo_decisions=100),PROFILE)
        for _ in range(2):add(a.replay,state())
        a.update(0);a.update(1)
        actor=copy.deepcopy(a.actor.state_dict());target=copy.deepcopy(a.critic_target.state_dict())
        steps=[v['step'].clone() for v in a.actor_optimizer.state.values()]
        a.replay.data['teacher_valid'][:]=False
        a.update(2);result=a.update(3)
        self.assertEqual(result['actor_updated'],0.);self.assertEqual(result['actor_skipped_no_labels'],1.)
        self.assertEqual(a.actor_updates,1)
        for k,v in actor.items():self.assertTrue(torch.equal(v,a.actor.state_dict()[k]))
        for before,after in zip(steps,a.actor_optimizer.state.values()):self.assertTrue(torch.equal(before,after['step']))
        self.assertTrue(all(torch.equal(v,a.critic_target.state_dict()[k]) for k,v in target.items()))
        self.assertEqual(a.updates,0);self.assertEqual(len(a.critic_optimizer.state),0)

    def test_dynamic_demo_quota_preserves_storage_and_no_duplicate_sampling(self):
        a=HighLevelAgent(config(replay_capacity=128),PROFILE)
        for _ in range(64):add(a.replay,state(),behavior_source='teacher')
        for _ in range(128):add(a.replay,state())
        self.assertEqual((a.replay.demo_capacity,a.replay.demo_count,a.replay.student_count),(32,32,96))
        for n,fraction,demos in ((0,.75,24),(4,.5,16),(6,.25,8)):
            self.assertAlmostEqual(a.demo_sample_fraction(n),fraction)
            ids=a.replay.indices(32,fraction)
            self.assertEqual(len(set(ids)),32);self.assertEqual(int(a.replay.data['behavior_source'][ids].sum()),demos)
        b=HighReplayBuffer(32,.25)
        for _ in range(2):add(b,state(),behavior_source='teacher')
        for _ in range(24):add(b,state())
        ids=b.indices(16,.75);self.assertEqual(int(b.data['behavior_source'][ids].sum()),2)
        self.assertEqual(len(set(ids)),16)

    def test_teacher_abstention_never_calls_actor_and_is_not_invalid_action(self):
        a=HighLevelAgent(config(),PROFILE);env=Sim2DEnv(PROFILE,3);env.show_memory=False
        teacher=FrontierTeacher()
        with patch.object(a,'select_action',side_effect=AssertionError('Teacher fallback to Actor')),patch.object(teacher,'recommend',return_value=TeacherRecommendation.unavailable('test')),contextlib.redirect_stdout(io.StringIO()):
            rates,rows=main.evaluate(a,env,space(),config(),IdealSubgoalExecutor(.15,1.),policy='teacher',teacher=teacher)
        self.assertEqual(rates['teacher_abstain'],1.);self.assertEqual(rates['invalid_subgoal'],0.)
        self.assertEqual(rows[0]['outcome'],'teacher_abstain');self.assertEqual(rows[0]['duration'],0.)
        self.assertEqual(a.replay.size,0)

    def test_save_before_eval_no_schedule_mutation_and_baseline_reuse(self):
        from unittest.mock import Mock
        a=HighLevelAgent(config(),PROFILE);a.teacher_baseline=self.baseline();a.begin_ppo_training()
        counter=dict(high_decisions=2,eval_seconds=0.,eval_high_decisions=0)
        rates=dict(success=0.,collision=0.,timeout=1.,invalid_subgoal=0.)
        rows=[dict(policy='actor',executor='ppo',scenario='u_wall',seed=5000000,outcome='timeout',high_decisions=1,spl=0.)]
        records=[];writer=Mock();weights=copy.deepcopy(a.actor.state_dict())
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            def evaluate(*args,**kwargs):
                saved=torch.load(root/('high_{:06d}.pt'.format(counter['high_decisions'])),weights_only=False,map_location='cpu')
                self.assertEqual(saved['version'],5);self.assertNotIn('guidance_state',saved)
                return rates,rows
            with patch.object(main,'evaluate',side_effect=evaluate):
                main.save_evaluate(a,None,None,config(),counter,[],root,records,writer,None,False)
                counter['high_decisions']=6
                main.save_evaluate(a,None,None,config(),counter,[],root,records,writer,None,True)
            saved=torch.load(root/'last.pt',weights_only=False,map_location='cpu')
            self.assertEqual(saved['phase'],'regularized_rl');self.assertEqual(len(records),2);self.assertEqual(saved['updates'],0)
            self.assertEqual(saved['counters']['eval_high_decisions'],2)
            restored=HighLevelAgent(config(),PROFILE);restored.restore(saved)
            self.assertEqual(restored.guidance_factor(6),0.)
            with patch.object(main,'evaluate',side_effect=AssertionError('baseline repeated')):
                self.assertEqual(main.teacher_baseline(restored,None,None,config(),None,root),0.)
            self.assertTrue((root/'teacher_baseline.json').exists())
            self.assertNotIn('readiness',records[0])
        for k,v in weights.items():self.assertTrue(torch.equal(v,a.actor.state_dict()[k]))

    def test_guidance_off_never_constructs_teacher(self):
        with tempfile.TemporaryDirectory() as d:
            args=['main.py','--device','cpu','--guidance','off','--max-high-decisions','2','--eval-interval-high','2',
                  '--eval-episodes','1','--timeout-steps','2','--batch-size','2','--warmup','2','--replay-capacity','16','--output-dir',d]
            with patch.object(sys,'argv',args),patch.object(FrontierTeacher,'__init__',side_effect=AssertionError('Teacher in off mode')),contextlib.redirect_stdout(io.StringIO()):
                main.main()
            run=next(Path(d).glob('frontier_td3_v5_*'))
            self.assertFalse((run/'teacher_baseline.json').exists())
            saved=torch.load(run/'last.pt',weights_only=False,map_location='cpu')
            self.assertEqual(saved['phase'],'rl');self.assertIsNone(saved['teacher_baseline'])

    def test_cli_real_schedule_runs_all_phases_and_ppo_after_exit(self):
        with tempfile.TemporaryDirectory() as d:
            args=['main.py','--device','cpu','--max-high-decisions','20','--eval-interval-high','5','--eval-episodes','1',
                  '--timeout-steps','1','--batch-size','2','--warmup','2','--replay-capacity','64',
                  '--teacher-demo-decisions','5','--guidance-decay-decisions','7',
                  '--student-collection-start','2','--student-collection-interval','2','--trace','on','--output-dir',d]
            with patch.object(sys,'argv',args),contextlib.redirect_stdout(io.StringIO()):main.main()
            run=next(Path(d).glob('frontier_td3_v5_*'));saved=torch.load(run/'last.pt',weights_only=False,map_location='cpu')
            self.assertEqual(saved['phase'],'regularized_rl');self.assertNotIn('guidance_state',saved)
            self.assertEqual(saved['updates'],14);self.assertEqual(saved['replay']['size'],15)
            self.assertEqual(saved['stage'],'ppo');self.assertEqual(saved['imitation_updates'],3)
            rows=list(csv.DictReader(io.StringIO((run/'segments.csv').read_text())))
            for i,row in enumerate(rows):
                expected=max(1.-max(i-5,0)/7,0.)
                self.assertAlmostEqual(float(row['guidance_factor']),expected)
                self.assertAlmostEqual(float(row['imitation_coefficient']),.1+.4*expected)
                self.assertAlmostEqual(float(row['rl_weight']),1.-expected)
                collection=row['student_collection']=='True'
                self.assertEqual(row['executor'],'ideal' if i<5 else 'ppo')
                self.assertAlmostEqual(float(row['teacher_execution_probability']),0. if collection else expected)
                if collection:self.assertEqual(row['behavior_source'],'student')
                self.assertEqual(row['teacher_queried'],'True')
            self.assertTrue(any(i>=12 and r['executor']=='ppo' for i,r in enumerate(rows)))
            self.assertEqual(saved['counters']['ppo_decisions'],sum(r['executor']=='ppo' for r in rows))
            self.assertEqual(saved['counters']['ideal_decisions']+saved['counters']['ppo_decisions'],20)
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            events=EventAccumulator(str(run));events.Reload()
            actor_steps=events.Scalars('optimization/actor_updated')
            rl_steps=events.Scalars('optimization/weighted_rl');bc_steps=events.Scalars('optimization/weighted_imitation')
            self.assertTrue(any(e.value!=0. and 6<e.step<=12 for e in rl_steps))
            self.assertTrue(any(e.step>12 and e.value>0. for e in bc_steps))
            self.assertTrue(any(e.step>12 and e.value==1. for e in actor_steps))
            args[args.index('--max-high-decisions')+1]='22';resume=Path(d)/'resume'
            args[args.index('--output-dir')+1]=str(resume);args+=['--checkpoint',str(run/'last.pt')]
            with patch.object(sys,'argv',args),contextlib.redirect_stdout(io.StringIO()) as resumed:main.main()
            self.assertNotIn('teacher_eval',resumed.getvalue())
            final=torch.load(next(resume.glob('frontier_td3_v5_*'))/'last.pt',weights_only=False,map_location='cpu')
            self.assertEqual(final['phase'],'regularized_rl');self.assertEqual(final['counters']['high_decisions'],22)
            self.assertEqual(final['replay']['size'],17)

    def test_old_version_rejected_and_paired_manual_evaluation(self):
        with tempfile.TemporaryDirectory() as d:
            args=['main.py','--device','cpu','--max-high-decisions','2','--eval-interval-high','2','--eval-episodes','1','--timeout-steps','2',
                  '--batch-size','2','--warmup','2','--replay-capacity','16','--output-dir',d]
            with patch.object(sys,'argv',args),contextlib.redirect_stdout(io.StringIO()):main.main()
            run=next(Path(d).glob('frontier_td3_v5_*'))
            saved=torch.load(run/'last.pt',weights_only=False,map_location='cpu');saved['version']=4
            old=Path(d)/'v1.pt';torch.save(saved,old)
            train=args+['--checkpoint',str(old)]
            with patch.object(sys,'argv',train),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as error:main.main()
            self.assertEqual(error.exception.code,2)
            result_dir=Path(d)/'eval'
            evaluate=['main.py','--mode','eval','--device','cpu','--checkpoint',str(run/'last.pt'),'--eval-policy','both','--eval-executor','ideal',
                      '--eval-episodes','1','--timeout-steps','2','--output-dir',str(result_dir)]
            with patch.object(sys,'argv',evaluate),contextlib.redirect_stdout(io.StringIO()):main.main()
            tasks=list(csv.DictReader(io.StringIO(next(result_dir.glob('evaluation_tasks*')).read_text())))
            self.assertEqual({r['policy'] for r in tasks},{'actor','teacher'})
            self.assertEqual({r['seed'] for r in tasks},{'5000000'})
            self.assertTrue(list(result_dir.glob('evaluation_comparison*')))


class V3LearningTests(unittest.TestCase):
    def test_shared_scan_state_and_spatial_marks_without_velocity(self):
        env,m=open_environment()
        before=high_state(m,env.position,env.yaw,env.goal_xy,env.ranges)
        env.velocity=np.array([.2,-1.5])
        after=high_state(m,env.position,env.yaw,env.goal_xy,env.ranges)
        for key in before:np.testing.assert_array_equal(before[key],after[key])
        np.testing.assert_allclose(env.low_state()[360:362],[1.,-1.])
        s=state(position=(-3.1,1.1),goal=(2.1,-2.1))
        maps,scan,robot=state_tensors(s,'cpu')
        self.assertEqual(maps.shape,(1,3,60,60));torch.testing.assert_close(scan,torch.ones(1,360))
        for channel,position in ((1,s['robot'][:2]),(2,s['robot'][4:6])):
            peak=np.unravel_index(int(maps[0,channel].argmax()),(60,60))
            np.testing.assert_allclose(Map.centers(peak),position,atol=1e-6)
        original=s['scan'].copy();env.ranges[:]=0.;np.testing.assert_array_equal(s['scan'],original)

    def test_teacher_uses_only_public_snapshot_and_scan_changes_visibility(self):
        teacher=FrontierTeacher();s=state(goal=(.4,.1))
        first=teacher.recommend(s,space());second=teacher.recommend(copy.deepcopy(s),space())
        self.assertEqual(first.reason,second.reason);np.testing.assert_array_equal(first.action,second.action)
        blocked=copy.deepcopy(s);blocked['scan'][:]=.2
        np.testing.assert_array_equal(s['map'],blocked['map']);np.testing.assert_array_equal(s['robot'],blocked['robot'])
        self.assertTrue(first.valid);self.assertFalse(teacher.recommend(blocked,space()).valid)
        m1,l1,r1=state_tensors(s,'cpu');m2,l2,r2=state_tensors(blocked,'cpu')
        torch.testing.assert_close(m1,m2);torch.testing.assert_close(r1,r2);self.assertFalse(torch.equal(l1,l2))

    def test_circular_noise_wrap_and_direction_gradients(self):
        robot=torch.zeros(2,6);robot[:,4]=1.
        parameters=torch.tensor([[0.,-1.,1e-5],[0.,-1.,-1e-5]],requires_grad=True)
        proposals=action_from_parameters(parameters,robot)
        noisy=perturb_action(proposals,robot,torch.tensor([[0.,.02],[0.,-.02]]))
        self.assertTrue((noisy[:,0]<0.).all());self.assertLess(float((noisy-proposals).norm(dim=-1).max()),.05)
        proposals[:,1].sum().backward();self.assertTrue(torch.isfinite(parameters.grad).all())
        self.assertGreater(float(parameters.grad[:,2].abs().min()),0.)

    def test_radial_direction_bc_has_expected_value_and_no_rl_gradient(self):
        class FixedActor(nn.Module):
            def __init__(self):super().__init__();self.parameters_out=nn.Parameter(torch.tensor([[0.,1.,0.]]))
            def forward(self,*states):return self.parameters_out
        a=HighLevelAgent(config(),PROFILE);a.actor=FixedActor()
        tensors=state_tensors(state(),'cpu')
        batch=dict(states=tensors,teacher_valid=torch.ones(1,dtype=torch.bool),teacher_actions=torch.tensor([[0.,2./3.5]]))
        with patch.object(a.critic.q1,'forward',side_effect=AssertionError('RL in BC')):
            objective=a.actor_objective(batch,1.)
        self.assertAlmostEqual(float(objective['imitation']),1.,places=6)
        self.assertAlmostEqual(float(objective['teacher_angle_error_deg']),90.,places=5)
        objective['loss'].backward();self.assertNotEqual(float(a.actor.parameters_out.grad[0,2]),0.)
        self.assertTrue(all(p.grad is None for p in a.critic.parameters()))

    def test_replay_preserves_both_scans_and_snapshot_precision(self):
        b=HighReplayBuffer(8,.25);s=state();n=state(ranges=np.linspace(.151,3.5,360,dtype=np.float32))
        add(b,s,next_state=n,teacher_valid=True);before=n['scan'].copy();n['scan'][:]=0.;s['scan'][:]=0.
        idx=b.demo_capacity;np.testing.assert_array_equal(b.next_scans[idx],before)
        self.assertEqual(b.scans.dtype,np.float32)
        saved=b.state_dict();restored=HighReplayBuffer(8,.25);restored.load_state_dict(saved)
        np.testing.assert_array_equal(restored.next_scans[idx],before)
        batch=restored.sample(1,'cpu');torch.testing.assert_close(batch['next_states'][1][0],torch.tensor(before)/3.5)
        self.assertTrue(batch['teacher_valid'][0]);self.assertFalse(batch['behavior_source'][0])

    def test_student_collection_keeps_real_actor_action_and_teacher_label(self):
        a=HighLevelAgent(config(teacher_demo_decisions=50000),PROFILE);env,m=open_environment();teacher=FrontierTeacher()
        actor=np.array([-.6,0.],np.float32)/3.5;label=np.array([.6,0.],np.float32)/3.5
        recommendation=TeacherRecommendation(label,True,'test',dict(detail='test',frontiers=np.empty((0,2)),path=np.empty((0,2))))
        with patch.object(a,'select_action',return_value=actor) as select,patch.object(teacher,'recommend',return_value=recommendation):
            t,r=main.run_segment(a,env,space(),m,IdealSubgoalExecutor(.15,1.),5000,teacher,student_collection=True)
        self.assertTrue(select.call_args.args[1]);self.assertEqual(r['behavior_source'],'student')
        self.assertTrue(r['teacher_valid']);self.assertEqual(r['teacher_execution_probability'],0.)
        np.testing.assert_array_equal(t['proposal'],actor);np.testing.assert_array_equal(t['teacher_action'],label)
        self.assertLess(r['x_end'],r['x_start']);self.assertGreater(t['duration'],0.)
        a.replay.add(**t);self.assertEqual(a.replay.student_count,1);self.assertEqual(a.replay.demo_count,0)

    def test_collection_blocks_cover_all_five_scenes(self):
        with tempfile.TemporaryDirectory() as d:
            args=['main.py','--device','cpu','--max-high-decisions','54','--eval-interval-high','54','--eval-episodes','1',
                  '--timeout-steps','1','--batch-size','2','--warmup','2','--replay-capacity','128',
                  '--student-collection-start','2','--trace','on','--output-dir',d]
            with patch.object(sys,'argv',args),contextlib.redirect_stdout(io.StringIO()):main.main()
            run=next(Path(d).glob('frontier_td3_v5_*'))
            rows=list(csv.DictReader(io.StringIO((run/'segments.csv').read_text())))
            selected=[r for r in rows if r['student_collection']=='True']
            self.assertEqual(len(selected),5);self.assertEqual({r['scenario'] for r in selected},set(SCENARIOS))
            eligible=rows[2:52]
            for start in range(0,50,10):self.assertEqual(sum(r['student_collection']=='True' for r in eligible[start:start+10]),1)

    def test_cli_collection_schedule_counts_budget_and_restores(self):
        with tempfile.TemporaryDirectory() as d:
            args=['main.py','--device','cpu','--max-high-decisions','8','--eval-interval-high','8','--eval-episodes','1',
                  '--timeout-steps','1','--batch-size','2','--warmup','2','--replay-capacity','32',
                  '--student-collection-start','2','--student-collection-interval','2','--trace','on','--output-dir',d]
            with patch.object(sys,'argv',args),contextlib.redirect_stdout(io.StringIO()):main.main()
            run=next(Path(d).glob('frontier_td3_v5_*'));saved=torch.load(run/'last.pt',map_location='cpu',weights_only=False)
            rows=list(csv.DictReader(io.StringIO((run/'segments.csv').read_text())))
            self.assertEqual(len(rows),8);self.assertEqual(saved['counters']['high_decisions'],8)
            selected=[i for i,r in enumerate(rows) if r['student_collection']=='True']
            self.assertEqual(selected,[3,4,7]);self.assertEqual(saved['counters']['student_collection_decisions'],3)
            for i in selected:
                self.assertEqual(rows[i]['behavior_source'],'student');self.assertEqual(rows[i]['teacher_queried'],'True')
            args[args.index('--max-high-decisions')+1]='10';resume=Path(d)/'resume';args[args.index('--output-dir')+1]=str(resume)
            args+=['--checkpoint',str(run/'last.pt')]
            with patch.object(sys,'argv',args),contextlib.redirect_stdout(io.StringIO()):main.main()
            restored=torch.load(next(resume.glob('frontier_td3_v5_*'))/'last.pt',map_location='cpu',weights_only=False)
            self.assertEqual(restored['counters']['collection_eligible_episodes'],8)
            self.assertEqual(restored['counters']['student_collection_decisions'],4);self.assertEqual(restored['replay']['size'],10)


class V4ExecutionTests(unittest.TestCase):
    def test_network_teacher_rewards_and_low_execution_are_preserved(self):
        backup=ROOT/'backups/20261114T145950777903Z'
        for name in ('sim2d_env.py','turtlebot3_env.py','eval.py','robot_profile.json'):
            self.assertEqual((ROOT/name).read_bytes(),(backup/name).read_bytes(),name)
        old,new=ast.parse((backup/'util.py').read_text()),ast.parse((ROOT/'util.py').read_text())
        for name in ('Actor','Critic','FuzzyKnowledge','HyperFusion','OnlineOccupancyMap','FrontierTeacher',
                     'ContinuousSubgoalSpace','HighStateEncoder','HighActor','HighQNetwork','TwinCritic'):
            node=lambda tree:next(n for n in tree.body if getattr(n,'name',None)==name)
            self.assertEqual(ast.dump(node(old)),ast.dump(node(new)),name)
        for file,names in (('main.py',('PPOExecutor','evaluate','reset_episode')),
                           ('ppo_agent.py',('PPOAgent','FrozenPPOController'))):
            old,new=ast.parse((backup/file).read_text()),ast.parse((ROOT/file).read_text())
            for name in names:
                node=lambda tree:next(n for n in tree.body if getattr(n,'name',None)==name)
                self.assertEqual(ast.dump(node(old)),ast.dump(node(new)),name)
        old,new=ast.parse((backup/'ppo_agent.py').read_text()),ast.parse((ROOT/'ppo_agent.py').read_text())
        def select(tree):
            agent=next(n for n in tree.body if getattr(n,'name',None)=='HighLevelAgent')
            return next(n for n in agent.body if getattr(n,'name',None)=='select_action')
        self.assertEqual(ast.dump(select(old)),ast.dump(select(new)))

    def test_guidance_off_ppo_training_actually_calls_original_frozen_controller(self):
        created=[];calls=[];original_execute=main.PPOExecutor.execute
        def load(*args):
            controller=FrozenPPOController(*args)
            weights={name:copy.deepcopy(getattr(controller.agent,name).state_dict()) for name in ('actor','critic','fuzzy','fusion')}
            created.append((controller,weights));return controller
        def execute(executor,env,*args,**kwargs):
            calls.append(env.seed);return original_execute(executor,env,*args,**kwargs)
        with tempfile.TemporaryDirectory() as d:
            args=['main.py','--device','cpu','--guidance','off','--scenario','door','--max-high-decisions','8',
                  '--eval-interval-high','8','--eval-episodes','1','--timeout-steps','1',
                  '--batch-size','2','--warmup','2','--replay-capacity','32','--student-collection-start','2',
                  '--student-collection-interval','2','--trace','on','--output-dir',d]
            with patch.object(sys,'argv',args),patch.object(main,'FrozenPPOController',side_effect=load),                 patch.object(main.PPOExecutor,'execute',new=execute),                 patch.object(HighLevelAgent,'select_action',return_value=np.array([.6/3.5,0.],np.float32)),                 patch.object(FrontierTeacher,'__init__',side_effect=AssertionError('Teacher in off mode')),                 contextlib.redirect_stdout(io.StringIO()):
                main.main()
            self.assertEqual(len(created),1)
            self.assertEqual(len([seed for seed in calls if seed<5000000]),8)
            self.assertEqual(len([seed for seed in calls if seed>=5000000]),1)
            run=next(Path(d).glob('frontier_td3_v5_*'))
            saved=torch.load(run/'last.pt',map_location='cpu',weights_only=False)
            self.assertEqual(saved['counters']['ppo_decisions'],8);self.assertEqual(saved['counters']['ideal_decisions'],0)
            self.assertEqual(saved['counters']['teacher_queries'],0);self.assertEqual(saved['counters']['high_decisions'],8)
            rows=list(csv.DictReader(io.StringIO((run/'segments.csv').read_text())))
            selected=[r for r in rows if r['student_collection']=='True']
            self.assertEqual(len(selected),3);self.assertTrue(all(r['executor']=='ppo' and float(r['duration'])>0 for r in selected))
            self.assertTrue(all(r['teacher_queried']=='False' for r in rows))
        controller,weights=created[0]
        for name,values in weights.items():
            module=getattr(controller.agent,name);self.assertTrue(all(not p.requires_grad for p in module.parameters()))
            for key,value in values.items():self.assertTrue(torch.equal(value,module.state_dict()[key]))


class V5StagesTests(unittest.TestCase):
    def test_ideal_pretraining_never_calls_critic_or_changes_optimizer(self):
        a=HighLevelAgent(config(teacher_demo_decisions=50),PROFILE)
        for _ in range(2):add(a.replay,state(),behavior_source='teacher')
        actor=copy.deepcopy(a.actor.state_dict());critic=copy.deepcopy(a.critic.state_dict())
        target=copy.deepcopy(a.critic_target.state_dict())
        with patch.object(a.critic,'forward',side_effect=AssertionError('TD on Ideal')),             patch.object(a.critic.q1,'forward',side_effect=AssertionError('Actor RL on Ideal')),             patch.object(a.critic_target,'forward',side_effect=AssertionError('Bootstrap on Ideal')):
            a.update(0);result=a.update(1)
        self.assertEqual(a.updates,0);self.assertEqual(a.imitation_updates,1);self.assertEqual(a.actor_updates,1)
        self.assertEqual(len(a.critic_optimizer.state),0);self.assertNotIn('critic1_loss',result)
        self.assertTrue(any(not torch.equal(v,a.actor.state_dict()[k]) for k,v in actor.items()))
        for k,v in critic.items():self.assertTrue(torch.equal(v,a.critic.state_dict()[k]))
        for k,v in target.items():self.assertTrue(torch.equal(v,a.critic_target.state_dict()[k]))

    def test_replay_clear_and_handoff_keep_actor_and_moments(self):
        a=HighLevelAgent(config(teacher_demo_decisions=3),PROFILE)
        for _ in range(2):add(a.replay,state(),behavior_source='teacher')
        a.update(1)
        actor=copy.deepcopy(a.actor.state_dict());optimizer=copy.deepcopy(a.actor_optimizer.state_dict())
        identities=[id(getattr(a.replay,key)) for key in ('maps','next_maps','scans','next_scans')]
        a.begin_ppo_training()
        self.assertEqual(a.stage,'ppo');self.assertEqual(a.replay.size,0)
        self.assertEqual((a.replay.demo_count,a.replay.student_count),(0,0))
        self.assertEqual(a.replay.state_dict()['indices'].size,0)
        self.assertEqual(identities,[id(getattr(a.replay,key)) for key in ('maps','next_maps','scans','next_scans')])
        for k,v in actor.items():
            self.assertTrue(torch.equal(v,a.actor.state_dict()[k]));self.assertTrue(torch.equal(v,a.actor_target.state_dict()[k]))
        now=a.actor_optimizer.state_dict()
        for key,values in optimizer['state'].items():
            for name,value in values.items():torch.testing.assert_close(value,now['state'][key][name])
        self.assertEqual(a.updates,0);self.assertEqual(len(a.critic_optimizer.state),0)
        for _ in range(2):add(a.replay,state(),behavior_source='student')
        a.update(3);result=a.update(4)
        self.assertEqual(a.updates,2);self.assertEqual(result['actor_updated'],1.)
        self.assertGreater(result['rl_weight'],0.);self.assertGreater(result['imitation_weight'],.1)

    def test_residual_bc_gradients_and_zero_floor_ablation(self):
        a=HighLevelAgent(config(teacher_demo_decisions=0),PROFILE)
        for _ in range(2):add(a.replay,state())
        b=a.replay.sample(2,'cpu');objective=a.actor_objective(b,0.)
        self.assertGreater(float(objective['weighted_imitation']),0.)
        torch.testing.assert_close(objective['weighted_imitation'],.1*objective['imitation'])
        a.actor.zero_grad(set_to_none=True);a.critic.zero_grad(set_to_none=True)
        objective['weighted_imitation'].backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in a.actor.parameters()))
        self.assertTrue(all(p.grad is None for p in a.critic.parameters()))
        zero=HighLevelAgent(config(imitation_final=0.,teacher_demo_decisions=0),PROFILE)
        b['teacher_actions'][:]=float('nan');objective=zero.actor_objective(b,0.)
        self.assertTrue(torch.isfinite(objective['loss']));self.assertEqual(float(objective['weighted_imitation']),0.)
        self.assertEqual(a.imitation_coefficient(200000),.1);self.assertEqual(a.phase(200000),'regularized_rl')
        self.assertEqual(zero.phase(200000),'rl')

    def test_stage_boundary_checkpoint_is_clean_and_resume_does_not_clear_again(self):
        original_evaluate=main.evaluate
        class OpenEnv(Sim2DEnv):
            def reset(self,kind,seed):
                super().reset(kind,seed)
                self.walls=np.array([[-6.1,-6.1,-5.9,6.1],[5.9,-6.1,6.1,6.1],[-5.9,-6.1,5.9,-5.9],[-5.9,5.9,5.9,6.1]])
                self.position=np.zeros(2);self.goal_xy=np.array([4.,4.]);self.yaw=0.
                self.subgoal_xy=self.goal_xy.copy();self.trajectory=[self.position.copy()]
                self.field=self.field.__class__(self.walls,self.position,self.goal_xy);self.initial_distance=self.field.initial_distance
                self.state,self.info=self._observe(False)
                return self.state.copy(),dict(self.info)
        def short_evaluation(agent,env,*args,**kwargs):
            env.timeout_steps=1
            return original_evaluate(agent,env,*args,**kwargs)
        label=np.array([.6/3.5,0.],np.float32)
        rec=TeacherRecommendation(label,True,'test',dict(detail='test',frontiers=np.empty((0,2)),path=np.empty((0,2))))
        with tempfile.TemporaryDirectory() as d:
            args=['main.py','--device','cpu','--max-high-decisions','3','--eval-interval-high','3','--eval-episodes','1',
                  '--timeout-steps','800','--batch-size','2','--warmup','2','--replay-capacity','32',
                  '--teacher-demo-decisions','3','--guidance-decay-decisions','4','--trace','on','--output-dir',d]
            with patch.object(sys,'argv',args),patch.object(main,'Sim2DEnv',OpenEnv),                 patch.object(main,'evaluate',side_effect=short_evaluation),                 patch.object(FrontierTeacher,'recommend',return_value=rec),contextlib.redirect_stdout(io.StringIO()):main.main()
            run=next(Path(d).glob('frontier_td3_v5_*'));saved=torch.load(run/'last.pt',map_location='cpu',weights_only=False)
            self.assertEqual(saved['stage'],'ppo');self.assertEqual(saved['replay']['size'],0)
            self.assertEqual(saved['updates'],0);self.assertEqual(saved['imitation_updates'],2)
            self.assertEqual(saved['counters']['episodes'],0);self.assertEqual(saved['counters']['tasks'],1)
            for key,value in saved['actor'].items():self.assertTrue(torch.equal(value,saved['actor_target'][key]))
            rows=list(csv.DictReader(io.StringIO((run/'segments.csv').read_text())))
            self.assertEqual([r['executor'] for r in rows],['ideal']*3);self.assertEqual(rows[-1]['reason'],'phase_switch')
            args[args.index('--max-high-decisions')+1]='5';resume=Path(d)/'resume';args[args.index('--output-dir')+1]=str(resume)
            args+=['--checkpoint',str(run/'last.pt')]
            with patch.object(sys,'argv',args),patch.object(main,'Sim2DEnv',OpenEnv),                 patch.object(main,'evaluate',side_effect=short_evaluation),                 patch.object(FrontierTeacher,'recommend',return_value=rec),contextlib.redirect_stdout(io.StringIO()):main.main()
            resumed=next(resume.glob('frontier_td3_v5_*'));last=torch.load(resumed/'last.pt',map_location='cpu',weights_only=False)
            self.assertEqual(last['replay']['size'],2);self.assertEqual(last['updates'],1)
            self.assertEqual(last['imitation_updates'],2);self.assertEqual(last['counters']['high_decisions'],5)
            rows=list(csv.DictReader(io.StringIO((resumed/'segments.csv').read_text())))
            self.assertTrue(all(r['executor']=='ppo' for r in rows))

    def test_imitation_final_entry_validation(self):
        for value in ('-0.1','0.6','nan'):
            with patch.object(sys,'argv',['main.py','--device','cpu','--imitation-final',value]),                 contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as error:main.main()
            self.assertEqual(error.exception.code,2)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
