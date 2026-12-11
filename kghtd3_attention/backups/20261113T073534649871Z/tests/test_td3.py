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
                  high_state,state_tensors,polar_to_cartesian,HighActor,TwinCritic,HighReplayBuffer)
from sim2d_env import Sim2DEnv,IdealSubgoalExecutor,SCENARIOS,raycast
PROFILE=json.loads((ROOT/'robot_profile.json').read_text())


def config(**overrides):
    result=dict(device='cpu',guidance='on',high_actor_lr=1e-4,high_critic_lr=1e-4,batch_size=2,replay_capacity=32,
                demo_replay_ratio=.25,warmup=2,policy_delay=2,tau=.005,gamma=.99,discount_reference_steps=25.,max_grad_norm=.5,
                exploration_noise=.1,policy_noise=.1,noise_clip=.2,teacher_demo_decisions=2,teacher_mixed_end=6,imitation_initial=.5,
                eval_episodes=1,scenario='all',trace='off')
    result.update(overrides);return result


def state(occupancy=None,position=(.1,.1),goal=(4.1,.1),yaw=0.):
    m=Map(PROFILE['scan_angle_min'],PROFILE['scan_angle_increment'])
    if occupancy is not None:m.seen[:]=occupancy!=-1;m.log_odds[:]=np.where(occupancy==0,-1.,1.)
    return high_state(m,np.array(position),yaw,np.array(goal),np.zeros(2))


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
        self.assertEqual(s['map'].size+s['robot'].size,3608)
        m,r=state_tensors(s,'cpu',(.2,1.5));self.assertEqual(m.shape,(1,1,60,60));self.assertEqual(r.shape,(1,8))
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
            maps=torch.zeros(count,1,60,60);robot=torch.zeros(count,8);robot[:,4]=.5
            parameters=actor(maps,robot);actions=polar_to_cartesian(parameters,robot)
            self.assertEqual(actions.shape,(count,2))
            self.assertTrue((torch.linalg.vector_norm(actions,dim=-1)<=1.+1e-6).all())
            q1,q2=critic(maps,robot,actions);self.assertEqual(q1.shape,(count,))
            (q1+q2).mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in actor.parameters()))
            actor.zero_grad(set_to_none=True);critic.zero_grad(set_to_none=True)

    def test_angle_boundary_near_goal_minimum_and_world_roundtrip(self):
        robot=torch.zeros(3,8);robot[:2,4]=1.;robot[2,4]=.05
        actions=polar_to_cartesian(torch.tensor([[-1.,-1.],[-1.,1.],[-1.,0.]]),robot)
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
        result=teacher.recommend(s,space(),np.full(360,3.5))
        self.assertTrue(result.valid);self.assertEqual(result.reason,'direct_goal')
        np.testing.assert_allclose(result.action,[.3/3.5,0.],atol=1e-6)
        result=teacher.recommend(state(),space(),np.full(360,3.5))
        self.assertFalse(result.valid);self.assertEqual(result.view['detail'],'robot_not_free')

    def test_far_frontier_backtracking_and_no_corner_cut(self):
        teacher=FrontierTeacher();occ=np.ones((60,60),np.int8);occ[20:46,29:32]=0;occ[46,29:32]=-1
        s=state(occ,position=(.1,-1.5),goal=(.1,-4.1))
        walls=np.array([[-6.1,-6.1,-.2,6.1],[.4,-6.1,6.1,6.1],[-.2,-6.1,.4,-2.]])
        ranges=raycast(np.array([.1-.032,-1.5]),space().directions,walls)
        result=teacher.recommend(s,space(),ranges)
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
        sample=restored.sample(2,'cpu',(.2,1.5));self.assertEqual(sample['proposals'].shape,(2,2))
        self.assertFalse(torch.equal(sample['proposals'],sample['executed_actions']))
        self.assertLess((b.maps.nbytes+b.next_maps.nbytes+b.robots.nbytes+b.next_robots.nbytes+sum(v.nbytes for v in b.data.values()))/64*50000,370e6)

    def test_schedule_delay_soft_update_and_imitation_gradient(self):
        agent=HighLevelAgent(config(),PROFILE)
        for n,e in ((0,1.),(2,1.),(4,.5),(6,0.),(200000,0.)):self.assertAlmostEqual(agent.guidance_factor(n),e)
        default=HighLevelAgent(config(teacher_demo_decisions=50000,teacher_mixed_end=120000),PROFILE)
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
        batch=agent.replay.sample(2,'cpu',agent.velocity_limits)
        _,_,imitation=agent.actor_objective(batch,.5);imitation.backward()
        self.assertTrue(any(p.grad is not None for p in agent.actor.parameters()))
        self.assertTrue(all(p.grad is None for p in agent.critic.parameters()))
        agent.update(6);result=agent.update(6);self.assertEqual(result['weighted_imitation'],0.)

    def test_td3_min_target_true_proposals_and_truncation(self):
        class ConstantQ(nn.Module):
            def __init__(self,value):super().__init__();self.value=nn.Parameter(torch.tensor(float(value)))
            def forward(self,m,r,p):return self.value.expand(len(m))+p[:,0]*0.
        class ConstantTwin(nn.Module):
            def __init__(self,a,b):super().__init__();self.q1,self.q2=ConstantQ(a),ConstantQ(b)
            def forward(self,m,r,p):return self.q1(m,r,p),self.q2(m,r,p)
        agent=HighLevelAgent(config(policy_noise=0.),PROFILE)
        agent.critic=ConstantTwin(0.,3.);agent.critic_target=ConstantTwin(5.,2.).requires_grad_(False)
        agent.critic_optimizer=torch.optim.Adam(agent.critic.parameters(),lr=1e-4)
        maps,robot=state_tensors(state(),'cpu',(.2,1.5));states=(maps.expand(3,-1,-1,-1),robot.expand(3,-1))
        b=dict(states=states,next_states=states,proposals=torch.tensor([[.4,0.]]*3),executed_actions=torch.zeros(3,2),
               rewards=torch.tensor([1.,1.,-100.]),terminated=torch.tensor([True,False,True]),truncated=torch.tensor([False,True,False]),
               equivalent_low_steps=torch.tensor([25.,37.5,0.]))
        with patch.object(agent.replay,'sample',return_value=b),patch.object(agent.critic,'forward',wraps=agent.critic.forward) as used:
            result=agent.update(0)
        expected=torch.tensor([1.,1.+.99**1.5*2.,-100.])
        self.assertAlmostEqual(result['critic1_loss'],float(expected.square().mean()),places=3)
        self.assertAlmostEqual(result['critic2_loss'],float((3.-expected).square().mean()),places=3)
        torch.testing.assert_close(used.call_args.args[2],b['proposals'])

    def test_checkpoint_preserves_all_modules_optimizers_replay_and_rng(self):
        agent=HighLevelAgent(config(),PROFILE)
        for _ in range(2):add(agent.replay,state())
        agent.update(0);agent.update(1)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model.pt';agent.save(path,dict(high_decisions=2))
            saved=torch.load(path,weights_only=False,map_location='cpu');self.assertEqual((saved['algorithm'],saved['version']),('FRONTIER_TD3',1))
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

    def test_teacher_exit_and_guidance_off(self):
        agent=HighLevelAgent(config(),PROFILE);env,m=open_environment(timeout=3)
        with patch.object(FrontierTeacher,'recommend',side_effect=AssertionError('Teacher after exit')):
            _,record=main.run_segment(agent,env,space(),m,IdealSubgoalExecutor(.15,1.),6,FrontierTeacher())
        self.assertFalse(record['teacher_queried']);self.assertEqual(record['behavior_source'],'student')
        agent=HighLevelAgent(config(guidance='off'),PROFILE);self.assertEqual(agent.guidance_factor(0),0.)
        self.assertEqual(agent.replay.demo_capacity,0)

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

    def test_real_cli_strict_budget_periodic_ppo_and_v1_restore(self):
        with tempfile.TemporaryDirectory() as d:
            args=['main.py','--device','cpu','--max-high-decisions','6','--eval-interval-high','3','--eval-episodes','1','--timeout-steps','3',
                  '--batch-size','2','--warmup','2','--replay-capacity','32','--teacher-demo-decisions','2','--teacher-mixed-end','5','--trace','on','--output-dir',d]
            with patch.object(sys,'argv',args),patch.object(main,'FrozenPPOController',wraps=FrozenPPOController) as loaded,contextlib.redirect_stdout(io.StringIO()) as stdout:
                main.main()
            self.assertEqual(loaded.call_count,1);self.assertEqual(stdout.getvalue().count('eval executor=ppo'),2)
            run=next(Path(d).glob('frontier_td3_*'));saved=torch.load(run/'last.pt',weights_only=False,map_location='cpu')
            self.assertEqual(saved['counters']['high_decisions'],6);self.assertEqual(saved['replay']['size'],6)
            self.assertEqual(saved['updates'],5);self.assertEqual(saved['actor_updates'],2)
            rows=list(csv.DictReader(io.StringIO((run/'segments.csv').read_text())))
            self.assertEqual(len(rows),6);self.assertTrue(all(r['executor']=='ideal' for r in rows))
            self.assertTrue(all(r['teacher_queried']=='False' for r in rows[5:]))
            self.assertEqual(len(list(run.glob('ppo_tasks_high_*.csv'))),2)
            resume=Path(d)/'resume';args[args.index('--output-dir')+1]=str(resume);args[args.index('--max-high-decisions')+1]='8';args+=['--checkpoint',str(run/'last.pt')]
            with patch.object(sys,'argv',args),contextlib.redirect_stdout(io.StringIO()):main.main()
            restored=next(resume.glob('frontier_td3_*'));last=torch.load(restored/'last.pt',weights_only=False,map_location='cpu')
            self.assertEqual(last['replay']['size'],8);self.assertEqual(last['counters']['high_decisions'],8)
            self.assertEqual(last['updates'],7)
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            events=EventAccumulator(str(run));events.Reload()
            self.assertIn('eval/ppo_success_rate',events.Tags()['scalars'])
            self.assertEqual([e.step for e in events.Scalars('eval/ppo_success_rate')],[3,6])


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
