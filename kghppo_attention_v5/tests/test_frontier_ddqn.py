"""Small numerical/regression checks; no training-performance claims."""
import ast
import contextlib
import copy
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import main
from ppo_agent import HighLevelAgent,FrozenPPOController
from sim2d_env import SCENARIOS, Sim2DEnv, raycast,IdealSubgoalExecutor
from util import (OnlineOccupancyMap as Map, FrontierTeacher, SimpleDuelingQNetwork,
                  HighReplayBuffer, high_state, state_tensors, teacher_cross_entropy, SubgoalSpace,
                  RouteKnowledge, AdaptiveKnowledgeFusion, FusedHighQNetwork, knowledge_tensors)


def config(**overrides):
    result=dict(device='cpu',high_lr=1e-4,replay_capacity=32,batch_size=2,warmup=2,
                updates_per_decision=2,target_sync_decisions=2,epsilon_initial=.3,epsilon_final=.02,
                epsilon_decay_decisions=20,gamma=.99,discount_reference_steps=25.,max_grad_norm=.5,
                lambda_initial=.5,fusion_mode='adaptive',teacher_rollout='on',teacher_ce='off',
                fusion_alpha_max=.8,fixed_alpha=.4,fusion_c_min=1.,fusion_c_max=10.,knowledge_std_floor=.1,
                knowledge_min_coverage=.1,knowledge_min_spread=.001,teacher_temperature=1.,
                teacher_q_normalization='on',eval_policy='student',eval_episodes=1,scenario='all',
                demo_replay_ratio=.25,teacher_demo_decisions=2,teacher_mixed_end=6)
    result.update(overrides)
    return result


def state(occupancy=None,position=(.1,.1),goal=(4.1,.1),exact=-1):
    mapping=Map(0.,2*math.pi/360)
    if occupancy is not None:
        mapping.seen[:]=occupancy!=-1
        mapping.log_odds[:]=np.where(occupancy==0,-1.,1.)
    return high_state(mapping,np.array(position),0.,np.array(goal),np.zeros(2),exact)


def add(replay,s,**kwargs):
    mask=np.ones(225,bool)
    values=dict(state=s,action=0,reward=1.,next_state=s,mask=mask,next_mask=mask,
                terminated=False,truncated=False,duration=5.,equivalent_low_steps=25.,
                teacher_action=1,teacher_valid=True,behavior_source='student',
                knowledge=RouteKnowledge.unavailable(),next_knowledge=RouteKnowledge.unavailable())
    values.update(kwargs)
    replay.add(**values)


class MapTests(unittest.TestCase):
    def test_coordinates_and_bounds(self):
        np.testing.assert_allclose(Map.centers([[0,0],[59,59]]),[[-5.9,-5.9],[5.9,5.9]])
        np.testing.assert_array_equal(Map.cells([[-6.,-6.],[5.999,5.999],[.1,.3]]),[[0,0],[59,59],[31,30]])
        np.testing.assert_array_equal(Map.inside([[-6,-6],[6,0],[0,-6.001]]),[True,False,False])

    def test_seen_evidence_and_reset(self):
        m=Map(0.,2*math.pi/360)
        self.assertTrue((m.snapshot()==-1).all())
        m.seen[2,3]=True
        self.assertEqual(m.snapshot()[2,3],1)
        m.log_odds[2,3]=-.1
        self.assertEqual(m.snapshot()[2,3],0)
        m.reset()
        self.assertTrue((m.snapshot()==-1).all())

    def test_one_update_per_frame_hit_priority_range(self):
        m=Map(0.,0.)
        m.observe(np.ones(360),np.array([0.,0.]),0.)
        self.assertAlmostEqual(float(m.log_odds[30,30]),-.4,places=6)
        self.assertAlmostEqual(float(m.log_odds[tuple(Map.cells([.968,0.]))]),.85,places=6)
        m.reset();m.observe(np.full(360,3.5),np.array([0.,0.]),0.)
        self.assertFalse((m.snapshot()==1).any())
        m.seen[30,30]=False
        before=m.log_odds.copy()
        with self.assertRaisesRegex(ValueError,'no observations were cropped'):
            m.observe(np.full(360,3.5),np.array([5.,0.]),0.)
        np.testing.assert_array_equal(m.log_odds,before)

    def test_state_normalization_and_exact_slot(self):
        s=state(position=(-3.,1.),goal=(3.,-2.),exact=224)
        self.assertEqual(s['map'].size+s['robot'].size,3610)
        _,r=state_tensors(s,'cpu',(.2,1.5))
        np.testing.assert_allclose(r[0,:2],[-.5,1/6])
        np.testing.assert_array_equal(r[0,-2:],[1.,1.])


class TeacherTests(unittest.TestCase):
    def setUp(self):
        self.teacher=FrontierTeacher()

    def test_dijkstra_cost_unknown_and_corner(self):
        free=np.ones((5,5),bool)
        d,_=self.teacher.search(free,(0,0))
        self.assertAlmostEqual(d[3,2],.2*(2*math.sqrt(2)+1))
        free[:]=False;free[0,0]=free[1,1]=True
        d,_=self.teacher.search(free,(0,0))
        self.assertTrue(np.isinf(d[1,1]))
        free[0,0]=False
        self.assertTrue(np.isinf(self.teacher.search(free,(0,0))[0]).all())

    def test_frontier_four_neighbors_information_at_boundary(self):
        occ=np.ones((60,60),np.int8);occ[10:13,10:13]=0;occ[9,9]=-1
        free=self.teacher.planning_free(occ)
        self.assertEqual(len(self.teacher.frontiers(occ,free,free)),0)
        occ[9,10]=-1
        cells=self.teacher.frontiers(occ,free,free)
        np.testing.assert_array_equal(cells,[[10,10]])
        self.assertEqual(self.teacher.information_gain(np.full((60,60),-1,np.int8),np.array([[0,0]]))[0],1.)

    def test_center_distance_inflation_not_rounded_up(self):
        occ=np.zeros((60,60),np.int8);occ[30,30]=1
        free=self.teacher.planning_free(occ)
        self.assertFalse(free[30,30]);self.assertTrue(free[30,31])
        self.assertEqual((~free).sum(),1)

    def test_exact_goal_and_abstention(self):
        s=state(exact=100)
        world=np.zeros((225,2));mask=np.zeros(225,bool);mask[100]=True
        label,valid,reason,_=self.teacher.recommend(s,world,mask)
        self.assertEqual((label,valid,reason),(100,True,'direct_goal'))
        s['robot'][-1]=0
        label,valid,_,view=self.teacher.recommend(s,world,mask)
        self.assertFalse(valid);self.assertEqual(label,-1);self.assertEqual(view['detail'],'robot_not_free')

    def test_known_goal_and_positive_progress(self):
        s=state(np.zeros((60,60),np.int8))
        world=np.tile([-.9,.1],(225,1));world[7]=[1.1,.1];world[8]=[1.1,.1]
        mask=np.zeros(225,bool);mask[[2,7,8]]=True
        action,valid,reason,view=self.teacher.recommend(s,world,mask)
        self.assertTrue(valid);self.assertEqual(action,7);self.assertEqual(reason,'known_goal_route')
        self.assertGreater(len(view['path']),1)
        self.assertGreater(np.linalg.norm(view['reference'][0]-s['robot'][:2]),3.5)
        mask[:]=False
        self.assertFalse(self.teacher.recommend(s,world,mask)[1])

    def test_far_frontier_and_dead_end_backtracking(self):
        occ=np.ones((60,60),np.int8)
        occ[20:46,29:32]=0;occ[46,29:32]=-1
        s=state(occ,position=(.1,-1.9),goal=(.1,-4.1))
        # Opening lies behind the robot and away from its ultimate goal.
        world=np.tile([.1,-2.5],(225,1));world[5]=[.1,-.9]
        mask=np.zeros(225,bool);mask[[0,5]]=True
        action,valid,reason,view=self.teacher.recommend(s,world,mask)
        self.assertEqual((action,valid,reason),(5,True,'frontier_exploration'))
        self.assertGreater(np.linalg.norm(view['reference'][0]-s['robot'][:2]),3.5)
        self.assertGreater(np.linalg.norm(world[action]-s['robot'][4:6]),np.linalg.norm(s['robot'][:2]-s['robot'][4:6]))

    def test_path_segment_distance(self):
        d=self.teacher.path_deviation(np.array([[1.,1.],[3.,0.]]),np.array([[0.,0.],[2.,0.]]))
        np.testing.assert_allclose(d,[1.,1.])


class NetworkReplayTests(unittest.TestCase):
    def test_batch_1_64_and_all_advantage_mean(self):
        net=SimpleDuelingQNetwork()
        for count in (1,64):
            q=net(torch.zeros(count,1,60,60),torch.zeros(count,10))
            self.assertEqual(q.shape,(count,225));q.square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
            net.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p in net.parameters():p.zero_()
            net.advantage[-1].bias.copy_(torch.arange(225))
        q=net(torch.zeros(1,1,60,60),torch.zeros(1,10))
        self.assertAlmostEqual(float(q.mean()),0.)
        self.assertEqual(float(q[0,0]),-112.)

    def test_masked_cross_entropy_gradients_zero_labels(self):
        q=torch.tensor([[1.,2.,100.],[0.,0.,0.]],requires_grad=True)
        mask=torch.tensor([[True,True,False],[True,False,False]])
        loss=teacher_cross_entropy(q,mask,torch.tensor([1,-1]),torch.tensor([True,False]),1.,True)
        loss.backward()
        self.assertEqual(float(q.grad[0,2]),0.);self.assertTrue((q.grad[1]==0).all())
        self.assertEqual(float(teacher_cross_entropy(q,mask,torch.tensor([-1,-1]),torch.zeros(2,dtype=torch.bool),1.,True)),0.)
        self.assertTrue(torch.isfinite(loss))

    def test_replay_snapshots_encoding_memory_and_roundtrip(self):
        b=HighReplayBuffer(3,0);s=state()
        add(b,s);s['map'][:]=1;s['robot'][:]=4
        self.assertTrue((b.maps[0]==0).all());self.assertNotEqual(b.robots[0,0],4.)
        self.assertEqual(b.maps.dtype,np.uint8)
        per_row=(b.maps.nbytes+b.next_maps.nbytes+b.robots.nbytes+b.next_robots.nbytes+sum(a.nbytes for a in b.data.values()))/3
        self.assertLess(per_row*50000,500_000_000)
        for _ in range(4):add(b,s)
        restored=HighReplayBuffer(3,0);restored.load_state_dict(b.state_dict())
        self.assertEqual(restored.position,b.position)
        np.testing.assert_array_equal(restored.maps,b.maps)
        batch=restored.sample(2,'cpu',(.2,1.5))
        self.assertTrue((batch['states'][0]==1.).all())


PROFILE=json.loads((ROOT/'robot_profile.json').read_text())


def open_environment(start=(0.,0.),goal=(4.,4.),yaw=0.,timeout=800,walls=None):
    env=Sim2DEnv(PROFILE,timeout);env.show_memory=False
    env.reset('door',3)
    env.walls=np.array(walls if walls is not None else [[-6.1,-6.1,-5.9,6.1],[5.9,-6.1,6.1,6.1],[-5.9,-6.1,5.9,-5.9],[-5.9,5.9,5.9,6.1]])
    env.position=np.array(start,dtype=float);env.goal_xy=np.array(goal,dtype=float);env.yaw=yaw
    env.goal_seen=env.goal_near=False;env.decision_cache=None
    env.trajectory=[env.position.copy()];env.state,env.info=env._observe(False)
    mapping=Map(env.scan_angle_min,env.scan_angle_increment)
    mapping.observe(env.ranges,env.position,env.yaw)
    return env,mapping


class IdealTests(unittest.TestCase):
    def test_open_motion_time_heading_velocity_and_map(self):
        env,m=open_environment();before=m.seen.copy()
        executor=IdealSubgoalExecutor(.15,1.)
        poses=[];observe=m.observe
        def record(r,p,y):poses.append(p.copy());observe(r,p,y)
        with patch.object(m,'observe',side_effect=record):result=executor.execute(env,np.array([0.,2.]),m)
        np.testing.assert_allclose(env.position,[0.,2.])
        self.assertAlmostEqual(env.yaw,math.pi/2)
        self.assertAlmostEqual(result['duration'],math.pi/2+2/.15)
        self.assertAlmostEqual(result['equivalent_low_steps'],result['duration']/.2)
        self.assertAlmostEqual(env.path_length,2.)
        self.assertTrue((env.velocity==0).all())
        self.assertGreater((m.seen&~before).sum(),0)
        self.assertGreaterEqual(len(poses),10)
        self.assertTrue(all(0.<=p[1]<=2. for p in poses))

    def test_continuous_wall_collision_and_no_observation_beyond(self):
        walls=np.array([[.9,-2.,1.1,2.]])
        env,m=open_environment(goal=(4.,0.),walls=walls)
        poses=[];observe=m.observe
        def record(r,p,y):poses.append(p.copy());observe(r,p,y)
        with patch.object(m,'observe',side_effect=record):
            result=IdealSubgoalExecutor(.15,1.).execute(env,np.array([2.,0.]),m)
        self.assertEqual(env.info['outcome'],'collision')
        self.assertLess(env.position[0],.9-.105)
        self.assertTrue(all(p[0]<.9-.105 for p in poses))
        self.assertTrue(math.isfinite(result['duration']))
        fraction=IdealSubgoalExecutor.first_collision(np.array([0.,0.]),np.array([2.,0.]),walls,.105)
        self.assertAlmostEqual(fraction,(.9-.105)/2)

    def test_rounded_corner_not_square_inflation(self):
        walls=np.array([[1.,1.,2.,2.]])
        fraction=IdealSubgoalExecutor.first_collision(np.array([.89,.91]),np.array([.91,.89]),walls,.105)
        self.assertTrue(math.isinf(fraction))
        self.assertTrue(math.isinf(IdealSubgoalExecutor.first_collision(np.array([0.,0.]),np.array([0.,0.]),walls,.105)))

    def test_u_wall_and_too_narrow_gap(self):
        u=np.array([[-1.,-1.,-.8,2.],[.8,-1.,1.,2.],[-1.,-1.2,1.,-1.]])
        f=IdealSubgoalExecutor.first_collision(np.array([0.,0.]),np.array([0.,-2.]),u,.105)
        self.assertTrue(0.<f<1.)
        narrow=np.array([[.9,.1,1.1,2.],[.9,-2.,1.1,-.1]])
        f=IdealSubgoalExecutor.first_collision(np.array([0.,0.]),np.array([2.,0.]),narrow,.105)
        self.assertTrue(0.<f<1.)

    def test_timeout_mid_turn_and_mid_translation(self):
        env,m=open_environment(timeout=2)
        result=IdealSubgoalExecutor(.15,1.).execute(env,np.array([0.,2.]),m)
        np.testing.assert_allclose(env.position,[0.,0.]);self.assertAlmostEqual(env.yaw,.4)
        self.assertTrue(env.info['timeout']);self.assertAlmostEqual(result['duration'],.4)
        env,m=open_environment(timeout=2)
        result=IdealSubgoalExecutor(.15,1.).execute(env,np.array([2.,0.]),m)
        np.testing.assert_allclose(env.position,[.06,0.]);self.assertAlmostEqual(env.sim_time,.4)
        self.assertAlmostEqual(result['equivalent_low_steps'],2.)

    def test_goal_crossing_and_zero_motion(self):
        env,m=open_environment(goal=(1.,0.))
        result=IdealSubgoalExecutor(.15,1.).execute(env,np.array([2.,0.]),m)
        self.assertTrue(env.info['reached']);self.assertLess(env.position[0],1.)
        self.assertAlmostEqual(result['duration'],env.path_length/.15)
        env,m=open_environment(yaw=1.)
        result=IdealSubgoalExecutor(.15,1.).execute(env,env.position,m)
        self.assertEqual(result['duration'],0.);self.assertEqual(env.yaw,1.)
        self.assertTrue(np.isfinite(env.state).all())


class ReplaySourceTests(unittest.TestCase):
    def test_source_partition_quota_without_duplicates_and_roundtrip(self):
        b=HighReplayBuffer(64,.25);s=state()
        for _ in range(30):add(b,s,behavior_source='teacher')
        for _ in range(60):add(b,s)
        self.assertEqual((b.demo_count,b.student_count,b.size),(16,48,64))
        indices=b.indices(32)
        self.assertEqual(len(set(indices)),32)
        self.assertEqual((b.data['behavior_source'][indices]==1).sum(),8)
        restored=HighReplayBuffer(64,.25);restored.load_state_dict(b.state_dict())
        np.testing.assert_array_equal(restored.data['actions'],b.data['actions'])
        np.testing.assert_array_equal(restored.positions,b.positions)

    def test_source_shortage_and_uniform_eviction_counts(self):
        b=HighReplayBuffer(16,.25);s=state()
        for _ in range(4):add(b,s,behavior_source='teacher')
        self.assertEqual(len(set(b.indices(4))),4)
        b=HighReplayBuffer(4,0)
        for _ in range(4):add(b,s,behavior_source='teacher')
        for _ in range(3):add(b,s)
        self.assertEqual((b.demo_count,b.student_count,b.size),(1,3,4))


class AgentFlowTests(unittest.TestCase):
    def agent(self,**kwargs):return HighLevelAgent(config(**kwargs),PROFILE)

    def test_shared_schedule_and_off(self):
        a=self.agent(teacher_ce='on')
        self.assertEqual(a.teacher_probability(0),1.);self.assertEqual(a.teacher_probability(2),1.)
        self.assertAlmostEqual(a.teacher_probability(4),.5);self.assertEqual(a.teacher_probability(6),0.)
        self.assertEqual(a.knowledge_coefficient(2),.5);self.assertEqual(a.knowledge_coefficient(6),0.)
        off=self.agent(fusion_mode='none',teacher_rollout='off')
        self.assertEqual(off.teacher_probability(0),0.);self.assertEqual(off.knowledge_coefficient(0),0.)

    def test_default_boundaries_continuity_and_shared_updates(self):
        a=self.agent(teacher_demo_decisions=50000,teacher_mixed_end=120000,updates_per_decision=4,warmup=4096,teacher_ce='on')
        for n,expected in ((0,1.),(49999,1.),(50000,1.),(85000,.5),(119999,1/70000),(120000,0.),(200000,0.)):
            self.assertAlmostEqual(a.guidance_factor(n),expected)
            self.assertAlmostEqual(a.teacher_probability(n),expected)
            self.assertAlmostEqual(a.knowledge_coefficient(n),.5*expected)
        with patch.object(a,'update',return_value={'td':0.}) as update:
            a.learn(85000)
        self.assertEqual([call.args[0] for call in update.call_args_list],[.25]*4)

    def test_exit_skips_demonstrations_ce_but_keeps_fusion_td(self):
        a=self.agent(teacher_demo_decisions=50000,teacher_mixed_end=120000)
        for _ in range(2):add(a.replay,state(),behavior_source='teacher')
        demo_count=a.replay.demo_count
        before=copy.deepcopy(a.online.state_dict())
        with patch('util.teacher_cross_entropy',side_effect=AssertionError('imitation after exit')):
            losses=a.learn(120000)
        self.assertEqual(losses['teacher'],0.);self.assertEqual(losses['weighted_teacher'],0.)
        self.assertEqual(a.replay.demo_count,demo_count)
        self.assertTrue(any(not torch.equal(v,a.online.state_dict()[k]) for k,v in before.items()))
        env,m=open_environment(timeout=2)
        space=SubgoalSpace(env.scan_angle_min,env.scan_angle_increment)
        teacher=FrontierTeacher()
        with patch.object(teacher,'evaluate',wraps=teacher.evaluate) as planned:
            _,record=main.run_segment(a,env,space,m,IdealSubgoalExecutor(.15,1.),120000,teacher,exploration_decisions=0)
        self.assertEqual(record['behavior_source'],'student');self.assertTrue(record['teacher_queried']);self.assertGreater(planned.call_count,0)
        self.assertEqual(record['guidance_factor'],0.);self.assertEqual(record['lambda_value'],0.)
        self.assertEqual(record['epsilon'],a.config['epsilon_initial'])

    def test_ideal_does_not_construct_or_load_low(self):
        with patch('ppo_agent.PPOAgent',side_effect=AssertionError('low constructed')),patch('torch.load',side_effect=AssertionError('checkpoint read')):
            a=self.agent();env,m=open_environment(timeout=4)
            space=SubgoalSpace(env.scan_angle_min,env.scan_angle_increment)
            transition,_=main.run_segment(a,env,space,m,IdealSubgoalExecutor(.15,1.),0,FrontierTeacher())
            self.assertGreater(transition['equivalent_low_steps'],0.)

    def test_teacher_behavior_executed_action_and_abstain_fallback(self):
        a=self.agent();space=SubgoalSpace(PROFILE['scan_angle_min'],PROFILE['scan_angle_increment'])
        executor=IdealSubgoalExecutor(.15,1.);teacher=FrontierTeacher()
        for valid in (True,False):
            env,m=open_environment(timeout=4)
            _,mask,_,_=main.candidate_state(env,space,m)
            choices=np.flatnonzero(mask);student,label=int(choices[0]),int(choices[-1])
            knowledge=RouteKnowledge.unavailable('test')
            knowledge.recommended_action=label if valid else -1;knowledge.teacher_action_valid=valid
            with patch.object(a,'select_action',return_value=(student,dict(student_action=student,student_greedy=student,epsilon=.3))),patch.object(teacher,'evaluate',return_value=knowledge):
                transition,record=main.run_segment(a,env,space,m,executor,0,teacher)
            self.assertEqual(transition['action'],label if valid else student)
            self.assertEqual(transition['behavior_source'],'teacher' if valid else 'student')
            self.assertEqual(record['teacher_fallback'],not valid)
            a.replay.add(**transition)
            self.assertEqual(record['executed_action'],transition['action'])

    def test_ddqn_float_duration_mask_and_bootstrap(self):
        a=self.agent(batch_size=3)
        class FixedQ(nn.Module):
            def __init__(self,values):
                super().__init__();self.neural=nn.Linear(1,len(values),bias=False);self.fusion=nn.Identity()
                self.neural.weight.data.copy_(torch.tensor(values)[:,None])
            def forward(self,m,r,mask,knowledge):
                q=self.neural.weight[:,0].expand(len(m),-1)
                # Next knowledge changes only mixed values: DDQN must use these, not neural values.
                return dict(q_neural=q,q_mix=q+knowledge['scores'],alpha=q.new_zeros((len(m),1)))
        a.online=FixedQ([0.,3.,100.]);a.target=FixedQ([20.,7.,500.])
        a.optimizer=torch.optim.Adam(a.online.parameters(),lr=1e-3)
        m=torch.tensor([[True,True,False]]*3)
        batch=dict(states=(torch.zeros(3,1,60,60),torch.zeros(3,10)),next_states=(torch.zeros(3,1,60,60),torch.zeros(3,10)),
                   masks=m,next_masks=torch.tensor([[False]*3,[True,True,False],[False]*3]),
                   rewards=torch.ones(3),actions=torch.zeros(3,dtype=torch.long),equivalent_low_steps=torch.tensor([25.,37.5,25.]),
                   terminated=torch.tensor([True,False,False]),truncated=torch.tensor([False,True,False]),
                   knowledge={'scores':torch.zeros(3,3)},next_knowledge={'scores':torch.tensor([[0.,0.,0.],[10.,0.,0.],[0.,0.,0.]])})
        with patch.object(a.replay,'sample',return_value=batch):loss=a.update(0.)
        expected=torch.nn.functional.smooth_l1_loss(torch.zeros(3),torch.tensor([1.,1.+.99**1.5*30.,1.]))
        self.assertAlmostEqual(loss['td'],float(expected),places=5)

    def test_save_restore_and_adaptation_replay_clear(self):
        a=self.agent();s=state()
        for _ in range(2):add(a.replay,s)
        a.learn(2);a.learn(3)
        self.assertEqual(a.target_syncs,1)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model.pt';a.save(path,dict(high_decisions=12))
            saved=torch.load(path,map_location='cpu',weights_only=False)
            self.assertEqual(saved['version'],4);self.assertNotIn('low_checkpoint',saved)
            b=self.agent();b.restore(saved)
            self.assertEqual(b.replay.size,2);self.assertEqual(b.updates,a.updates)
            c=self.agent();c.restore(saved,load_replay=False)
            self.assertEqual(c.replay.size,0)
            for k,v in a.online.state_dict().items():self.assertTrue(torch.equal(v,c.online.state_dict()[k]))

    def test_both_executors_fused_greedy_low_frozen_five_scenes(self):
        a=self.agent();space=SubgoalSpace(PROFILE['scan_angle_min'],PROFILE['scan_angle_increment'])
        controller=FrozenPPOController(ROOT/'runs/attention_paper/step_180000.pt',PROFILE,'cpu')
        before={n:copy.deepcopy(getattr(controller.agent,n).state_dict()) for n in ('actor','critic','fuzzy','fusion')}
        ideal=IdealSubgoalExecutor(.15,1.);ppo=main.PPOExecutor(controller)
        for i,kind in enumerate(SCENARIOS):
            for executor in (ideal,ppo):
                env=Sim2DEnv(PROFILE,timeout_steps=3);env.show_memory=False
                mapping=Map(env.scan_angle_min,env.scan_angle_increment)
                main.reset_episode(env,space,mapping,kind,3+i)
                transition,record=main.run_segment(a,env,space,mapping,executor,0,FrontierTeacher())
                self.assertTrue(transition['mask'][transition['action']]);a.replay.add(**transition)
        a.learn(2)
        for name,weights in before.items():
            for key,value in weights.items():self.assertTrue(torch.equal(value,getattr(controller.agent,name).state_dict()[key]))
            self.assertTrue(all(not p.requires_grad for p in getattr(controller.agent,name).parameters()))
        for executor in (ideal,ppo):
            env=Sim2DEnv(PROFILE,timeout_steps=3);env.show_memory=False
            teacher=FrontierTeacher();weights=copy.deepcopy(a.online.state_dict())
            with patch.object(teacher,'evaluate',wraps=teacher.evaluate) as planned,contextlib.redirect_stdout(io.StringIO()):
                rates,rows=main.evaluate(a,env,space,config(),executor,teacher=teacher)
            self.assertGreater(planned.call_count,0)
            for k,v in weights.items():self.assertTrue(torch.equal(v,a.online.state_dict()[k]))
            self.assertEqual(sum(rates.values()),1.)
            self.assertEqual(rows[0]['seed'],5000000)

    def test_no_safe_action_and_reset_error(self):
        a=self.agent(fusion_mode='none',teacher_rollout='off');space=SubgoalSpace(PROFILE['scan_angle_min'],PROFILE['scan_angle_increment'])
        env,m=open_environment(timeout=1)
        original=space.candidates;calls=0
        def empty_after(s):
            nonlocal calls
            calls+=1;p,mask,e=original(s)
            return p,mask if calls==1 else np.zeros(225,bool),e
        with patch.object(space,'candidates',side_effect=empty_after):
            transition,record=main.run_segment(a,env,space,m,IdealSubgoalExecutor(.15,1.),0,deterministic=True)
        self.assertTrue(transition['terminated']);self.assertFalse(transition['truncated'])
        self.assertEqual(record['r_no_safe_action'],-100.);self.assertFalse(transition['next_mask'].any())
        with patch.object(env,'stop') as stopped:
            main.no_safe_action(env,np.zeros(225,bool))
            stopped.assert_not_called()
        with patch.object(space,'candidates',return_value=(space.points,np.zeros(225,bool),-1)):
            with self.assertRaisesRegex(RuntimeError,'initialization'):main.reset_episode(env,space,m,'u_wall',3)

    def test_evaluation_does_not_mutate_training_environment(self):
        a=self.agent();space=SubgoalSpace(PROFILE['scan_angle_min'],PROFILE['scan_angle_increment'])
        train=Sim2DEnv(PROFILE,timeout_steps=20);train.show_memory=False
        mapping=Map(train.scan_angle_min,train.scan_angle_increment)
        main.reset_episode(train,space,mapping,'u_wall',3)
        position=train.position.copy();occupancy=mapping.snapshot();rng=np.random.get_state()
        evaluation=Sim2DEnv(PROFILE,timeout_steps=2);evaluation.show_memory=False
        with contextlib.redirect_stdout(io.StringIO()):
            main.evaluate(a,evaluation,space,config(),IdealSubgoalExecutor(.15,1.),teacher=FrontierTeacher())
        np.testing.assert_array_equal(train.position,position)
        np.testing.assert_array_equal(mapping.snapshot(),occupancy)
        np.testing.assert_array_equal(np.random.get_state()[1],rng[1])
        self.assertEqual(train.steps,0)

    def test_cached_viewer_and_close(self):
        import matplotlib
        matplotlib.use('Agg')
        import warnings
        with patch.object(matplotlib,'use'),warnings.catch_warnings(record=True) as caught:
            env=Sim2DEnv(PROFILE,timeout_steps=3,render=True);env.show_memory=True
            space=SubgoalSpace(env.scan_angle_min,env.scan_angle_increment)
            mapping=Map(env.scan_angle_min,env.scan_angle_increment)
            main.reset_episode(env,space,mapping,'u_wall',3)
            main.run_segment(self.agent(),env,space,mapping,IdealSubgoalExecutor(.15,1.),0,FrontierTeacher())
            env.viewer.figure.savefig('/tmp/frontier_fast_viewer.png');env.viewer.close();env.refresh();env.close()
        self.assertFalse(any('Legend does not support' in str(w.message) for w in caught))

    def test_low_source_network_map_and_ros_unchanged(self):
        for file,names in [('util.py',('Actor','Critic','FuzzyKnowledge','HyperFusion','compute_gae','goal_observation','SubgoalSpace','SubgoalProgress','SimpleDuelingQNetwork','OnlineOccupancyMap')),
                           ('ppo_agent.py',('PPOAgent',))]:
            old=ast.parse((ROOT/'backups/20261112T051913651432Z'/file).read_text());new=ast.parse((ROOT/file).read_text())
            old={n.name:ast.dump(n) for n in old.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
            new={n.name:ast.dump(n) for n in new.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
            for name in names:self.assertEqual(old[name],new[name],name)
        for file in ('eval.py','turtlebot3_env.py'):
            self.assertEqual((ROOT/file).read_bytes(),(ROOT/'backups/20261112T051913651432Z'/file).read_bytes())


def route_knowledge(scores=None, valid=True):
    k=RouteKnowledge.unavailable('fixture')
    k.scores=np.linspace(-1.,1.,225,dtype=np.float32) if scores is None else np.asarray(scores,np.float32).copy()
    k.scores=k.scores.astype(np.float16).astype(np.float32)
    k.route_valid[:]=True;k.valid=valid;k.coverage=1.;k.score_spread=float(k.scores.std())
    return k


class FusionTests(unittest.TestCase):
    def test_batches_safe_mean_invalid_route_and_backward(self):
        for batch in (1,64):
            fusion=AdaptiveKnowledgeFusion(config())
            q=torch.randn(batch,225,requires_grad=True);mask=torch.ones(batch,225,dtype=torch.bool);mask[:,-10:]=False
            k=knowledge_tensors(route_knowledge(),'cpu');k={n:v.expand(batch,*v.shape[1:]).clone() for n,v in k.items()}
            k['route_valid'][:,50:100]=False
            k['scores'][:,50:100]=10000.  # Unreliable scores cannot affect any statistic.
            out=fusion(torch.zeros(batch,10),q,mask,k)
            torch.testing.assert_close(out['alpha'],torch.full((batch,1),.4))
            torch.testing.assert_close((out['q_mix']*mask).sum(-1)/mask.sum(-1),(q*mask).sum(-1)/mask.sum(-1),atol=1e-6,rtol=1e-5)
            mu=(q*mask).sum(-1,keepdim=True)/mask.sum(-1,keepdim=True)
            torch.testing.assert_close(out['q_mix'][:,50:100],(mu+.6*(q-mu))[:,50:100])
            torch.testing.assert_close(out['q_mix'][:,-10:],q[:,-10:],atol=0,rtol=0)
            out['q_mix'][:,0].sum().backward()
            self.assertGreater(float(fusion.gate[2].bias.grad.abs().sum()),0.)
            self.assertTrue(torch.isfinite(q.grad).all())

    def test_invalid_knowledge_exact_identity_zero_variance_empty_mask(self):
        q=torch.ones(2,225,requires_grad=True);robot=torch.zeros(2,10)
        for mode in ('none','fixed','adaptive'):
            f=AdaptiveKnowledgeFusion(config(fusion_mode=mode));k=knowledge_tensors(RouteKnowledge.unavailable(),'cpu')
            k={n:v.expand(2,*v.shape[1:]) for n,v in k.items()}
            masks=torch.ones(2,225,dtype=torch.bool);masks[1]=False
            out=f(robot,q,masks,k)
            self.assertTrue(torch.equal(out['q_mix'],q));self.assertTrue(torch.equal(out['alpha'],torch.zeros(2,1)))
            out['q_mix'].sum().backward(retain_graph=True)
        k=knowledge_tensors(route_knowledge(),'cpu')
        f=AdaptiveKnowledgeFusion(config());o=f(robot[:1],q[:1],torch.ones(1,225,dtype=torch.bool),k)
        self.assertTrue(torch.isfinite(o['q_mix']).all());o['q_mix'][0,0].backward()
        with self.assertRaisesRegex(ValueError,'empty safe'):
            HighLevelAgent(config(),PROFILE).select_action(state(),np.zeros(225,bool),0,knowledge=RouteKnowledge.unavailable())

    def test_gate_receives_td_target_sync_and_optional_ce_is_neural_only(self):
        a=HighLevelAgent(config(updates_per_decision=1,target_sync_decisions=1),PROFILE)
        s=state();k=route_knowledge()
        for _ in range(2):add(a.replay,s,knowledge=k,next_knowledge=k,reward=4.)
        with patch.object(FrontierTeacher,'evaluate',side_effect=AssertionError('planner in update')):
            result=a.learn(0)
        self.assertGreater(result['gate_grad_norm'],0.);self.assertGreater(result['neural_grad_norm'],0.)
        self.assertEqual(result['teacher'],0.)
        for n,p in a.online.state_dict().items():torch.testing.assert_close(p,a.target.state_dict()[n],atol=0,rtol=0)
        maps,robot=state_tensors(s,'cpu',(.2,1.5));mask=torch.ones(1,225,dtype=torch.bool)
        a.optimizer.zero_grad(set_to_none=True)
        out=a.online(maps,robot,mask,knowledge_tensors(k,'cpu'))
        teacher_cross_entropy(out['q_neural'],mask,torch.tensor([1]),torch.tensor([True]),1.,True).backward()
        self.assertTrue(any(p.grad is not None for p in a.online.neural.parameters()))
        self.assertTrue(all(p.grad is None for p in a.online.fusion.parameters()))

    def test_route_scores_negative_and_independent_validity(self):
        teacher=FrontierTeacher()
        s=state(np.zeros((60,60),np.int8));world=np.tile([-.9,.1],(225,1));world[1]=[-1.9,.1]
        k=teacher.evaluate(s,world,np.ones(225,bool))
        self.assertTrue(k.valid);self.assertFalse(k.teacher_action_valid)
        self.assertTrue((k.scores<0.).all());self.assertTrue(k.route_valid.all())
        # A direct goal can be a valid demonstration even with only one safe action.
        s=state(exact=12);mask=np.zeros(225,bool);mask[12]=True;world[12]=s['robot'][4:6]
        k=teacher.evaluate(s,world,mask)
        self.assertFalse(k.valid);self.assertTrue(k.teacher_action_valid);self.assertEqual(k.recommended_action,12)

    def test_direct_geometric_scores_ties_are_not_one_hot(self):
        s=state(exact=10);world=np.tile([-.9,.1],(225,1));world[10]=[4.1,.1];world[11]=[1.1,.1]
        mask=np.ones(225,bool);k=FrontierTeacher().evaluate(s,world,mask)
        self.assertEqual(k.scores[10],1.);self.assertEqual(k.scores[11],1.)
        self.assertEqual(k.recommended_action,10);self.assertTrue(k.valid)
        q=torch.zeros(1,225);q[0,11]=.1
        o=AdaptiveKnowledgeFusion(config(fusion_mode='fixed'))(torch.zeros(1,10),q,torch.tensor(mask)[None],knowledge_tensors(k,'cpu'))
        self.assertEqual(int(o['q_mix'].argmax()),11) # No tie rewrite to the exact goal.

    def test_replay_quantization_current_next_snapshot_and_scale(self):
        a=HighLevelAgent(config(demo_replay_ratio=0),PROFILE);s=state();k=route_knowledge();nk=route_knowledge(k.scores[::-1])
        add(a.replay,s,knowledge=k,next_knowledge=nk)
        np.testing.assert_array_equal(a.replay.data['knowledge_scores'][0].astype(np.float32),k.scores)
        before=k.scores.copy();k.scores[:]=0
        np.testing.assert_array_equal(a.replay.data['knowledge_scores'][0].astype(np.float32),before)
        b=a.replay.sample(1,'cpu',(.2,1.5))
        np.testing.assert_array_equal(b['next_knowledge']['scores'][0].numpy(),nk.scores)
        self.assertEqual(b['knowledge']['scores'].dtype,torch.float32)
        self.assertTrue(np.array_equal(np.argsort(before),np.argsort(before.astype(np.float16))))
        f=AdaptiveKnowledgeFusion(config(fusion_mode='fixed'));q=torch.linspace(-1e9,1e9,225)[None]
        knowledge=knowledge_tensors(nk,'cpu');out=f(torch.zeros(1,10),q,torch.ones(1,225,dtype=torch.bool),knowledge)
        normalized=(knowledge['scores']-knowledge['scores'].mean())/knowledge['scores'].std(unbiased=False)
        torch.testing.assert_close(out['q_mix'],.6*q+.4*10*normalized,atol=64.,rtol=1e-6)

    def test_evaluation_runs_fusion_without_teacher_override(self):
        a=HighLevelAgent(config(),PROFILE);env,m=open_environment(timeout=2)
        space=SubgoalSpace(env.scan_angle_min,env.scan_angle_increment);teacher=FrontierTeacher()
        with patch.object(teacher,'evaluate',wraps=teacher.evaluate) as planned:
            t,r=main.run_segment(a,env,space,m,IdealSubgoalExecutor(.15,1.),0,teacher,True)
        self.assertGreater(planned.call_count,0);self.assertEqual(r['p_teacher'],0.)
        self.assertEqual(r['epsilon'],0.);self.assertEqual(r['behavior_source'],'student')
        self.assertEqual(r['executed_action'],r['fused_greedy'])
        env=Sim2DEnv(PROFILE,2);env.show_memory=False
        with self.assertRaisesRegex(ValueError,'knowledge controller'):
            main.evaluate(a,env,space,config(),IdealSubgoalExecutor(.15,1.))
        plain=HighLevelAgent(config(fusion_mode='none',teacher_rollout='off'),PROFILE)
        with patch.object(FrontierTeacher,'evaluate',side_effect=AssertionError('none planner')),contextlib.redirect_stdout(io.StringIO()):
            main.evaluate(plain,env,space,config(),IdealSubgoalExecutor(.15,1.))

    def test_next_knowledge_reused_and_reset_clears(self):
        a=HighLevelAgent(config(teacher_rollout='off'),PROFILE);env,m=open_environment(timeout=800)
        space=SubgoalSpace(env.scan_angle_min,env.scan_angle_increment);teacher=FrontierTeacher()
        # Stationary short execution keeps a genuine nonterminal snapshot.
        class Still:
            name='ideal'
            def execute(self,env,subgoal,mapping,space,exact):
                return dict(duration=.2,equivalent_low_steps=1.,reason='reached')
        with patch.object(teacher,'evaluate',wraps=teacher.evaluate) as planned:
            first,_=main.run_segment(a,env,space,m,Still(),0,teacher,True)
            second,_=main.run_segment(a,env,space,m,Still(),0,teacher,True)
        self.assertEqual(planned.call_count,3)
        self.assertIs(first['next_knowledge'],second['knowledge'])
        np.testing.assert_array_equal(first['next_state']['map'],second['state']['map'])
        main.reset_episode(env,space,m,'u_wall',3);self.assertIsNone(env.decision_cache)

    def test_v3_explicit_neural_initialization_only(self):
        a=HighLevelAgent(config(),PROFILE)
        old=SimpleDuelingQNetwork();weights=copy.deepcopy(old.state_dict())
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'old.pt'
            from util import HIGH_SPEC
            torch.save(dict(algorithm='FRONTIER_DDQN',version=3,input_spec=HIGH_SPEC,robot_profile=PROFILE,online=weights),path)
            with contextlib.redirect_stdout(io.StringIO()) as text:a.initialize_from_v3(path)
            self.assertIn('loaded neural weights',text.getvalue())
        for n,p in weights.items():torch.testing.assert_close(p,a.online.neural.state_dict()[n],atol=0,rtol=0)
        self.assertEqual(a.replay.size,0);self.assertEqual(a.updates,0);self.assertEqual(len(a.optimizer.state),0)
        self.assertTrue((a.online.fusion.gate[2].weight==0.).all())
        for n,p in a.online.state_dict().items():torch.testing.assert_close(p,a.target.state_dict()[n],atol=0,rtol=0)

    def test_unchanged_low_executors_and_existing_search(self):
        backup=ROOT/'backups/20261112T051913651432Z'
        for file,names in [('sim2d_env.py',('Sim2DEnv','IdealSubgoalExecutor')),('ppo_agent.py',('FrozenPPOController',)),('main.py',('PPOExecutor',))]:
            old=ast.parse((backup/file).read_text());new=ast.parse((ROOT/file).read_text())
            for name in names:
                node=lambda tree:next(n for n in tree.body if getattr(n,'name',None)==name)
                self.assertEqual(ast.dump(node(old)),ast.dump(node(new)),name)
        old=ast.parse((backup/'util.py').read_text());new=ast.parse((ROOT/'util.py').read_text())
        cls=lambda tree:next(n for n in tree.body if getattr(n,'name',None)=='FrontierTeacher')
        for method in ('planning_free','search','frontiers','information_gain','path_deviation'):
            node=lambda tree:next(n for n in cls(tree).body if getattr(n,'name',None)==method)
            self.assertEqual(ast.dump(node(old)),ast.dump(node(new)),method)


class PeriodicPPOTests(unittest.TestCase):
    def test_save_before_ppo_evaluation_ranking_and_labels(self):
        from unittest.mock import Mock
        import csv
        agent=Mock(updates=3)
        config_values=config()
        counters=dict(high_decisions=10000,high_transitions=10000,equivalent_low_steps=20.,simulated_time=4.,
                      episodes=1,eval_wall_seconds=0.,eval_high_decisions=0)
        rates=dict(success=.5,collision=.25,timeout=.25,no_safe_action=0.)
        rows=[dict(executor='ppo',scenario='u_wall',outcome='success',spl=.6,high_decisions=3)]
        executor=Mock(name='executor');records=[];writer=Mock()
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)
            def evaluate(*args,**kwargs):
                self.assertEqual(agent.save.call_count,1 if counters['high_decisions']==10000 else 3)
                self.assertIs(args[4],executor)
                return rates,rows
            with patch.object(main,'evaluate',side_effect=evaluate):
                main.save_evaluate(agent,None,None,config_values,counters,['success'],run,records,writer,executor,False)
                counters.update(high_decisions=20000,high_transitions=20000)
                # Same success rate and SPL: later model ranks first.
                main.save_evaluate(agent,None,None,config_values,counters,['success'],run,records,writer,executor,True)
            self.assertEqual(agent.save.call_count,3)
            self.assertEqual([r['high_decisions'] for r in records],[20000,10000])
            self.assertEqual(records[0]['selection_metric'],'ppo')
            self.assertEqual(records[0]['ppo_integrated_success_rate'],.5)
            self.assertEqual(records[0]['ppo_spl'],.6)
            self.assertTrue((run/'ppo_tasks_high_010000.csv').exists())
            self.assertFalse(list(run.glob('ideal_tasks*')))
            fields=next(csv.reader(io.StringIO((run/'checkpoint_metrics.csv').read_text())))
            self.assertNotIn('ideal_success_rate',fields)
        tags=[call.args[0] for call in writer.add_scalar.call_args_list]
        self.assertIn('eval/ppo_success_rate',tags);self.assertIn('eval/ppo_spl',tags)
        self.assertTrue(all(tag.startswith('eval/ppo_') for tag in tags))

    def test_default_interval_and_executor_with_real_frozen_low(self):
        with tempfile.TemporaryDirectory() as d:
            args=['main.py','--device','cpu','--max-high-decisions','1','--eval-episodes','1',
                  '--timeout-steps','2','--batch-size','2','--warmup','2','--replay-capacity','16',
                  '--output-dir',d]
            with patch.object(sys,'argv',args),contextlib.redirect_stdout(io.StringIO()) as output:
                main.main()
            run=next(Path(d).glob('frontier_fast_*'))
            values=json.loads((run/'config.json').read_text())
            self.assertEqual(values['eval_interval_high'],10000)
            self.assertEqual(values['eval_episodes'],1) # Explicit override; CLI default remains 20.
            self.assertEqual(values['eval_executor'],'ppo');self.assertEqual(values['high_train_executor'],'ideal')
            self.assertEqual(output.getvalue().count('eval executor=ppo'),1)
            self.assertTrue((run/'ppo_tasks_high_000001.csv').exists())

    def test_ideal_training_ppo_periodic_restore_and_environment_isolation(self):
        import csv
        old_ideal=IdealSubgoalExecutor.execute;old_ppo=main.PPOExecutor.execute;old_eval=main.evaluate
        controllers=[];initial=[];evaluated=[]
        def load(*args):
            controller=FrozenPPOController(*args);controllers.append(controller)
            initial.append({n:copy.deepcopy(getattr(controller.agent,n).state_dict()) for n in ('actor','critic','fuzzy','fusion')})
            return controller
        with tempfile.TemporaryDirectory() as d:
            base=['main.py','--device','cpu','--max-high-decisions','5','--eval-interval-high','2',
                  '--eval-episodes','1','--timeout-steps','4','--batch-size','2','--warmup','2',
                  '--replay-capacity','32','--teacher-demo-decisions','2','--teacher-mixed-end','5',
                  '--trace','on','--output-dir',d]
            with patch.object(main,'FrozenPPOController',side_effect=load) as loader,patch.object(IdealSubgoalExecutor,'execute',autospec=True,side_effect=old_ideal) as ideal,patch.object(main.PPOExecutor,'execute',autospec=True,side_effect=old_ppo) as ppo:
                def evaluate(*args,**kwargs):
                    agent,eval_env=args[:2];train_env=ideal.call_args.args[1];mapping=ideal.call_args.args[3]
                    self.assertIsNot(eval_env,train_env)
                    position=train_env.position.copy();occupancy=mapping.snapshot();cache=train_env.decision_cache
                    replay_size=agent.replay.size;numpy_rng=np.random.get_state();torch_rng=torch.get_rng_state()
                    step=kwargs['decisions'];run=next(Path(d).glob('frontier_fast_*'))
                    self.assertTrue((run/('high_{:06d}.pt'.format(step))).exists())
                    result=old_eval(*args,**kwargs);evaluated.append(step)
                    np.testing.assert_array_equal(train_env.position,position)
                    np.testing.assert_array_equal(mapping.snapshot(),occupancy)
                    self.assertIs(train_env.decision_cache,cache);self.assertEqual(agent.replay.size,replay_size)
                    np.testing.assert_array_equal(np.random.get_state()[1],numpy_rng[1])
                    self.assertTrue(torch.equal(torch.get_rng_state(),torch_rng))
                    return result
                with patch.object(main,'evaluate',side_effect=evaluate),patch.object(sys,'argv',base),contextlib.redirect_stdout(io.StringIO()) as output:
                    main.main()
                self.assertEqual(loader.call_count,1);self.assertEqual(ideal.call_count,5)
                self.assertGreaterEqual(ppo.call_count,3)
            self.assertEqual(evaluated,[2,4,5]);self.assertEqual(output.getvalue().count('eval executor=ppo'),3)
            run=next(Path(d).glob('frontier_fast_*'));saved=torch.load(run/'last.pt',weights_only=False,map_location='cpu')
            self.assertEqual(saved['version'],4);self.assertEqual(saved['counters']['high_decisions'],5)
            self.assertEqual(saved['replay']['size'],5)
            train_rows=list(csv.DictReader(io.StringIO((run/'segments.csv').read_text())))
            self.assertEqual(len(train_rows),5);self.assertTrue(all(r['executor']=='ideal' for r in train_rows))
            summary=list(csv.DictReader(io.StringIO((run/'checkpoint_metrics.csv').read_text())))
            self.assertEqual(len(summary),3);self.assertTrue(all(r['selection_metric']=='ppo' for r in summary))
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            events=EventAccumulator(str(run));events.Reload();tags=events.Tags()['scalars']
            self.assertIn('eval/ppo_success_rate',tags);self.assertNotIn('eval/ideal_success_rate',tags)
            self.assertEqual([e.step for e in events.Scalars('eval/ppo_success_rate')],[2,4,5])
            # A pre-change v4 has the same model state but older evaluation configuration.
            previous=torch.load(run/'high_000002.pt',weights_only=False,map_location='cpu')
            previous['config'].update(eval_executor='ideal',eval_interval_high=2000)
            legacy=Path(d)/'previous_v4.pt';torch.save(previous,legacy)
            resumed=Path(d)/'resumed'
            args=base.copy();args[args.index('--max-high-decisions')+1]='6'
            args[args.index('--output-dir')+1]=str(resumed);args+=['--checkpoint',str(legacy)]
            with patch.object(main,'FrozenPPOController',side_effect=load) as loader,patch.object(sys,'argv',args),contextlib.redirect_stdout(io.StringIO()) as output:
                main.main()
            self.assertEqual(loader.call_count,1);self.assertEqual(output.getvalue().count('eval executor=ppo'),2)
            restored=next(resumed.glob('frontier_fast_*'))
            models=sorted(p.name for p in restored.glob('high_*.pt'))
            self.assertEqual(models,['high_000004.pt','high_000006.pt'])
            final=torch.load(restored/'last.pt',weights_only=False,map_location='cpu')
            self.assertEqual(final['counters']['high_decisions'],6);self.assertEqual(final['replay']['size'],6)
        for controller,before in zip(controllers,initial):
            for n,weights in before.items():
                module=getattr(controller.agent,n)
                self.assertTrue(all(not p.requires_grad for p in module.parameters()))
                for key,value in weights.items():self.assertTrue(torch.equal(value,module.state_dict()[key]))


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
