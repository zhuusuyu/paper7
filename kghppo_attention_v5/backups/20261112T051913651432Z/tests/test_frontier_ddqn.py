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
                  HighReplayBuffer, high_state, state_tensors, teacher_cross_entropy, SubgoalSpace)


def config(**overrides):
    result=dict(device='cpu',high_lr=3e-4,replay_capacity=32,batch_size=2,warmup=2,
                updates_per_decision=2,target_sync_decisions=2,epsilon_initial=.3,epsilon_final=.02,
                epsilon_decay_decisions=20,gamma=.99,discount_reference_steps=25.,max_grad_norm=.5,
                lambda_initial=.5,guidance='on',teacher_temperature=1.,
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
                teacher_action=1,teacher_valid=True,behavior_source='student')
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
        self.assertLess(per_row*50000,400_000_000)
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
    env.goal_seen=env.goal_near=False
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
        a=self.agent()
        self.assertEqual(a.teacher_probability(0),1.);self.assertEqual(a.teacher_probability(2),1.)
        self.assertAlmostEqual(a.teacher_probability(4),.5);self.assertEqual(a.teacher_probability(6),0.)
        self.assertEqual(a.knowledge_coefficient(2),.5);self.assertEqual(a.knowledge_coefficient(6),0.)
        off=self.agent(guidance='off')
        self.assertEqual(off.teacher_probability(0),0.);self.assertEqual(off.knowledge_coefficient(0),0.)

    def test_default_boundaries_continuity_and_shared_updates(self):
        a=self.agent(teacher_demo_decisions=50000,teacher_mixed_end=120000,updates_per_decision=4,warmup=4096)
        for n,expected in ((0,1.),(49999,1.),(50000,1.),(85000,.5),(119999,1/70000),(120000,0.),(200000,0.)):
            self.assertAlmostEqual(a.guidance_factor(n),expected)
            self.assertAlmostEqual(a.teacher_probability(n),expected)
            self.assertAlmostEqual(a.knowledge_coefficient(n),.5*expected)
        with patch.object(a,'update',return_value={'td':0.}) as update:
            a.learn(85000)
        self.assertEqual([call.args[0] for call in update.call_args_list],[.25]*4)

    def test_exit_skips_teacher_and_imitation_but_keeps_demo_td(self):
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
        with patch.object(teacher,'recommend',side_effect=AssertionError('Teacher after exit')):
            _,record=main.run_segment(a,env,space,m,IdealSubgoalExecutor(.15,1.),120000,teacher,exploration_decisions=0)
        self.assertEqual(record['behavior_source'],'student');self.assertFalse(record['teacher_queried'])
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
            view=dict(frontiers=np.empty((0,2)),path=np.empty((0,2)),detail='test')
            with patch.object(a,'select_action',return_value=(student,dict(student_action=student,student_greedy=student,epsilon=.3))),patch.object(teacher,'recommend',return_value=(label if valid else -1,valid,'direct_goal' if valid else 'abstain',view)):
                transition,record=main.run_segment(a,env,space,m,executor,0,teacher)
            self.assertEqual(transition['action'],label if valid else student)
            self.assertEqual(transition['behavior_source'],'teacher' if valid else 'student')
            self.assertEqual(record['teacher_fallback'],not valid)
            a.replay.add(**transition)
            self.assertEqual(record['executed_action'],transition['action'])

    def test_ddqn_float_duration_mask_and_bootstrap(self):
        a=self.agent(batch_size=3)
        class FixedQ(nn.Module):
            def __init__(self,values):super().__init__();self.values=nn.Parameter(torch.tensor(values,dtype=torch.float32))
            def forward(self,m,r):return self.values.expand(len(m),-1)
        a.online=FixedQ([0.,3.,100.]);a.target=FixedQ([20.,7.,500.])
        a.optimizer=torch.optim.Adam(a.online.parameters(),lr=1e-3)
        m=torch.tensor([[True,True,False]]*3)
        batch=dict(states=(torch.zeros(3,1,60,60),torch.zeros(3,10)),next_states=(torch.zeros(3,1,60,60),torch.zeros(3,10)),
                   masks=m,next_masks=torch.tensor([[False]*3,[True,True,False],[False]*3]),
                   rewards=torch.ones(3),actions=torch.zeros(3,dtype=torch.long),equivalent_low_steps=torch.tensor([25.,37.5,25.]),
                   terminated=torch.tensor([True,False,False]),truncated=torch.tensor([False,True,False]))
        with patch.object(a.replay,'sample',return_value=batch):loss=a.update(0.)
        expected=torch.nn.functional.smooth_l1_loss(torch.zeros(3),torch.tensor([1.,1.+.99**1.5*7.,1.]))
        self.assertAlmostEqual(loss['td'],float(expected),places=5)

    def test_save_restore_and_adaptation_replay_clear(self):
        a=self.agent();s=state()
        for _ in range(2):add(a.replay,s)
        a.learn(2);a.learn(3)
        self.assertEqual(a.target_syncs,1)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model.pt';a.save(path,dict(high_decisions=12))
            saved=torch.load(path,map_location='cpu',weights_only=False)
            self.assertEqual(saved['version'],3);self.assertNotIn('low_checkpoint',saved)
            b=self.agent();b.restore(saved)
            self.assertEqual(b.replay.size,2);self.assertEqual(b.updates,a.updates)
            c=self.agent();c.restore(saved,load_replay=False)
            self.assertEqual(c.replay.size,0)
            for k,v in a.online.state_dict().items():self.assertTrue(torch.equal(v,c.online.state_dict()[k]))

    def test_both_executors_pure_student_low_frozen_five_scenes(self):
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
            with patch.object(FrontierTeacher,'__init__',side_effect=AssertionError('Teacher constructed')),patch.object(FrontierTeacher,'search',side_effect=AssertionError('planning used')),contextlib.redirect_stdout(io.StringIO()):
                rates,rows=main.evaluate(a,env,space,config(),executor)
            self.assertEqual(sum(rates.values()),1.)
            self.assertEqual(rows[0]['seed'],5000000)

    def test_no_safe_action_and_reset_error(self):
        a=self.agent();space=SubgoalSpace(PROFILE['scan_angle_min'],PROFILE['scan_angle_increment'])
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
            main.evaluate(a,evaluation,space,config(),IdealSubgoalExecutor(.15,1.))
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

    def test_low_source_network_teacher_and_ros_unchanged(self):
        for file,names in [('util.py',('Actor','Critic','FuzzyKnowledge','HyperFusion','compute_gae','goal_observation','SubgoalSpace','SubgoalProgress','SimpleDuelingQNetwork','FrontierTeacher')),
                           ('ppo_agent.py',('PPOAgent',))]:
            old=ast.parse((ROOT/'legacy_frontier_v1'/file).read_text());new=ast.parse((ROOT/file).read_text())
            old={n.name:ast.dump(n) for n in old.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
            new={n.name:ast.dump(n) for n in new.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
            for name in names:self.assertEqual(old[name],new[name],name)
        for file in ('eval.py','turtlebot3_env.py'):
            self.assertEqual((ROOT/file).read_bytes(),(ROOT/'legacy_frontier_v1'/file).read_bytes())


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
