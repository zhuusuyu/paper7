"""Numerical and bounded real-PPO regressions; not a navigation benchmark."""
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
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent/'kghtd3_attention'
sys.path.insert(0,str(ROOT))
import main
from ppo_agent import HighLevelAgent,FrozenPPOController
from sim2d_env import Sim2DEnv,IdealSubgoalExecutor,SCENARIOS
from util import (OnlineOccupancyMap as Map,ContinuousSubgoalSpace,FrontierTeacher,FrontierKnowledge,
                  HighRolloutBuffer,HighActor,HighValue,HighHyperFusion,HIGH_SPEC,high_state,state_tensors,
                  knowledge_tensors,empty_knowledge,radial_squash,radial_inverse,radial_log_prob,compute_gae,subgoal_reach_radius,subgoal_switch_event)
PROFILE=json.loads((ROOT/'robot_profile.json').read_text())


def config(**changes):
    values=dict(device='cpu',guidance='on',attention_prior_scale=1.,initial_log_std=-3.,
                actor_lr=3e-4,critic_lr=3e-4,horizon=4,batch_size=2,epochs=1,gamma=.99,gae_lambda=.95,
                clip_ratio=.2,max_grad_norm=.5,guidance_floor_initial=.8,guidance_floor_steps=10,
                imitation_coef=1.,eval_episodes=1,scenario='all',timeout_steps=3,trace='off',
                low_checkpoint=str(main.DEFAULT_LOW),frontier_weights=(1.,1.,1.),teacher_min_progress=.05)
    values.update(changes);return values


def space():return ContinuousSubgoalSpace(PROFILE['scan_angle_min'],PROFILE['scan_angle_increment'])


def state(occupancy=None,position=(.1,.1),goal=(3.1,.1),yaw=0.,scan=None):
    m=Map(PROFILE['scan_angle_min'],PROFILE['scan_angle_increment'])
    if occupancy is not None:m.seen[:]=occupancy!=-1;m.log_odds[:]=np.where(occupancy==0,-1.,1.)
    return high_state(m,np.array(position),yaw,np.array(goal),np.full(360,3.5) if scan is None else scan)


def known_state(**kwargs):return state(np.zeros((60,60),np.int8),**kwargs)


def knowledge(action=(1.,.2),available=True):
    k=empty_knowledge();k.update(action=np.array(action,np.float32),available=available,reason='test')
    k['prior']=np.maximum(np.cos(np.arange(60)*2*np.pi/60),0.).astype(np.float32) if available else np.zeros(60,np.float32)
    return k


def open_env(timeout=800):
    env=Sim2DEnv(PROFILE,timeout);env.show_memory=False;env.reset('door',3)
    env.walls=np.array([[-6.1,-6.1,-5.9,6.1],[5.9,-6.1,6.1,6.1],[-5.9,-6.1,5.9,-5.9],[-5.9,5.9,5.9,6.1]])
    env.position=np.zeros(2);env.yaw=0.;env.goal_xy=np.array([4.,4.]);env.subgoal_xy=env.goal_xy.copy()
    env.field=env.field.__class__(env.walls,env.position,env.goal_xy);env.initial_distance=env.field.initial_distance
    env.trajectory=[env.position.copy()];env.goal_seen=env.goal_near=False
    env.state,env.info=env._observe(False)
    m=Map(env.scan_angle_min,env.scan_angle_increment);m.observe(env.ranges,env.position,env.yaw)
    return env,m


def add_sample(agent,s,k,reward=1.,terminated=False,truncated=False,n=0):
    sample=agent.select_action(s,k,n)
    agent.buffer.add(s,s,sample['raw_action'],sample['log_prob'],sample['floor'],k,sample['guidance'],reward,terminated,truncated)


class RadialAndStateTests(unittest.TestCase):
    def test_radial_jacobian_inverse_and_zero_limit(self):
        for pair in ((0.,0.),(1e-9,-1e-9),(.3,-.7),(5.,-3.)):
            raw=torch.tensor(pair,dtype=torch.float64,requires_grad=True)
            action=radial_squash(raw);jac=torch.autograd.functional.jacobian(radial_squash,raw)
            distribution=Normal(torch.zeros(2,dtype=torch.float64),torch.ones(2,dtype=torch.float64))
            logdet=distribution.log_prob(raw).sum()-radial_log_prob(distribution,raw)
            torch.testing.assert_close(logdet,torch.linalg.slogdet(jac)[1],atol=1e-8,rtol=1e-8)
            torch.testing.assert_close(radial_inverse(action),raw,atol=1e-8,rtol=1e-8)
            self.assertLessEqual(float(action.norm()),3.5)
            radial_log_prob(distribution,raw).backward();self.assertTrue(torch.isfinite(raw.grad).all())
        raw=torch.tensor([[100.,-100.]],requires_grad=True)
        logp=radial_log_prob(Normal(torch.zeros_like(raw),torch.ones_like(raw)),raw)
        logp.sum().backward();self.assertTrue(torch.isfinite(logp).all());self.assertTrue(torch.isfinite(raw.grad).all())

    def test_circle_and_minimum_preserve_direction(self):
        a=radial_squash(torch.randn(1000,2)*3.)
        self.assertTrue((a.norm(dim=-1)<=3.5+1e-6).all())
        p=space().enforce_minimum([.03,.04],3.)
        np.testing.assert_allclose(p,[.3,.4]);self.assertAlmostEqual(np.linalg.norm(p),.5)
        np.testing.assert_array_equal(space().enforce_minimum([0.,0.],3.),[0.,0.])
        self.assertEqual(space().invalid_reason(np.zeros(2),known_state()),'radius')
        self.assertAlmostEqual(np.linalg.norm(space().enforce_minimum([.03,.04],.3)),.1)

    def test_3966_shared_state_map_marks_and_bounds(self):
        s=known_state(position=(-3.1,1.1),goal=(2.1,-2.1))
        self.assertEqual(sum(s[k].size for k in ('map','scan','robot')),3966)
        m,l,r=state_tensors(s,'cpu')
        self.assertEqual((m.shape,l.shape,r.shape),((1,3,60,60),(1,360),(1,6)))
        torch.testing.assert_close(l,torch.ones_like(l))
        for channel,position in ((1,s['robot'][:2]),(2,s['robot'][4:6])):
            peak=np.unravel_index(int(m[0,channel].argmax()),(60,60))
            np.testing.assert_allclose(Map.centers(peak),position,atol=1e-6)
        np.testing.assert_array_equal(Map.inside([[-6.,-6.],[6.,0.]]),[True,False])
        m=Map(0.,2*np.pi/360)
        with self.assertRaisesRegex(ValueError,'no observations were cropped'):m.observe(np.full(360,3.5),np.array([5.,0.]),0.)

    def test_attention_shape_gradients_and_no_prior_gradient(self):
        actor=HighActor(PROFILE['scan_angle_min'],PROFILE['scan_angle_increment'])
        value=HighValue()
        self.assertFalse({id(p) for p in actor.parameters()} & {id(p) for p in value.parameters()})
        for size in (1,64):
            m=torch.zeros(size,3,60,60);scan=torch.ones(size,360);robot=torch.zeros(size,6)
            prior=torch.zeros(size,60,requires_grad=True)
            distribution,attention=actor(m,scan,robot,prior)
            self.assertEqual(distribution.mean.shape,(size,2));self.assertEqual(value(m,scan,robot).shape,(size,))
            torch.testing.assert_close(attention.sum(-1),torch.ones(size))
            (distribution.mean.square().mean()+attention[:,0].mean()).backward()
            self.assertIsNone(prior.grad)
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in actor.parameters()))
            actor.zero_grad(set_to_none=True)
        with torch.no_grad():actor.score.weight.zero_();actor.score.bias.zero_()
        prior=torch.zeros(1,60);prior[0,10]=1.
        _,attention=actor(torch.zeros(1,3,60,60),torch.ones(1,360),torch.zeros(1,6),prior)
        self.assertEqual(int(attention.argmax()),10)


class KnowledgeAndSafetyTests(unittest.TestCase):
    def test_available_goal_and_frontier_use_public_map(self):
        sp=space();s=known_state(goal=(1.1,.1))
        k=FrontierKnowledge(PROFILE,sp).observe(s)
        self.assertTrue(k['available']);self.assertEqual(k['reason'],'direct_goal')
        np.testing.assert_allclose(k['action'],[1.,0.],atol=1e-6)
        angles=PROFILE['scan_angle_min']+np.arange(360)*PROFILE['scan_angle_increment']
        sectors=np.stack((np.cos(angles),np.sin(angles)),-1).reshape(60,6,2).mean(1)
        self.assertGreater(sectors[np.argmax(k['prior']),0],.9)
        s['map'][:]=-1
        k=FrontierKnowledge(PROFILE,sp).observe(s)
        self.assertFalse(k['available']);self.assertTrue((k['prior']==0).all())
        with patch.object(Map,'__init__',side_effect=AssertionError('private map')):
            FrontierTeacher().recommend(s,sp)

    def test_u_backtracking_far_frontier_and_no_corner_cut(self):
        occ=np.ones((60,60),np.int8);occ[20:46,29:32]=0;occ[46,29:32]=-1
        s=state(occ,position=(.1,-1.5),goal=(.1,-4.1))
        from sim2d_env import raycast
        walls=np.array([[-6.1,-6.1,-.2,6.1],[.4,-6.1,6.1,6.1],[-.2,-6.1,.4,-2.]])
        s['scan']=raycast(np.array([.1-.032,-1.5]),space().directions,walls).astype(np.float32)
        k=FrontierKnowledge(PROFILE,space()).observe(s)
        self.assertTrue(k['available']);self.assertGreater(k['action'][1],0.)
        self.assertEqual(k['reason'],'frontier_exploration')
        self.assertEqual(space().invalid_reason(k['action'],s),'')
        free=np.eye(2,dtype=bool)
        self.assertTrue(np.isinf(FrontierTeacher.search(free,(0,0))[0][1,1]))

    def test_same_snapshot_has_same_recommendation(self):
        s=known_state();teacher=FrontierKnowledge(PROFILE,space())
        a=teacher.observe(s);b=teacher.observe(copy.deepcopy(s))
        for key in ('action','prior','risks'):np.testing.assert_array_equal(a[key],b[key])
        self.assertEqual(a['available'],b['available'])

    def test_all_invalid_reasons_and_no_shortening(self):
        s=known_state();sp=space();p=np.array([1.,0.]);cell=tuple(Map.cells(sp.to_world(p,s['robot'])))
        self.assertEqual(sp.invalid_reason(p,s),'')
        s['map'][cell]=-1;self.assertEqual(sp.invalid_reason(p,s),'unknown')
        s['map'][cell]=1;self.assertEqual(sp.invalid_reason(p,s),'occupied')
        s['map'][cell]=0;s['scan'][:]=.3;self.assertEqual(sp.invalid_reason(p,s),'lidar_unsafe')
        s=known_state(position=(5.5,.1),goal=(5.6,1.1))
        self.assertEqual(sp.invalid_reason(p,s),'outside_map')
        self.assertFalse(hasattr(sp,'project'))

    def test_invalid_occupied_unknown_are_minus101_and_never_move(self):
        for occupancy in (-1,1):
            env,m=open_env();a=HighLevelAgent(config(),PROFILE);point=np.array([1.,0.],np.float32)
            cell=tuple(Map.cells(env.position+point));m.seen[cell]=occupancy!=-1;m.log_odds[cell]=1.
            sample=dict(proposal=point,raw_action=np.array([.3,0.]),log_prob=0.,floor=.8,guidance=np.array([.9,.5,1.]))
            position=env.position.copy()
            with patch.object(a,'select_action',return_value=sample),patch.object(main.PPOExecutor,'execute',side_effect=AssertionError('invalid motion')):
                t,r=main.run_segment(a,env,space(),m,main.PPOExecutor(None),lambda s:empty_knowledge(),0)
            self.assertEqual(t['reward'],-101.);self.assertTrue(t['terminated']);self.assertFalse(t['truncated'])
            np.testing.assert_array_equal(env.position,position);self.assertEqual(env.steps,0)
            self.assertEqual(r['invalid_reason'],'unknown' if occupancy==-1 else 'occupied')
            self.assertEqual(env.info['outcome'],'invalid_subgoal')


class SafeWaypointTests(unittest.TestCase):
    def test_narrow_teacher_finds_safe_points_beside_reference_path(self):
        env=Sim2DEnv(PROFILE,800);env.show_memory=False;m=Map(env.scan_angle_min,env.scan_angle_increment)
        main.reset_episode(env,m,'narrow',5000014)
        s=high_state(m,env.position,env.yaw,env.goal_xy,env.ranges)
        k=FrontierKnowledge(PROFILE,space()).observe(s)
        self.assertTrue(k['available']);self.assertEqual(space().invalid_reason(k['action'],s),'')
        self.assertGreater(k['action'][0],2.5);self.assertLess(abs(k['action'][1]),.2)
        # Topology never invents clearance or removes another ring of free cells.
        np.testing.assert_array_equal(FrontierTeacher.planning_free(s['map']),s['map']==0)

    def test_batch_validity_matches_scalar_and_empty_input(self):
        s=known_state(position=(4.1,.1),goal=(1.,1.));s['map'][28:32,53:55]=1;s['map'][35:40,40:47]=-1
        points=np.random.default_rng(2).uniform(-4.,4.,(80,2))
        points=np.vstack((points,[[0.,0.],[np.nan,0.],[np.inf,0.]]))
        with np.errstate(invalid='ignore'):
            np.testing.assert_array_equal(space().valid_mask(points,s),[not space().invalid_reason(p,s) for p in points])
        self.assertEqual(space().valid_mask(np.empty((0,2)),s).shape,(0,))

    def test_bisection_keeps_verified_safe_end_for_all_invalid_reasons(self):
        cases=[]
        for value in (-1,1):
            s=known_state(position=(0.,0.));point=np.array([1.,0.]);teacher=np.array([1.,1.])
            s['map'][tuple(Map.cells(point))]=value;cases.append((s,point,teacher))
        s=known_state(position=(5.5,.1),goal=(4.,1.));cases.append((s,np.array([1.,0.]),np.array([-1.,0.])))
        s=known_state(position=(0.,0.));forward=(space().directions[:,0]>.98);s['scan'][forward]=.4
        cases.append((s,np.array([1.,0.]),np.array([-1.,0.])))
        s=known_state(position=(0.,0.));cases.append((s,np.zeros(2),np.array([1.,0.])))
        for s,point,teacher in cases:
            sp=space();self.assertEqual(sp.invalid_reason(teacher,s),'');self.assertNotEqual(sp.invalid_reason(point,s),'')
            with patch.object(sp,'invalid_reason',wraps=sp.invalid_reason) as check:
                corrected=sp.correct_towards_teacher(point,s,teacher)
            self.assertEqual(check.call_count,12);self.assertEqual(sp.invalid_reason(corrected,s),'')
            delta=point-teacher;fraction=float((corrected-teacher)@delta/(delta@delta))
            self.assertGreaterEqual(fraction,0.);self.assertLessEqual(fraction,1.)
            np.testing.assert_allclose(corrected,teacher+fraction*delta,atol=1e-10)

    def test_corrected_execution_keeps_raw_probability_and_actual_reward(self):
        env,m=open_env();point=np.array([1.,0.],np.float32);cell=tuple(Map.cells(point));m.seen[cell]=False
        s=high_state(m,env.position,env.yaw,env.goal_xy,env.ranges);k=knowledge(action=(1.,1.));a=HighLevelAgent(config(),PROFILE)
        with torch.no_grad():
            distribution,_,diagnostics,_=a.policy_distribution(state_tensors(s,'cpu'),knowledge_tensors(k,'cpu'),torch.tensor([.8]))
            raw=radial_inverse(torch.tensor(point))[None];logp=radial_log_prob(distribution,raw).item()
        sample=dict(proposal=point,raw_action=raw[0].numpy(),log_prob=logp,floor=.8,guidance=diagnostics[0].numpy())
        with patch.object(a,'select_action',return_value=sample):
            t,r=main.run_segment(a,env,space(),m,IdealSubgoalExecutor(.15,1.),lambda s:k,0)
        self.assertTrue(r['safety_corrected']);self.assertEqual(r['proposal_invalid_reason'],'unknown')
        self.assertEqual(r['invalid_reason'],'');self.assertEqual(r['r_invalid'],0.);self.assertGreater(r['duration'],0.)
        self.assertFalse(t['terminated']);self.assertEqual(space().invalid_reason([r['selected_x'],r['selected_y']],t['state']),'')
        self.assertGreater(r['correction_distance'],0.);np.testing.assert_array_equal(t['raw_action'],sample['raw_action'])
        a.buffer.add(**t);batch=a.buffer.tensors('cpu')
        distribution,_,_,_=a.policy_distribution(batch['states'],batch['knowledge'],batch['floors'])
        torch.testing.assert_close((radial_log_prob(distribution,batch['raw_actions'])-batch['log_probs']).exp(),torch.ones(1))
        self.assertAlmostEqual(t['reward'],sum(r[key] for key in ('r_arrival','r_step','r_dist','r_collision','r_invalid')))
        self.assertAlmostEqual(r['r_dist'],5.*(env.initial_distance-env.astar_distance()))

    def test_valid_point_is_not_replaced_by_teacher(self):
        env,m=open_env();a=HighLevelAgent(config(),PROFILE);sample=a.select_action(known_state(),knowledge(),0,True)
        sample['proposal']=np.array([1.,0.])
        with patch.object(a,'select_action',return_value=sample),patch.object(ContinuousSubgoalSpace,
                'correct_towards_teacher',side_effect=AssertionError('valid proposal changed')):
            _,r=main.run_segment(a,env,space(),m,IdealSubgoalExecutor(.15,1.),lambda s:knowledge(),0)
        self.assertFalse(r['safety_corrected']);self.assertEqual(r['correction_distance'],0.)
        np.testing.assert_allclose([r['selected_x'],r['selected_y']],[1.,0.])

    def test_shared_reach_radius_minimum_window_and_near_goal_precision(self):
        self.assertEqual(subgoal_reach_radius(2.),.3);self.assertEqual(subgoal_reach_radius(.4),.1)
        self.assertEqual(subgoal_reach_radius(2.,True),.1)
        for name in ('ideal','ppo'):
            env,m=open_env(timeout=2);env.goal_xy=np.array([.4,0.]);env.state,env.info=env._observe(False)
            env.goal_seen=env.goal_near=True;env.set_subgoal([.2,0.])
            executor=IdealSubgoalExecutor(.15,1.) if name=='ideal' else main.PPOExecutor(Mock(action=Mock(return_value=np.zeros(2))))
            result=executor.execute(env,env.subgoal_xy,m,space())
            self.assertEqual(result['reason'],'timeout');self.assertAlmostEqual(result['duration'],.4)
            env,m=open_env();env.set_subgoal([.2,0.])
            result=executor.execute(env,env.subgoal_xy,m,space())
            self.assertEqual(result['reason'],'subgoal_reached');self.assertAlmostEqual(result['duration'],.2)

    def test_ideal_goal_visibility_event_after_at_least_one_window(self):
        env,m=open_env();sp=space()
        with patch.object(sp,'goal_is_safe',return_value=True):
            result=IdealSubgoalExecutor(.15,1.).execute(env,np.array([0.,1.]),m,sp)
        self.assertEqual(result['reason'],'goal_visible');self.assertGreaterEqual(result['duration'],.2)
        np.testing.assert_array_equal(env.position,[0.,0.]);self.assertTrue(env.goal_seen)


class IdealExecutionTests(unittest.TestCase):
    def test_rotate_translate_timing_and_along_path_mapping(self):
        env,m=open_env();env.yaw=-.5;subgoal=np.array([.9,.4]);env.set_subgoal(subgoal)
        observed=[];original=m.observe
        def observe(scan,position,yaw):
            observed.append((position.copy(),yaw));return original(scan,position,yaw)
        m.observe=observe
        executor=IdealSubgoalExecutor(.15,1.,.2,PROFILE['collision_radius'])
        with patch.object(main.PPOExecutor,'execute',side_effect=AssertionError('PPO during ideal')):
            result=executor.execute(env,subgoal,m,space())
        expected_angle=math.atan2(.4,.9)
        travel=np.linalg.norm(subgoal)-.3+1e-8
        np.testing.assert_allclose(env.position,subgoal*travel/np.linalg.norm(subgoal),atol=1e-10)
        self.assertAlmostEqual(env.yaw,expected_angle)
        self.assertAlmostEqual(result['duration'],expected_angle+.5+travel/.15)
        self.assertAlmostEqual(result['equivalent_low_steps'],result['duration']/PROFILE['action_duration'])
        np.testing.assert_array_equal(env.velocity,[0.,0.]);self.assertEqual(result['reason'],'subgoal_reached')
        np.testing.assert_array_equal(observed[0][0],[0.,0.])
        distances=[np.linalg.norm(p) for p,_ in observed[1:]]
        np.testing.assert_allclose(distances[:-1],np.arange(.2,travel,.2),atol=1e-10)
        self.assertAlmostEqual(distances[-1],travel)
        self.assertEqual(env.info['outcome'],'running')

    def test_physical_collision_stops_before_wall_and_no_observations_beyond(self):
        env,m=open_env();env.walls=np.vstack((env.walls,[.9,-1.,1.1,1.]))
        observations=[];original=m.observe
        def observe(scan,position,yaw):
            observations.append(position.copy());return original(scan,position,yaw)
        m.observe=observe
        result=IdealSubgoalExecutor(.15,1.).execute(env,np.array([2.,0.]),m,space())
        self.assertEqual(result['reason'],'collision');self.assertTrue(env.info['collision'])
        self.assertLess(env.position[0],.9-PROFILE['collision_radius'])
        self.assertTrue(all(p[0]<=env.position[0] for p in observations))
        self.assertLess(env.path_length,1.)
        diagonal=IdealSubgoalExecutor.first_collision(np.array([0.,0.]),np.array([2.,2.]),
                                                      np.array([[1.,1.,2.,2.]]),.1)
        self.assertAlmostEqual(diagonal,(1.-.1/math.sqrt(2))/2.)

    def test_timeout_during_rotation_and_translation(self):
        for target in (np.array([0.,1.]),np.array([1.,0.])):
            env,m=open_env(timeout=2)
            result=IdealSubgoalExecutor(.15,1.).execute(env,target,m,space())
            self.assertAlmostEqual(result['duration'],.4);self.assertEqual(env.steps,2.)
            self.assertEqual(result['reason'],'timeout');self.assertTrue(env.info['timeout'])
            if target[0]==0.:
                np.testing.assert_array_equal(env.position,[0.,0.]);self.assertAlmostEqual(env.yaw,.4)
            else:
                np.testing.assert_allclose(env.position,[.06,0.]);self.assertEqual(env.yaw,0.)

    def test_goal_crossing_and_zero_displacement(self):
        env,m=open_env();env.goal_xy=np.array([.5,0.]);env.state,env.info=env._observe(False);env.goal_seen=env.goal_near=True
        result=IdealSubgoalExecutor(.15,1.).execute(env,np.array([1.,0.]),m,space())
        self.assertEqual(result['reason'],'success');self.assertLess(env.info['distance'],.1)
        self.assertLess(env.position[0],.5);self.assertLess(env.path_length,.5)
        env,m=open_env();env.yaw=.7
        result=IdealSubgoalExecutor(.15,1.).execute(env,env.position.copy(),m,space())
        self.assertEqual(result['duration'],PROFILE['action_duration']);self.assertEqual(result['equivalent_low_steps'],1.)
        self.assertEqual(env.yaw,.7);self.assertTrue(np.isfinite(env.state).all())

    def test_invalid_ideal_proposal_still_terminates_without_motion(self):
        env,m=open_env();a=HighLevelAgent(config(),PROFILE)
        point=np.array([1.,0.],np.float32);cell=tuple(Map.cells(point));m.seen[cell]=False
        sample=dict(proposal=point,raw_action=np.array([.3,0.]),log_prob=0.,floor=.8,guidance=np.array([.9,.5,1.]))
        executor=IdealSubgoalExecutor(.15,1.)
        with patch.object(a,'select_action',return_value=sample),patch.object(executor,'execute',side_effect=AssertionError('invalid motion')):
            transition,record=main.run_segment(a,env,space(),m,executor,lambda s:empty_knowledge(),0)
        self.assertEqual(transition['reward'],-101.);self.assertTrue(transition['terminated'])
        self.assertFalse(transition['truncated']);self.assertEqual(record['executor'],'ideal')
        self.assertEqual(env.info['outcome'],'invalid_subgoal');self.assertEqual(env.sim_time,0.)


class FusionAndPPOTests(unittest.TestCase):
    def test_floor_only_exits_initial_constraint(self):
        a=HighLevelAgent(config(),PROFILE);states=state_tensors(known_state(),'cpu');k=knowledge_tensors(knowledge(),'cpu')
        self.assertAlmostEqual(a.guidance_floor(0),.8);self.assertEqual(a.guidance_floor(10),0.)
        distribution,il,d,_=a.policy_distribution(states,k,torch.tensor([.8]))
        self.assertAlmostEqual(float(d[0,0]),.9,places=6)
        _,_,d,_=a.policy_distribution(states,k,torch.zeros(1))
        self.assertAlmostEqual(float(d[0,0]),.5,places=6)
        self.assertEqual(distribution.mean.shape,(1,2));self.assertGreater(float(il),0.)

    def test_zero_knowledge_is_exact_neural_policy(self):
        a=HighLevelAgent(config(),PROFILE);states=state_tensors(known_state(),'cpu');k=knowledge_tensors(empty_knowledge(),'cpu')
        neural,_=a.actor(*states,k['prior'])
        fused,il,d,_=a.policy_distribution(states,k,torch.tensor([.8]))
        torch.testing.assert_close(fused.mean,neural.mean,rtol=0.,atol=0.)
        self.assertEqual(float(il),0.);self.assertEqual(float(d[0,0]),0.)

    def test_sample_log_probability_ratio_and_floors_are_saved(self):
        a=HighLevelAgent(config(),PROFILE);s=known_state();k=knowledge()
        for n in (0,9,10,12):add_sample(a,s,k,n=n)
        b=a.buffer.tensors('cpu');d,_,_,_=a.policy_distribution(b['states'],b['knowledge'],b['floors'])
        recomputed=radial_log_prob(d,b['raw_actions'])
        torch.testing.assert_close(recomputed,b['log_probs'],atol=2e-4,rtol=1e-5)
        torch.testing.assert_close((recomputed-b['log_probs']).exp(),torch.ones(4),atol=2e-4,rtol=1e-5)
        torch.testing.assert_close(b['floors'],torch.tensor([.8,.08,0.,0.]))
        a.update();self.assertEqual(a.buffer.size,0);self.assertEqual(a.updates,1)

    def test_ppo_gradients_reach_actor_and_hyper_but_not_knowledge(self):
        a=HighLevelAgent(config(),PROFILE);states=state_tensors(known_state(),'cpu');k=knowledge_tensors(knowledge(),'cpu')
        d,_,_,_=a.policy_distribution(states,k,torch.tensor([.3]))
        raw=d.mean.detach()+torch.tensor([[.03,-.02]])
        loss=-radial_log_prob(d,raw).mean();loss.backward()
        for module in (a.actor,a.fusion):self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters()))
        self.assertTrue(all(p.grad is None for p in a.value.parameters()))

    def test_imitation_only_updates_actor_and_attention(self):
        a=HighLevelAgent(config(),PROFILE);states=state_tensors(known_state(),'cpu');k=knowledge_tensors(knowledge(),'cpu')
        k['action'].requires_grad_(True);k['prior'].requires_grad_(True)
        _,il,_,_=a.policy_distribution(states,k,torch.tensor([.3]));il.mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in a.actor.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in a.actor.embedding.parameters()))
        self.assertTrue(all(p.grad is None for p in a.fusion.parameters()))
        self.assertIsNone(k['action'].grad);self.assertIsNone(k['prior'].grad)

    def test_update_changes_actor_fusion_value_and_uses_cached_knowledge(self):
        a=HighLevelAgent(config(),PROFILE)
        for i in range(4):add_sample(a,known_state(position=(.1+i*.1,.1)),knowledge(),reward=float(i-2),terminated=i==3,n=i)
        before={n:copy.deepcopy(getattr(a,n).state_dict()) for n in ('actor','fusion','value')}
        with patch.object(FrontierTeacher,'search',side_effect=AssertionError('planning inside PPO update')):result=a.update()
        self.assertTrue(all(np.isfinite(list(result['loss'].values()))))
        for name,values in before.items():self.assertTrue(any(not torch.equal(v,getattr(a,name).state_dict()[k]) for k,v in values.items()),name)

    def test_gae_termination_timeout_and_rollout_boundary(self):
        r=torch.tensor([1.,2.,3.,4.]);v=torch.tensor([.5,.5,.5,.5]);nv=torch.tensor([2.,2.,2.,2.])
        term=torch.tensor([False,True,False,False]);trunc=torch.tensor([False,False,True,False])
        advantage,target=compute_gae(r,v,nv,term,trunc,.99,.95)
        self.assertAlmostEqual(float(advantage[1]),1.5)
        self.assertAlmostEqual(float(advantage[2]),3.+.99*2.-.5,places=5)
        self.assertAlmostEqual(float(advantage[3]),4.+.99*2.-.5,places=5)
        self.assertAlmostEqual(float(advantage[0]),1.+.99*2.-.5+.99*.95*1.5,places=5)
        torch.testing.assert_close(target,v+advantage)

    def test_compact_rollout_copies_and_checkpoint_restores(self):
        a=HighLevelAgent(config(),PROFILE);s=known_state();k=knowledge()
        for i in range(4):add_sample(a,s,k,reward=float(i),terminated=i==3,n=i)
        s['map'][:]=1;s['scan'][:]=0.;k['action'][:]=0.
        self.assertTrue((a.buffer.maps==1).all());self.assertTrue((a.buffer.scans==3.5).all())
        self.assertTrue((a.buffer.knowledge['action'][:,0]==1.).all())
        bytes_total=sum(getattr(a.buffer,n).nbytes for n in ('maps','next_maps','scans','next_scans','robots','next_robots'))+sum(v.nbytes for v in a.buffer.data.values())+sum(v.nbytes for v in a.buffer.knowledge.values())
        self.assertLess(bytes_total/4*256,3e6)
        a.update()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model.pt';a.save(path,dict(high_decisions=4))
            saved=torch.load(path,map_location='cpu',weights_only=False)
            self.assertEqual((saved['algorithm'],saved['version']),('FRONTIER_PPO_ATTENTION',2));self.assertNotIn('replay',saved)
            expected_np=np.random.random();expected_torch=torch.rand(1)
            other=HighLevelAgent(config(),PROFILE);add_sample(other,known_state(),knowledge());other.restore(saved)
            self.assertEqual(np.random.random(),expected_np);torch.testing.assert_close(torch.rand(1),expected_torch)
            for name in ('actor','fusion','value'):
                for key,value in getattr(a,name).state_dict().items():self.assertTrue(torch.equal(value,getattr(other,name).state_dict()[key]))
            self.assertEqual(other.updates,1);self.assertEqual(other.buffer.size,0)
            self.assertEqual(len(a.actor_optimizer.state),len(other.actor_optimizer.state))


class FlowTests(unittest.TestCase):
    def test_five_scenes_frozen_ppo_and_deterministic_fused_eval(self):
        a=HighLevelAgent(config(),PROFILE);controller=FrozenPPOController(main.DEFAULT_LOW,PROFILE,'cpu')
        low={n:copy.deepcopy(getattr(controller.agent,n).state_dict()) for n in ('actor','critic','fuzzy','fusion')}
        low_action=Mock(wraps=controller.action);controller.action=low_action
        observe=FrontierKnowledge(PROFILE,space()).observe
        for i,kind in enumerate(SCENARIOS):
            env=Sim2DEnv(PROFILE,3);env.show_memory=False;m=Map(env.scan_angle_min,env.scan_angle_increment)
            main.reset_episode(env,m,kind,3+i)
            t,r=main.run_segment(a,env,space(),m,main.PPOExecutor(controller),observe,i)
            self.assertTrue(np.isfinite(t['reward']));self.assertIn(r['invalid_reason'],('','unknown','occupied','outside_map','lidar_unsafe','radius'))
            a.buffer.add(**t)
            if a.buffer.size==4:a.update()
        before={n:copy.deepcopy(getattr(a,n).state_dict()) for n in ('actor','fusion','value')};observations=[]
        def record(s):observations.append(copy.deepcopy(s));return observe(s)
        eval_env=Sim2DEnv(PROFILE,3);eval_env.show_memory=False
        with contextlib.redirect_stdout(io.StringIO()):rates,rows=main.evaluate(a,eval_env,space(),config(),main.PPOExecutor(controller),record,25)
        self.assertGreater(len(observations),0);self.assertAlmostEqual(sum(rates.values()),1.)
        for name,values in before.items():
            for k,v in values.items():self.assertTrue(torch.equal(v,getattr(a,name).state_dict()[k]))
        for name,values in low.items():
            module=getattr(controller.agent,name);self.assertTrue(all(not p.requires_grad for p in module.parameters()))
            for k,v in values.items():self.assertTrue(torch.equal(v,module.state_dict()[k]))
        self.assertEqual(rows[0]['policy'],'fused');self.assertGreater(low_action.call_count,0)

    def test_low_and_physics_source_preservation_and_no_high_td3(self):
        for file,names in {'util.py':('Actor','Critic','FuzzyKnowledge','HyperFusion','compute_gae','goal_observation','OnlineOccupancyMap'),
                           'ppo_agent.py':('PPOAgent','FrozenPPOController'),
                           'sim2d_env.py':('Sim2DEnv','DistanceField','make_layout','raycast')}.items():
            old,new=ast.parse((BASE/file).read_text()),ast.parse((ROOT/file).read_text())
            for name in names:
                node=lambda t:next(n for n in t.body if getattr(n,'name',None)==name)
                self.assertEqual(ast.dump(node(old)),ast.dump(node(new)),name)
        self.assertEqual((BASE/'turtlebot3_env.py').read_bytes(),(ROOT/'turtlebot3_env.py').read_bytes())
        a=HighLevelAgent(config(),PROFILE)
        self.assertFalse(any(hasattr(a,n) for n in ('replay','actor_target','critic_target')))
        self.assertEqual(HIGH_SPEC['raw_state_dim'],3966)

    def test_real_cli_updates_leftovers_saves_evaluates_and_resumes(self):
        with tempfile.TemporaryDirectory() as d:
            args=['main.py','--device','cpu','--max-high-decisions','6','--horizon','4','--batch-size','2','--epochs','1',
                  '--eval-interval-high','3','--eval-episodes','1','--timeout-steps','2','--trace','on','--output-dir',d]
            executions=[];original=main.run_segment
            def run(*values,**kwargs):
                executions.append((values[4].name,values[7] if len(values)>7 else kwargs.get('deterministic',False)))
                return original(*values,**kwargs)
            with patch.object(sys,'argv',args),patch.object(main,'run_segment',side_effect=run), \
                    patch.object(main,'FrozenPPOController',wraps=FrozenPPOController) as loader, \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                main.main()
            self.assertEqual(loader.call_count,1)
            self.assertEqual(sum(not deterministic for _,deterministic in executions),6)
            self.assertTrue(all(name==('ppo' if deterministic else 'ideal') for name,deterministic in executions))
            self.assertEqual(output.getvalue().count('eval policy=fused'),2)
            run=next(Path(d).glob('frontier_ppo_*'));final=torch.load(run/'last.pt',map_location='cpu',weights_only=False)
            self.assertEqual(final['counters']['high_decisions'],6);self.assertEqual(final['updates'],2)
            first=torch.load(run/'high_000003.pt',map_location='cpu',weights_only=False)
            self.assertEqual(first['updates'],0)
            rows=list(csv.DictReader(io.StringIO((run/'segments.csv').read_text())));self.assertEqual(len(rows),6)
            self.assertTrue(all(row['executor']=='ideal' for row in rows))
            for path in run.glob('ppo_tasks_*.csv'):
                self.assertTrue(all(row['executor']=='ppo' for row in csv.DictReader(io.StringIO(path.read_text()))))
            metrics=list(csv.DictReader(io.StringIO((run/'checkpoint_metrics.csv').read_text())));self.assertEqual(len(metrics),2)
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            events=EventAccumulator(str(run));events.Reload()
            self.assertEqual([e.step for e in events.Scalars('eval/spl')],[3,6])
            child=Path(d)/'resume';args[args.index('--output-dir')+1]=str(child);args[args.index('--max-high-decisions')+1]='8'
            args+=['--checkpoint',str(run/'last.pt')]
            with patch.object(sys,'argv',args),contextlib.redirect_stdout(io.StringIO()):main.main()
            saved=torch.load(next(child.glob('frontier_ppo_*'))/'last.pt',map_location='cpu',weights_only=False)
            self.assertEqual(saved['counters']['high_decisions'],8);self.assertEqual(saved['updates'],3)
            self.assertEqual(saved['config']['train_executor'],'ideal')

    def test_ppo_training_legacy_resume_executor_lock_and_manual_eval(self):
        with tempfile.TemporaryDirectory() as d:
            args=['main.py','--device','cpu','--train-executor','ppo','--max-high-decisions','2',
                  '--horizon','2','--batch-size','2','--epochs','1','--eval-interval-high','2',
                  '--eval-episodes','1','--timeout-steps','1','--trace','on','--output-dir',d]
            with patch.object(sys,'argv',args),patch.object(IdealSubgoalExecutor,'execute',side_effect=AssertionError('ideal used')), \
                    contextlib.redirect_stdout(io.StringIO()):main.main()
            run=next(Path(d).glob('frontier_ppo_*'));saved=torch.load(run/'last.pt',map_location='cpu',weights_only=False)
            self.assertEqual(saved['config']['train_executor'],'ppo')
            self.assertTrue(all(r['executor']=='ppo' for r in csv.DictReader(io.StringIO((run/'segments.csv').read_text()))))
            del saved['config']['train_executor'];legacy=Path(d)/'old_v1.pt';torch.save(saved,legacy)
            resumed=Path(d)/'resume'
            args+=['--checkpoint',str(legacy)]
            args[args.index('--output-dir')+1]=str(resumed);args[args.index('--max-high-decisions')+1]='3'
            # Missing executor metadata keeps the original PPO executor rather than switching implicitly.
            idx=args.index('--train-executor');del args[idx:idx+2]
            with patch.object(sys,'argv',args),patch.object(IdealSubgoalExecutor,'execute',side_effect=AssertionError('legacy switched to ideal')), \
                    contextlib.redirect_stdout(io.StringIO()):main.main()
            final=torch.load(next(resumed.glob('frontier_ppo_*'))/'last.pt',map_location='cpu',weights_only=False)
            self.assertEqual(final['config']['train_executor'],'ppo');self.assertEqual(final['counters']['high_decisions'],3)
            with patch.object(sys,'argv',args+['--train-executor','ideal']),contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as error:main.main()
            self.assertEqual(error.exception.code,2)
            # Even an ideal-trained checkpoint is manually evaluated with frozen PPO.
            saved['config']['train_executor']='ideal';saved['version']=1;torch.save(saved,Path(d)/'ideal.pt')
            evaluation=Path(d)/'evaluation'
            with patch.object(sys,'argv',['main.py','--mode','eval','--device','cpu','--checkpoint',str(Path(d)/'ideal.pt'),
                                         '--eval-episodes','1','--timeout-steps','1','--output-dir',str(evaluation)]), \
                    patch.object(IdealSubgoalExecutor,'execute',side_effect=AssertionError('ideal evaluation')), \
                    patch.object(main.PPOExecutor,'execute',wraps=main.PPOExecutor(FrozenPPOController(main.DEFAULT_LOW,PROFILE,'cpu')).execute) as ppo, \
                    contextlib.redirect_stdout(io.StringIO()) as output:main.main()
            self.assertGreater(ppo.call_count,0);self.assertIn('executor=ppo',output.getvalue())
            self.assertIn('diagnostic_v1=True',output.getvalue())
            with patch.object(sys,'argv',args+['--checkpoint',str(Path(d)/'ideal.pt')]),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):main.main()
            tasks=next(evaluation.glob('evaluation_tasks_*.csv'))
            self.assertTrue(all(r['executor']=='ppo' for r in csv.DictReader(io.StringIO(tasks.read_text()))))

    def test_guidance_off_never_creates_teacher(self):
        with tempfile.TemporaryDirectory() as d:
            args=['main.py','--device','cpu','--guidance','off','--max-high-decisions','2','--horizon','2',
                  '--batch-size','2','--epochs','1','--eval-interval-high','2','--eval-episodes','1','--timeout-steps','1','--output-dir',d]
            with patch.object(sys,'argv',args),patch.object(FrontierKnowledge,'__init__',side_effect=AssertionError('knowledge on off mode')),contextlib.redirect_stdout(io.StringIO()):main.main()
            saved=torch.load(next(Path(d).glob('frontier_ppo_*'))/'last.pt',map_location='cpu',weights_only=False)
            self.assertEqual(saved['config']['guidance'],'off')

    def test_reject_td3_checkpoint_at_entry(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'td3.pt';torch.save(dict(algorithm='FRONTIER_TD3',version=5),path)
            with patch.object(sys,'argv',['main.py','--device','cpu','--checkpoint',str(path)]),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as result:main.main()
            self.assertEqual(result.exception.code,2)

    def test_render_and_close_keep_running(self):
        import matplotlib
        matplotlib.use('Agg')
        with patch.object(matplotlib,'use'):
            env=Sim2DEnv(PROFILE,1,True);env.show_memory=True;m=Map(env.scan_angle_min,env.scan_angle_increment)
            main.reset_episode(env,m,'u_wall',3)
            controller=FrozenPPOController(main.DEFAULT_LOW,PROFILE,'cpu')
            main.run_segment(HighLevelAgent(config(),PROFILE),env,space(),m,main.PPOExecutor(controller),FrontierKnowledge(PROFILE,space()).observe,0)
            env.viewer.figure.savefig('/tmp/frontier_ppo_viewer.png');env.viewer.close();env.refresh();env.close()


class InterfaceBoundaryTests(unittest.TestCase):
    def test_deterministic_action_equals_fused_mean_not_neural_only(self):
        a=HighLevelAgent(config(),PROFILE);s=known_state();k=knowledge(action=(1.,1.))
        tensors=state_tensors(s,'cpu');kt=knowledge_tensors(k,'cpu')
        with torch.no_grad():
            neural,_=a.actor(*tensors,kt['prior']);neural_action=radial_squash(neural.mean)[0]
        sample=a.select_action(s,k,25,True)
        expected=.5*neural_action+.5*torch.tensor(k['action'])
        np.testing.assert_allclose(sample['proposal'],expected.numpy(),atol=1e-5)
        self.assertGreater(np.linalg.norm(sample['proposal']-neural_action.numpy()),.1)
        self.assertEqual(sample['floor'],0.);self.assertAlmostEqual(float(sample['guidance'][0]),.5)

    def test_outside_and_lidar_unsafe_fail_without_execution(self):
        for reason in ('outside_map','lidar_unsafe'):
            env,m=open_env();a=HighLevelAgent(config(),PROFILE)
            if reason=='outside_map':env.position=np.array([5.5,0.])
            else:env.ranges[:]=.3
            sample=dict(proposal=np.array([1.,0.]),raw_action=np.array([.3,0.]),log_prob=0.,floor=.8,guidance=np.array([0.,.5,0.]))
            with patch.object(a,'select_action',return_value=sample),patch.object(main.PPOExecutor,'execute',side_effect=AssertionError('invalid motion')):
                transition,record=main.run_segment(a,env,space(),m,main.PPOExecutor(None),lambda s:empty_knowledge(),0)
            self.assertEqual(record['invalid_reason'],reason);self.assertEqual(transition['reward'],-101.)
            self.assertTrue(transition['terminated']);self.assertEqual(record['duration'],0.)

    def test_arrival_and_timeout_reward_per_high_decision(self):
        class Executor:
            name='ppo'
            def __init__(self,arrival):self.arrival=arrival
            def execute(self,env,subgoal,mapping,space,exact):
                if self.arrival:env.position=subgoal.copy()
                else:env.steps=env.timeout_steps
                env.state,env.info=env._observe(False)
                mapping.observe(env.ranges,env.position,env.yaw)
                return dict(duration=2.,equivalent_low_steps=10.,reason=env.info['outcome'])
        for arrival in (True,False):
            env,m=open_env();env.goal_xy=np.array([1.,0.]);env.subgoal_xy=env.goal_xy.copy()
            env.field=env.field.__class__(env.walls,env.position,env.goal_xy);env.state,env.info=env._observe(False)
            a=HighLevelAgent(config(),PROFILE)
            sample=dict(proposal=np.array([1.,0.]),raw_action=np.array([.3,0.]),log_prob=0.,floor=.8,guidance=np.array([0.,.5,0.]))
            with patch.object(a,'select_action',return_value=sample):
                t,r=main.run_segment(a,env,space(),m,Executor(arrival),lambda s:empty_knowledge(),0)
            self.assertEqual(r['r_step'],-1.);self.assertEqual(r['equivalent_low_steps'],10.)
            self.assertAlmostEqual(t['reward'],sum(r[k] for k in ('r_arrival','r_step','r_dist','r_collision','r_invalid')))
            self.assertEqual(t['terminated'],arrival);self.assertEqual(t['truncated'],not arrival)
            self.assertEqual(r['r_arrival'],100. if arrival else 0.)
            if not arrival:self.assertEqual(t['reward'],-1.)

    def test_fixed_floor_during_evaluation_and_training_state_is_unchanged(self):
        a=HighLevelAgent(config(eval_episodes=2),PROFILE);controller=FrozenPPOController(main.DEFAULT_LOW,PROFILE,'cpu')
        train,m=open_env();snapshot={k:copy.deepcopy(getattr(train,k)) for k in ('position','yaw','steps','state','ranges')}
        add_sample(a,known_state(),knowledge());buffer_size=a.buffer.size
        eval_env=Sim2DEnv(PROFILE,1);eval_env.show_memory=False;seen=[]
        observe=FrontierKnowledge(PROFILE,space()).observe
        original=a.select_action
        def select(*args,**kwargs):
            result=original(*args,**kwargs);seen.append((args[2],args[3],result['floor']));return result
        with patch.object(a,'select_action',side_effect=select),contextlib.redirect_stdout(io.StringIO()):
            main.evaluate(a,eval_env,space(),config(eval_episodes=2),main.PPOExecutor(controller),observe,5)
        self.assertGreaterEqual(len(seen),2)
        for n,deterministic,floor in seen:self.assertEqual(n,5);self.assertTrue(deterministic);self.assertAlmostEqual(floor,.4)
        self.assertEqual(a.buffer.size,buffer_size)
        for key,value in snapshot.items():np.testing.assert_array_equal(getattr(train,key),value)

    def test_exception_propagates_and_closes_both_environments(self):
        closed=[]
        original=Sim2DEnv.close
        def close(env):closed.append(env);return original(env)
        with tempfile.TemporaryDirectory() as d:
            args=['main.py','--device','cpu','--max-high-decisions','1','--horizon','2','--batch-size','2','--epochs','1',
                  '--eval-episodes','1','--timeout-steps','1','--output-dir',d]
            with patch.object(sys,'argv',args),patch.object(main,'run_segment',side_effect=RuntimeError('test interruption')),                 patch.object(Sim2DEnv,'close',new=close),self.assertRaisesRegex(RuntimeError,'test interruption'):
                main.main()
        self.assertEqual(len(closed),2);self.assertIsNot(closed[0],closed[1])


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.manual_seed(3);np.random.seed(3)
    unittest.main(verbosity=2)
