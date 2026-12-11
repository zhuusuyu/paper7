"""Frozen low PPO-Attention and a continuous high-level TD3 agent."""

import numpy as np
import torch
from torch.distributions import Normal
from torch.nn import functional as F

from util import Actor, Critic, FuzzyKnowledge, HyperFusion, compute_gae


class PPOAgent:
    def __init__(self, config, state_dim=364):
        self.config = dict(config)
        self.device = torch.device(config["device"])
        self.actor = Actor(config["net_width"], config["v_max"], config["w_max"],
                           config["scan_angle_min"], config["scan_angle_increment"],
                           config["attention_prior_scale"]).to(self.device)
        self.fuzzy = FuzzyKnowledge(config["scan_angle_min"], config["scan_angle_increment"],
                                    config["v_max"], config["w_max"]).to(self.device)
        self.fusion = HyperFusion(config["v_max"], config["w_max"]).to(self.device)
        self.critic = Critic(state_dim, config["net_width"]).to(self.device)
        self.actor_parameters = tuple(self.actor.parameters()) + tuple(self.fuzzy.parameters()) + tuple(self.fusion.parameters())
        self.actor_optimizer = torch.optim.Adam(self.actor_parameters, lr=config["actor_lr"])
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config["critic_lr"])

    def guidance_floor(self, total_steps):
        return self.config["guidance_floor_initial"] * max(1. - total_steps / self.config["guidance_floor_steps"], 0.)

    def policy_distribution(self, states, floors):
        knowledge = self.fuzzy(states)
        neural, attention = self.actor(states, knowledge["attention_prior"])
        neural_action = self.actor.to_action(neural.mean)
        mean_action, alpha = self.fusion(states, neural_action, knowledge, floors)
        normalized = (mean_action - self.actor.action_bias) / self.actor.action_scale
        hybrid_mean = torch.atanh(normalized.clamp(-1. + 1e-6, 1. - 1e-6))
        mean = torch.where(alpha > 0, hybrid_mean, neural.mean)
        imitation = (alpha.detach() * ((neural_action - knowledge["action"].detach())
                                       / self.fuzzy.action_limits).square()).mean(dim=-1)
        diagnostics = torch.cat((alpha, knowledge["confidence"][:, None]), dim=-1)
        return Normal(mean, neural.stddev), imitation, diagnostics, attention

    @torch.no_grad()
    def select_action(self, state, total_steps, deterministic=False):
        states = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        floor = self.guidance_floor(total_steps)
        distribution, _, diagnostics, _ = self.policy_distribution(states, states.new_full((1,), floor))
        raw_action = distribution.mean if deterministic else distribution.sample()
        action = self.actor.to_action(raw_action)
        log_prob = self.actor.log_prob(distribution, raw_action)
        return (action[0].cpu().numpy(), raw_action[0].cpu().numpy(), log_prob.item(),
                floor, diagnostics[0].cpu().numpy())

    def update(self, buffer):
        batch = buffer.tensors(self.device)
        with torch.no_grad():
            advantages, targets = compute_gae(
                batch["rewards"], self.critic(batch["states"]), self.critic(batch["next_states"]),
                batch["terminated"], batch["truncated"], self.config["gamma"], self.config["gae_lambda"],
            )
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        losses = []
        for _ in range(self.config["epochs"]):
            order = torch.randperm(buffer.size, device=self.device)
            for indices in order.split(self.config["batch_size"]):
                states = batch["states"][indices]
                distribution, imitation, _, _ = self.policy_distribution(states, batch["floors"][indices])
                log_probs = self.actor.log_prob(distribution, batch["raw_actions"][indices])
                ratio = (log_probs - batch["log_probs"][indices]).exp()
                clipped = ratio.clamp(1. - self.config["clip_ratio"], 1. + self.config["clip_ratio"])
                ppo_loss = -torch.minimum(ratio * advantages[indices], clipped * advantages[indices]).mean()
                imitation_loss = self.config["imitation_coef"] * imitation.mean()
                actor_loss = ppo_loss + imitation_loss
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor_parameters, self.config["max_grad_norm"])
                self.actor_optimizer.step()

                critic_loss = F.mse_loss(self.critic(states), targets[indices])
                self.critic_optimizer.zero_grad(set_to_none=True)
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.config["max_grad_norm"])
                self.critic_optimizer.step()
                losses.append((ppo_loss.item(), imitation_loss.item(), actor_loss.item()))

        average = np.mean(losses, axis=0)
        guidance = batch["guidance"].mean(dim=0).cpu().tolist()
        result = {"loss": dict(zip(("ppo", "imitation", "total"), map(float, average))),
                  "guidance": dict(linear=guidance[0], angular=guidance[1], confidence=guidance[2],
                                   floor=batch["floors"].mean().item())}
        buffer.clear()
        return result

    def save(self, path, episode, total_steps, updates, recent_outcomes):
        torch.save({
            "algorithm": "PPO_ATTENTION", "version": 1, "observation_shape": (364,),
            "actor": self.actor.state_dict(), "fuzzy": self.fuzzy.state_dict(),
            "fusion": self.fusion.state_dict(), "critic": self.critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "config": self.config, "episode": episode, "total_steps": total_steps, "updates": updates,
            "recent_outcomes": list(recent_outcomes),
        }, path)

    def load(self, path, training=False):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if (checkpoint.get("algorithm") != "PPO_ATTENTION" or checkpoint["version"] != 1
                or checkpoint["observation_shape"] != (364,)):
            raise ValueError("A complete PPO_ATTENTION version-1 checkpoint is required; no PPO/KGPPO migration")
        for key in ("net_width", "v_max", "w_max", "scan_angle_min", "scan_angle_increment",
                    "guidance_floor_initial", "guidance_floor_steps", "imitation_coef", "attention_prior_scale"):
            if checkpoint["config"][key] != self.config[key]:
                raise ValueError("Checkpoint {} differs from the current configuration".format(key))
        self.actor.load_state_dict(checkpoint["actor"])
        self.fuzzy.load_state_dict(checkpoint["fuzzy"])
        self.fusion.load_state_dict(checkpoint["fusion"])
        self.critic.load_state_dict(checkpoint["critic"])
        if training:
            self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
            self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
            for group in self.actor_optimizer.param_groups:
                group["lr"] = self.config["actor_lr"]
            for group in self.critic_optimizer.param_groups:
                group["lr"] = self.config["critic_lr"]
        return {key: checkpoint[key] for key in ("episode", "total_steps", "updates", "recent_outcomes")}


class FrozenPPOController:
    """Load only when a PPO executor is explicitly requested."""
    def __init__(self,path,profile,device):
        saved = torch.load(path,map_location='cpu',weights_only=False)
        if (saved.get('algorithm') != 'PPO_ATTENTION' or saved['version'] != 1
                or saved['observation_shape'] != (364,)):
            raise ValueError('Requires a complete PPO_ATTENTION v1 low checkpoint')
        for key in ('v_max','w_max','action_duration','scan_angle_min','scan_angle_increment'):
            if saved['config'][key] != profile[key]:
                raise ValueError('Low policy differs from robot profile: '+key)
        self.agent = PPOAgent(dict(saved['config'],device=device))
        self.total_steps = saved['total_steps']
        for name in ('actor','critic','fuzzy','fusion'):
            module = getattr(self.agent,name)
            module.load_state_dict(saved[name])
            module.requires_grad_(False).eval()

    def action(self,state):
        return self.agent.select_action(state,self.total_steps,deterministic=True)[0]



class HighLevelAgent:
    """TD3 evaluates proposals; LiDAR safety shortening belongs to the environment."""
    def __init__(self,config,profile):
        import copy
        from util import HighActor,TwinCritic,HighReplayBuffer
        self.config,self.profile=dict(config),dict(profile)
        self.device=torch.device(config['device'])
        self.actor=HighActor().to(self.device);self.critic=TwinCritic().to(self.device)
        self.actor_target=copy.deepcopy(self.actor).requires_grad_(False).eval()
        self.critic_target=copy.deepcopy(self.critic).requires_grad_(False).eval()
        self.actor_optimizer=torch.optim.Adam(self.actor.parameters(),lr=config['high_actor_lr'])
        self.critic_optimizer=torch.optim.Adam(self.critic.parameters(),lr=config['high_critic_lr'])
        self.replay=HighReplayBuffer(config['replay_capacity'],config['demo_replay_ratio'] if config['guidance']=='on' else 0.)
        self.updates=self.actor_updates=self.imitation_updates=0
        self.stage='imitation' if config['guidance']=='on' and config['teacher_demo_decisions']>0 else 'ppo'
        self.teacher_baseline=None

    def guidance_factor(self,decisions):
        if self.config['guidance']=='off':return 0.
        start=self.config['teacher_demo_decisions']
        return max(1.-max(decisions-start,0)/self.config['guidance_decay_decisions'],0.)

    def imitation_coefficient(self,decisions):
        if self.config['guidance']=='off':return 0.
        return self.config['imitation_final']+(self.config['imitation_initial']-self.config['imitation_final'])*self.guidance_factor(decisions)

    def phase(self,decisions):
        if self.config['guidance']=='on' and decisions<self.config['teacher_demo_decisions']:return 'imitation'
        if self.guidance_factor(decisions)>0.:return 'fade'
        return 'regularized_rl' if self.imitation_coefficient(decisions)>0. else 'rl'

    def begin_ppo_training(self):
        self.replay.clear()
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.stage='ppo'

    def demo_sample_fraction(self,decisions):
        if not self.replay.demo_capacity:return 0.
        final=self.config['demo_replay_ratio']
        return final+(self.config['demo_sample_initial']-final)*self.guidance_factor(decisions)

    @torch.no_grad()
    def select_action(self,state,deterministic=False):
        from util import state_tensors,action_from_parameters,perturb_action
        tensors=state_tensors(state,self.device)
        proposal=action_from_parameters(self.actor(*tensors),tensors[2])
        if not deterministic:
            noise=torch.randn((len(proposal),2),device=self.device)*self.config['exploration_noise']
            proposal=perturb_action(proposal,tensors[2],noise)
        return proposal[0].cpu().numpy()

    def actor_objective(self,batch,factor):
        from util import action_from_parameters
        proposal=action_from_parameters(self.actor(*batch['states']),batch['states'][2])
        reinforcement=proposal.new_zeros(());raw_reinforcement=proposal.new_zeros(());scale=proposal.new_ones(())
        if factor<1.:
            q=self.critic.q1(*batch['states'],proposal)
            scale=q.detach().abs().mean().clamp_min(1.)
            raw_reinforcement=-q.mean();reinforcement=raw_reinforcement/scale
        imitation=proposal.new_zeros(());error=proposal.new_zeros(())
        coefficient=0. if self.config['guidance']=='off' else self.config['imitation_final']+(self.config['imitation_initial']-self.config['imitation_final'])*factor
        valid=batch['teacher_valid']
        if coefficient>0. and valid.any():
            predicted,teacher=proposal[valid],batch['teacher_actions'][valid]
            radial=(predicted.norm(dim=-1)-teacher.norm(dim=-1)).square()
            cosine=(F.normalize(predicted,dim=-1,eps=1e-6)*F.normalize(teacher,dim=-1,eps=1e-6)).sum(-1).clamp(-1.,1.)
            imitation=(radial+1.-cosine).mean()
            error=(predicted-teacher).detach().norm(dim=-1).mean()*3.5
        weighted_rl=(1.-factor)*reinforcement
        weighted_imitation=coefficient*imitation
        result=dict(loss=weighted_rl+weighted_imitation,actor_rl=reinforcement,actor_rl_raw=raw_reinforcement,
                    q_scale=scale,imitation=imitation,weighted_rl=weighted_rl,weighted_imitation=weighted_imitation)
        if coefficient>0. and valid.any():
            result.update(teacher_error_m=error,teacher_radius_error_m=radial.detach().sqrt().mean()*3.5,
                          teacher_angle_error_deg=cosine.detach().acos().mean()*180./np.pi)
        return result

    def update(self,decisions):
        from util import action_from_parameters,perturb_action
        factor=self.guidance_factor(decisions);fraction=self.demo_sample_fraction(decisions)
        coefficient=self.imitation_coefficient(decisions)
        b=self.replay.sample(self.config['batch_size'],self.device,demo_fraction=fraction)
        result=dict(actor_updated=0.,rl_weight=1.-factor,imitation_weight=coefficient,
                    requested_demo_fraction=fraction,batch_demo_fraction=b['behavior_source'].float().mean().item(),
                    batch_teacher_valid_fraction=b['teacher_valid'].float().mean().item(),actor_skipped_no_labels=0.)
        if self.stage=='ppo':
            with torch.no_grad():
                targets=b['rewards'].clone();bootstrap=~b['terminated']
                if bootstrap.any():
                    states=tuple(x[bootstrap] for x in b['next_states'])
                    noise=(torch.randn((int(bootstrap.sum()),2),device=self.device)*self.config['policy_noise']).clamp(
                        -self.config['noise_clip'],self.config['noise_clip'])
                    proposal=action_from_parameters(self.actor_target(*states),states[2])
                    proposal=perturb_action(proposal,states[2],noise)
                    q1,q2=self.critic_target(*states,proposal)
                    discount=self.config['gamma']**(b['equivalent_low_steps'][bootstrap]/self.config['discount_reference_steps'])
                    targets[bootstrap]+=discount*torch.minimum(q1,q2)
            q1,q2=self.critic(*b['states'],b['proposals'])
            loss1,loss2=F.smooth_l1_loss(q1,targets,beta=1.),F.smooth_l1_loss(q2,targets,beta=1.)
            self.critic_optimizer.zero_grad(set_to_none=True)
            (loss1+loss2).backward()
            critic_grad=torch.nn.utils.clip_grad_norm_(self.critic.parameters(),self.config['max_grad_norm'])
            self.critic_optimizer.step();self.updates+=1
            result.update(critic1_loss=loss1.item(),critic2_loss=loss2.item(),critic_grad_norm=float(critic_grad),
                          q1_mean=q1.detach().mean().item(),q2_mean=q2.detach().mean().item(),
                          q_abs_max=torch.maximum(q1.detach().abs().max(),q2.detach().abs().max()).item(),
                          target_abs_max=targets.abs().max().item(),
                          finite=float(torch.isfinite(q1).all() & torch.isfinite(q2).all() & torch.isfinite(targets).all()))
            if b['terminated'].any():
                result['terminal_q_mae']=(q1.detach()[b['terminated']]-b['rewards'][b['terminated']]).abs().mean().item()
            invalid=b['terminated'] & ~b['action_valid']
            if invalid.any():result['invalid_positive_q_fraction']=(q1.detach()[invalid]>0.).float().mean().item()
            update_actor=self.updates%self.config['policy_delay']==0
        else:
            update_actor=((decisions+1)%self.config['policy_delay']==0
                          or decisions+1==self.config['teacher_demo_decisions'])
        if update_actor:
            if factor<1. or (coefficient>0. and b['teacher_valid'].any()):
                self.critic.requires_grad_(False)
                self.actor_optimizer.zero_grad(set_to_none=True)
                objective=self.actor_objective(b,factor)
                objective['loss'].backward()
                actor_grad=torch.nn.utils.clip_grad_norm_(self.actor.parameters(),self.config['max_grad_norm'])
                self.actor_optimizer.step();self.actor_updates+=1
                self.critic.requires_grad_(True)
                if self.stage=='imitation':self.imitation_updates+=1
                result.update({('actor_loss' if key=='loss' else key):value.item() for key,value in objective.items()})
                result.update(actor_updated=1.,actor_grad_norm=float(actor_grad))
                actor_finite=float(torch.isfinite(objective['loss']))
                if self.stage=='imitation':result['finite']=actor_finite
                else:result['finite']*=actor_finite
            else:
                result['actor_skipped_no_labels']=1.
            if self.stage=='ppo':
                with torch.no_grad():
                    for source,target in ((self.actor,self.actor_target),(self.critic,self.critic_target)):
                        for value,average in zip(source.parameters(),target.parameters()):
                            average.lerp_(value,self.config['tau'])
        return result

    def save(self,path,counters):
        from util import HIGH_SPEC,OnlineOccupancyMap
        torch.save(dict(algorithm='FRONTIER_TD3',version=5,input_spec=HIGH_SPEC,map_config=OnlineOccupancyMap.config,
                        actor=self.actor.state_dict(),critic=self.critic.state_dict(),actor_target=self.actor_target.state_dict(),
                        critic_target=self.critic_target.state_dict(),actor_optimizer=self.actor_optimizer.state_dict(),
                        critic_optimizer=self.critic_optimizer.state_dict(),replay=self.replay.state_dict(),config=self.config,
                        counters=counters,updates=self.updates,actor_updates=self.actor_updates,imitation_updates=self.imitation_updates,
                        stage=self.stage,robot_profile=self.profile,
                        teacher_baseline=self.teacher_baseline,phase=self.phase(counters['high_decisions']),
                        numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if self.device.type=='cuda' else []),path)

    def restore(self,saved):
        import copy
        for name in ('actor','critic','actor_target','critic_target'):getattr(self,name).load_state_dict(saved[name])
        self.actor_optimizer.load_state_dict(saved['actor_optimizer']);self.critic_optimizer.load_state_dict(saved['critic_optimizer'])
        self.replay.load_state_dict(saved['replay']);self.updates,self.actor_updates=saved['updates'],saved['actor_updates']
        self.imitation_updates=saved['imitation_updates'];self.stage=saved['stage']
        self.teacher_baseline=copy.deepcopy(saved['teacher_baseline'])
        np.random.set_state(saved['numpy_rng']);torch.set_rng_state(saved['torch_rng'].cpu())
        if self.device.type=='cuda' and saved['cuda_rng']:torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
