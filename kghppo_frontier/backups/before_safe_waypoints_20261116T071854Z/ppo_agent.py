"""Frozen low PPO-Attention and Frontier-fused high-level PPO."""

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
    """One Frontier-fused Gaussian policy, trained on-policy with PPO-Clip."""
    def __init__(self,config,profile):
        from util import HighActor,HighValue,HighHyperFusion,HighRolloutBuffer
        self.config=dict(config);self.profile=dict(profile);self.device=torch.device(config['device'])
        self.actor=HighActor(profile['scan_angle_min'],profile['scan_angle_increment'],
                             config['attention_prior_scale'],config['initial_log_std']).to(self.device)
        self.fusion=HighHyperFusion().to(self.device);self.value=HighValue().to(self.device)
        self.actor_parameters=tuple(self.actor.parameters())+tuple(self.fusion.parameters())
        self.actor_optimizer=torch.optim.Adam(self.actor_parameters,lr=config['actor_lr'])
        self.value_optimizer=torch.optim.Adam(self.value.parameters(),lr=config['critic_lr'])
        self.buffer=HighRolloutBuffer(config['horizon']);self.updates=0

    def guidance_floor(self,decisions):
        if self.config['guidance']=='off':return 0.
        return self.config['guidance_floor_initial']*max(1.-decisions/self.config['guidance_floor_steps'],0.)

    def policy_distribution(self,states,knowledge,floors):
        from util import radial_squash,radial_inverse
        neural,attention=self.actor(*states,knowledge['prior'])
        neural_action=radial_squash(neural.mean)
        mixed,alpha,preference=self.fusion(states[2],neural_action,knowledge,floors)
        mean=torch.where(alpha[:,None]>0.,radial_inverse(mixed),neural.mean)
        imitation=alpha.detach()*((neural_action-knowledge['action'].detach())/3.5).square().mean(-1)
        diagnostics=torch.stack((alpha,preference,knowledge['available'].float()),-1)
        return Normal(mean,neural.stddev),imitation,diagnostics,attention

    @torch.no_grad()
    def select_action(self,state,knowledge,decisions,deterministic=False):
        from util import state_tensors,knowledge_tensors,radial_squash,radial_log_prob
        tensors=state_tensors(state,self.device);k=knowledge_tensors(knowledge,self.device)
        floor=self.guidance_floor(decisions)
        distribution,_,diagnostics,_=self.policy_distribution(tensors,k,tensors[0].new_tensor([floor]))
        raw=distribution.mean if deterministic else distribution.sample()
        return dict(proposal=radial_squash(raw)[0].cpu().numpy(),raw_action=raw[0].cpu().numpy(),
                    log_prob=radial_log_prob(distribution,raw).item(),floor=floor,guidance=diagnostics[0].cpu().numpy())

    def update(self):
        from util import radial_log_prob
        b=self.buffer.tensors(self.device)
        with torch.no_grad():
            advantages,targets=compute_gae(b['rewards'],self.value(*b['states']),self.value(*b['next_states']),
                                          b['terminated'],b['truncated'],self.config['gamma'],self.config['gae_lambda'])
            advantages=(advantages-advantages.mean())/(advantages.std(unbiased=False)+1e-8)
        losses=[]
        for _ in range(self.config['epochs']):
            for indices in torch.randperm(self.buffer.size,device=self.device).split(self.config['batch_size']):
                states=tuple(x[indices] for x in b['states']);knowledge={k:v[indices] for k,v in b['knowledge'].items()}
                distribution,imitation,_,_=self.policy_distribution(states,knowledge,b['floors'][indices])
                log_prob=radial_log_prob(distribution,b['raw_actions'][indices])
                ratio=(log_prob-b['log_probs'][indices]).exp()
                clipped=ratio.clamp(1.-self.config['clip_ratio'],1.+self.config['clip_ratio'])
                ppo=-torch.minimum(ratio*advantages[indices],clipped*advantages[indices]).mean()
                il=self.config['imitation_coef']*imitation.mean();actor_loss=ppo+il
                self.actor_optimizer.zero_grad(set_to_none=True);actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor_parameters,self.config['max_grad_norm']);self.actor_optimizer.step()
                value_loss=F.mse_loss(self.value(*states),targets[indices])
                self.value_optimizer.zero_grad(set_to_none=True);value_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.value.parameters(),self.config['max_grad_norm']);self.value_optimizer.step()
                losses.append((ppo.item(),il.item(),actor_loss.item(),value_loss.item()))
        guidance=b['guidance'].mean(0).cpu().tolist();self.updates+=1
        result=dict(loss=dict(zip(('ppo','imitation','actor','value'),map(float,np.mean(losses,axis=0)))),
                    guidance=dict(alpha=guidance[0],preference=guidance[1],available=guidance[2],floor=b['floors'].mean().item()))
        self.buffer.clear()
        return result

    def save(self,path,counters):
        from util import HIGH_SPEC,OnlineOccupancyMap
        torch.save(dict(algorithm='FRONTIER_PPO_ATTENTION',version=1,input_spec=HIGH_SPEC,map_config=OnlineOccupancyMap.config,
                        actor=self.actor.state_dict(),fusion=self.fusion.state_dict(),value=self.value.state_dict(),
                        actor_optimizer=self.actor_optimizer.state_dict(),value_optimizer=self.value_optimizer.state_dict(),
                        config=self.config,robot_profile=self.profile,counters=counters,updates=self.updates,
                        numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if self.device.type=='cuda' else []),path)

    def restore(self,saved):
        self.buffer.clear()
        for name in ('actor','fusion','value'):getattr(self,name).load_state_dict(saved[name])
        self.actor_optimizer.load_state_dict(saved['actor_optimizer']);self.value_optimizer.load_state_dict(saved['value_optimizer'])
        self.updates=saved['updates']
        np.random.set_state(saved['numpy_rng']);torch.set_rng_state(saved['torch_rng'].cpu())
        if self.device.type=='cuda' and saved['cuda_rng']:torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
