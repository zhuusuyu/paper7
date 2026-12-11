"""PPO-Clip over one spatial-attention / fuzzy / hypernetwork Gaussian policy."""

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
    """One neural Q branch and one optional gate; planning stays outside Torch."""
    def __init__(self,config,profile):
        import copy
        from util import FusedHighQNetwork,HighReplayBuffer
        self.config,self.profile=dict(config),dict(profile)
        self.device=torch.device(config['device'])
        self.velocity_limits=profile['v_max'],profile['w_max']
        self.online=FusedHighQNetwork(config).to(self.device)
        self.target=copy.deepcopy(self.online).requires_grad_(False).eval()
        self.optimizer=torch.optim.Adam(self.online.parameters(),lr=config['high_lr'])
        ratio=config['demo_replay_ratio'] if config['teacher_rollout']=='on' else 0.
        self.replay=HighReplayBuffer(config['replay_capacity'],ratio)
        self.updates=self.learn_rounds=self.target_syncs=0

    def guidance_factor(self,decisions):
        start,end=self.config['teacher_demo_decisions'],self.config['teacher_mixed_end']
        return 1. if decisions<start else max((end-decisions)/(end-start),0.)

    def teacher_probability(self,decisions):
        return self.guidance_factor(decisions) if self.config['teacher_rollout']=='on' else 0.

    def knowledge_coefficient(self,decisions):
        return self.config['lambda_initial']*self.guidance_factor(decisions) if self.config['teacher_ce']=='on' else 0.

    def needs_knowledge(self,decisions,deterministic=False,teacher_only=False):
        return (self.config['fusion_mode']!='none' or teacher_only or
                (not deterministic and (self.teacher_probability(decisions)>0. or self.knowledge_coefficient(decisions)>0.)))

    def epsilon(self,decisions):
        fraction=min(max(decisions-self.config['warmup'],0)/self.config['epsilon_decay_decisions'],1.)
        return self.config['epsilon_initial']+(self.config['epsilon_final']-self.config['epsilon_initial'])*fraction

    @torch.no_grad()
    def select_action(self,state,mask,decisions,deterministic=False,knowledge=None):
        from util import state_tensors,knowledge_tensors
        if knowledge is None:
            raise ValueError('select_action requires an explicit RouteKnowledge, including none mode')
        if not mask.any():
            raise ValueError('Cannot select an action from an empty safe Mask')
        masks=torch.as_tensor(mask,device=self.device)[None]
        output=self.online(*state_tensors(state,self.device,self.velocity_limits),masks,knowledge_tensors(knowledge,self.device))
        neural=int(output['q_neural'][0].masked_fill(~masks[0],-torch.inf).argmax().item())
        greedy=int(output['q_mix'][0].masked_fill(~masks[0],-torch.inf).argmax().item())
        epsilon=0. if deterministic else self.epsilon(decisions)
        action=greedy
        if not deterministic and np.random.random()<epsilon:
            action=int(np.random.choice(np.flatnonzero(mask)))
        qn,qm=output['q_neural'][0][masks[0]],output['q_mix'][0][masks[0]]
        reliable=mask & knowledge.route_valid
        knowledge_best=int(np.flatnonzero(reliable)[knowledge.scores[reliable].argmax()]) if reliable.any() else -1
        return action,dict(student_action=action,student_greedy=greedy,epsilon=epsilon,
                           neural_greedy=neural,knowledge_greedy=knowledge_best,fused_greedy=greedy,
                           alpha=float(output['alpha'][0,0]),knowledge_valid=knowledge.valid,
                           route_coverage=knowledge.coverage,score_spread=knowledge.score_spread,
                           knowledge_override=knowledge.valid and neural!=greedy,
                           q_neural_mean=float(qn.mean()),q_mix_mean=float(qm.mean()),
                           q_neural_std=float(qn.std(unbiased=False)),q_mix_std=float(qm.std(unbiased=False)))

    def update(self,coefficient):
        from util import teacher_cross_entropy
        b=self.replay.sample(self.config['batch_size'],self.device,self.velocity_limits)
        with torch.no_grad():
            targets=b['rewards'].clone()
            bootstrap=~b['terminated'] & b['next_masks'].any(-1)
            if bootstrap.any():
                states=tuple(x[bootstrap] for x in b['next_states'])
                masks=b['next_masks'][bootstrap]
                knowledge={key:value[bootstrap] for key,value in b['next_knowledge'].items()}
                actions=self.online(*states,masks,knowledge)['q_mix'].masked_fill(~masks,-torch.inf).argmax(-1,keepdim=True)
                discount=self.config['gamma']**(b['equivalent_low_steps'][bootstrap]/self.config['discount_reference_steps'])
                targets[bootstrap]+=discount*self.target(*states,masks,knowledge)['q_mix'].gather(1,actions).squeeze(1)
        output=self.online(*b['states'],b['masks'],b['knowledge'])
        td=F.smooth_l1_loss(output['q_mix'].gather(1,b['actions'].long()[:,None]).squeeze(1),targets)
        imitation=td.new_zeros(())
        if coefficient>0.:
            imitation=teacher_cross_entropy(output['q_neural'],b['masks'],b['teacher_actions'],b['teacher_valid'],
                                            self.config['teacher_temperature'],self.config['teacher_q_normalization']=='on')
        loss=td+coefficient*imitation
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        def norm(module):
            return sum((p.grad.detach().square().sum() for p in module.parameters() if p.grad is not None),td.new_zeros(())).sqrt().item()
        neural_grad,gate_grad=norm(self.online.neural),norm(self.online.fusion)
        torch.nn.utils.clip_grad_norm_(self.online.parameters(),self.config['max_grad_norm'])
        self.optimizer.step();self.updates+=1
        qn=output['q_neural'].detach()[b['masks']];qm=output['q_mix'].detach()[b['masks']]
        alpha=output['alpha'].detach()
        return dict(td=td.item(),teacher=imitation.item(),weighted_teacher=(coefficient*imitation).item(),total=loss.item(),
                    alpha_mean=alpha.mean().item(),alpha_std=alpha.std(unbiased=False).item(),alpha_min=alpha.min().item(),alpha_max=alpha.max().item(),
                    q_neural_abs_max=qn.abs().max().item(),q_mix_abs_max=qm.abs().max().item(),
                    target_abs_max=targets.abs().max().item(),neural_grad_norm=neural_grad,gate_grad_norm=gate_grad,
                    q_over_10000=float((qn.abs().max()>10000)|(qm.abs().max()>10000)),
                    finite=float(torch.isfinite(qn).all() & torch.isfinite(qm).all() & torch.isfinite(targets).all()))

    def learn(self,decisions):
        coefficient=self.knowledge_coefficient(decisions)
        rows=[self.update(coefficient) for _ in range(self.config['updates_per_decision'])]
        self.learn_rounds+=1
        if self.learn_rounds%self.config['target_sync_decisions']==0:
            self.target.load_state_dict(self.online.state_dict());self.target_syncs+=1
        return {key:float(np.mean([row[key] for row in rows])) for key in rows[0]}

    def initialize_from_v3(self,path):
        from util import HIGH_SPEC
        saved=torch.load(path,map_location='cpu',weights_only=False)
        if (saved.get('algorithm')!='FRONTIER_DDQN' or saved['version']!=3 or saved['input_spec']!=HIGH_SPEC
                or saved['robot_profile']!=self.profile):
            raise ValueError('Initialization requires compatible FRONTIER_DDQN v3')
        self.online.neural.load_state_dict(saved['online'])
        self.target.load_state_dict(self.online.state_dict())
        print('init-high-from-v3: loaded neural weights from {}; gate, optimizer, Replay and counters are new'.format(path),flush=True)

    def save(self,path,counters):
        from util import HIGH_SPEC,OnlineOccupancyMap
        torch.save(dict(algorithm='FRONTIER_FUSED_DDQN',version=4,input_spec=HIGH_SPEC,map_config=OnlineOccupancyMap.config,
                        online=self.online.state_dict(),target=self.target.state_dict(),optimizer=self.optimizer.state_dict(),
                        replay=self.replay.state_dict(),config=self.config,counters=counters,updates=self.updates,
                        learn_rounds=self.learn_rounds,target_syncs=self.target_syncs,robot_profile=self.profile,
                        numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if self.device.type=='cuda' else []),path)

    def restore(self,saved,load_replay=True):
        self.online.load_state_dict(saved['online']);self.target.load_state_dict(saved['target'])
        self.optimizer.load_state_dict(saved['optimizer'])
        if load_replay:self.replay.load_state_dict(saved['replay'])
        self.updates,self.learn_rounds,self.target_syncs=saved['updates'],saved['learn_rounds'],saved['target_syncs']
        np.random.set_state(saved['numpy_rng']);torch.set_rng_state(saved['torch_rng'].cpu())
        if self.device.type=='cuda' and saved['cuda_rng']:
            torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
