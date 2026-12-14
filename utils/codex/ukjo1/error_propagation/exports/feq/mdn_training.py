"""Mixture density network and the likelihood objective used to fit the teacher action."""

import math

import flax.linen as nn
import jax
import jax.numpy as jnp
from jax.scipy.special import log_ndtr, logsumexp, ndtr

from utils.codex.ukjo1.error_propagation.flow_iql_research import (
    mixture_guidance_losses_v1 as guidance,
    standalone_mixture_actor_v1 as portable,
)


# Source: flow_iql_research/mixture_onestep_actor_v1.py:16
class MixtureActor(nn.Module):
    hidden_dims: tuple
    action_dim: int
    components: int = 9
    standard_deviation_floor: float = .001

    @nn.compact
    def __call__(self,observations,latents,return_parameters=False):
        # Latents are used only after the one MLP has produced its parameters.
        x=observations
        dimensions=(*self.hidden_dims,self.components*(1+2*self.action_dim))
        for index,width in enumerate(dimensions):
            x=nn.Dense(width,kernel_init=nn.initializers.variance_scaling(1.,'fan_avg','uniform'))(x)
            if index<len(dimensions)-1:x=nn.gelu(x)
        k,d=self.components,self.action_dim
        logits=x[...,:k]
        means=x[...,k:k+k*d].reshape((*x.shape[:-1],k,d))
        scales=jax.nn.softplus(x[...,k+k*d:].reshape((*x.shape[:-1],k,d)))+self.standard_deviation_floor
        parameters=dict(logits=logits,means=means,scales=scales)
        if return_parameters:return parameters
        return sample_one(parameters,latents)


# Source: flow_iql_research/mixture_onestep_actor_v1.py:53
def log_probability(parameters,actions):
    """Mixed Lebesgue+endpoint measure on each coordinate of[-1,1]^D."""
    logits,means,scales=(parameters[k] for k in ('logits','means','scales'))
    z=(actions[...,None,:]-means)/scales
    density=-.5*z*z-jnp.log(scales)-.5*math.log(2*math.pi)
    lower=log_ndtr((-1-means)/scales)
    upper=log_ndtr((means-1)/scales)
    per_coordinate=jnp.where(actions[...,None,:]<=-1,lower,
                            jnp.where(actions[...,None,:]>=1,upper,density))
    component=jnp.sum(per_coordinate,axis=-1)
    return logsumexp(jax.nn.log_softmax(logits,axis=-1)+component,axis=-1)


# Source: flow_iql_research/mixture_onestep_actor_v1.py:39
def sample_one(parameters,latents):
    """D+1iidnormal latents: one uniform categorical draw and D normal draws."""
    logits,means,scales=(parameters[k] for k in ('logits','means','scales'))
    assert latents.shape[-1]==means.shape[-1]+1
    u=ndtr(latents[...,0])
    cdf=jnp.cumsum(jax.nn.softmax(logits,axis=-1),axis=-1)
    index=jnp.minimum(jnp.sum(u[...,None]>cdf,axis=-1),logits.shape[-1]-1)
    indices=jnp.broadcast_to(index[...,None,None],(*index.shape,1,means.shape[-1]))
    # Gather parameters first; only one Gaussian action is ever generated.
    location=jnp.take_along_axis(means,indices,axis=-2)[...,0,:]
    scale=jnp.take_along_axis(scales,indices,axis=-2)[...,0,:]
    return jnp.clip(location+scale*latents[...,1:],-1,1)


# The active recipe passes use_q=False and alpha=1.
# Source: flow_iql_research/mixture_guidance_losses_v1.py:20
def loss(parameters,target,observations,noises,critic,alpha,use_q):
    nll=-log_probability(parameters,target).mean()/target.shape[-1]
    weights=jax.nn.softmax(parameters['logits'],axis=-1)
    entropy=-jnp.sum(weights*jax.nn.log_softmax(parameters['logits'],axis=-1),axis=-1)
    info=dict(distill_objective=nll,distill_NLL_per_dimension=nll,
        weighted_mean_scale=jnp.mean(jnp.sum(weights[...,None]*parameters['scales'],axis=1)),
        component_entropy=entropy.mean(),effective_components=jnp.exp(entropy).mean())
    if use_q:
        actions=component_actions(parameters,noises)
        broadcast=jnp.broadcast_to(observations,(actions.shape[0],*observations.shape))
        q=critic(broadcast,actions=actions).mean(0)
        w=jnp.moveaxis(weights,1,0)
        expected_q=jnp.sum(w*q,axis=0)
        normalizer=jax.lax.stop_gradient(jnp.maximum(jnp.mean(jnp.sum(w*jnp.abs(q),axis=0)),1e-6))
        q_loss=-expected_q.mean()/normalizer
        target_q=critic(observations,actions=target).mean(0)
        info.update(actor_expected_Q=expected_q.mean(),teacher_action_Q=target_q.mean(),
            predicted_Q_regret=(target_q-expected_q).mean(),Q_normalizer=normalizer)
    else:q_loss=jnp.asarray(0.)
    total=alpha*nll+q_loss
    return total,dict(info,loss=total,Q_loss=q_loss)


# Source: flow_iql_research/mixture_guidance_losses_v1.py:14
def component_actions(parameters,noises):
    means,scales=parameters['means'],parameters['scales']
    assert means.ndim==3 and noises.shape==(means.shape[1],means.shape[0],means.shape[2])
    return jnp.clip(jnp.moveaxis(means,1,0)+jnp.moveaxis(scales,1,0)*noises,-1,1)


# The update calls this wrapper. Its raw sampled action is used for diagnostics.
# Source: flow_iql_research/mixture_onestep_deploy_core_v1.py:80
def actor_loss(state,observations,noises,target,proposal_heads,spec,params):
    p=state.actor(observations,jnp.zeros((*observations.shape[:-1],target.shape[-1]+1)),params=params,return_parameters=True)
    total,info=guidance.loss(p,target,observations,noises[:9,...,:target.shape[-1]],
        state.base.agent.network.select('critic'),spec['effective_alpha'],spec['objective']=='maximize')
    raw=portable.raw_action(p,noises[-1]);sample=jnp.clip(raw,-1,1)
    info.update(distill_MSE=jnp.mean((sample-target)**2),distill_MSE_is_training_objective=jnp.asarray(0.),
                raw_saturation_fraction=jnp.mean((jnp.abs(raw)>1).astype(jnp.float32)))
    return total,info


# Source: flow_iql_research/mixture_onestep_deploy_core_v1.py:45
def actor_metadata(cfg,observation_dim,action_dim):
    spec=cfg['onestep_specification'];width=int(cfg['actor_hidden_dims'][0])
    return dict(schema='single_actor_deployment_v1',architecture='clipped_diagonal_mixture_MLP',
        observation_dim=int(observation_dim),action_dim=int(action_dim),noise_dim=int(action_dim)+1,
        hidden_dims=[width]*4,layer_norm=False,input='mixture',components=spec['mixture_components'],std_floor=spec['std_floor'],
        output='sample_one_component_then_one_Gaussian_and_clip_to_minus1_plus1',
        requires_critic=False,requires_BC_flow=False,flow_integration_steps=0,
        generated_candidate_actions=0,actor_forward_passes=1,realized_action_samples=1)
