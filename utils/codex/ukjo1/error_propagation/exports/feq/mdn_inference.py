"""The deployed MDN policy used by FEQ evaluations."""

import jax
import jax.numpy as jnp
from jax.scipy.special import ndtr

from utils.codex.ukjo1.error_propagation.flow_iql_research import lazy_mixture_location_actor_v1 as location


# Source: flow_iql_research/lazy_mixture_location_actor_v1.py:17
DECODERS=('sampled_component_location','highest_weight_location')


# Source: flow_iql_research/lazy_mixture_location_actor_v1.py:20
def decode(params,observations,key,metadata,decoder):
    assert decoder in DECODERS and metadata['layer_norm']is False
    x=observations
    for index in range(len(metadata['hidden_dims'])):
        layer=params[f'Dense_{index}'];x=jax.nn.gelu(jnp.dot(x,layer['kernel'])+layer['bias'])
    output=params[f"Dense_{len(metadata['hidden_dims'])}"];k=metadata['components'];d=metadata['action_dim']
    logits=jnp.dot(x,output['kernel'][:,:k])+output['bias'][:k]
    if decoder=='highest_weight_location':component=jnp.argmax(logits,axis=-1)
    else:
        ak,_=jax.random.split(key)
        epsilon=jax.random.normal(ak,(*observations.shape[:-1],metadata['noise_dim']))
        cdf=jnp.cumsum(jax.nn.softmax(logits,-1),-1)
        component=jnp.minimum(jnp.sum(ndtr(epsilon[...,0,None])>cdf,axis=-1),k-1)
    columns=k+component[...,None]*d+jnp.arange(d)
    chosen_kernel=jnp.moveaxis(jnp.take(output['kernel'],columns,axis=1),0,-2)
    chosen_bias=jnp.take(output['bias'],columns)
    return jnp.clip(jnp.einsum('...h,...hd->...d',x,chosen_kernel)+chosen_bias,-1,1)


# Source: flow_iql_research/lazy_mixture_location_actor_v1.py:39
def make_policy(metadata,decoder,backend='cpu'):
    assert metadata['architecture']=='clipped_diagonal_mixture_MLP'
    assert metadata['flow_integration_steps']==metadata['generated_candidate_actions']==0
    assert not metadata['requires_critic']and not metadata['requires_BC_flow']
    return jax.jit(lambda p,x,key:decode(p,x,key,metadata,decoder),backend=backend)


# This wrapper selects the decoder used by the current FEQ recipe.
# Source: flow_iql_research/target_ablation_core_v1.py:74
def make_actor_policy(metadata, backend='cpu'):
    return location.make_policy(metadata, 'sampled_component_location', backend)
