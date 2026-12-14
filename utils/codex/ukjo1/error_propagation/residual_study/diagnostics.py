"""Independent reference, score and finite-bank diagnostics on fixed validation states."""
import argparse
import json
import time

from .common import ART, DATA, GAMMA, PARENT, TASKS, archive, atomic, sha, split, template
from ..flow_iql_research import feq_learned_v_target_core_v1 as core
import jax
import jax.numpy as jnp
import numpy as np

TAU = .9
BANK_SIZE = (4096, 4096, 2048, 9 * 128)


def root(values):
    """Solve the unnormalized expectile score in float64 along the last axis."""
    x = np.asarray(values, np.float64)
    lo, hi = x.min(-1), x.max(-1)
    for _ in range(40):
        mid = (lo + hi) / 2
        u = x - mid[..., None]
        above = np.mean(np.where(u >= 0, TAU, 1 - TAU) * u, axis=-1) > 0
        lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
    return (lo + hi) / 2


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


class Probe:
    def __init__(self, task, seed, state):
        self.task, self.seed = task, seed
        self.net = state.base.agent.network
        agent = state.base.agent
        self.data = split(task, "validation")
        data_cfg = json.loads((PARENT/'runs'/f'A_{task}_s{seed}'/'dataset.json').read_text())
        self.bounds = (data_cfg['return_lower'],data_cfg['return_upper'])
        assert agent.config['discount'] == GAMMA and agent.config['expectile'] == TAU
        with np.load(DATA / task / "indices.npz") as ix:
            self.indices, self.di, self.strata = ix["next_indices"], ix["data_indices"], ix["strata"]
        self.obs = self.data["next_observations"][self.indices]
        assert np.all(self.data["masks"][self.indices] == 1)
        self.master = jax.random.PRNGKey(778391 + list(TASKS).index(task) * 10007 + seed * 113)
        def flow(p, obs, key, n):
            a = agent.replace(network=self.net.replace(params={"modules_actor_flow":p}))
            expanded, noise = core.lean.bank(a, obs, key, n)
            return core.lean.flow(a, expanded, noise, 10)
        self.flow = jax.jit(flow, static_argnums=(3,))
        def q_fn(p, obs, acts, head):
            obs = jnp.broadcast_to(obs, (*acts.shape[:-1],obs.shape[-1]))
            heads = self.net.select(head)(obs, actions=acts, params={"modules_"+head:p})
            return heads.min(0) if head == "critic" or agent.config["backup_Q_aggregation"] == "min" else heads.mean(0)
        self.q = jax.jit(q_fn, static_argnums=(3,))
        self.v = jax.jit(lambda p, o: self.net.select("value")(o, params={"modules_value":p}))
        self.fixed_actions = None

    def anchor(self, flow_params):
        self.fixed_actions = self.flow(flow_params, self.obs, jax.random.fold_in(self.master, 991), 9)

    def banks(self, p, cache=None):
        # Cache generated actions only for the fixed 800K A flow reused by all branches.
        all_banks = []
        for kind, n in enumerate(BANK_SIZE):
            path = ART / "fixed_actions" / f"{self.task}_s{self.seed}" / f"{kind}.npy"
            source = np.load(path, mmap_mode="r") if cache and path.exists() else None
            sink = None
            if cache and source is None:
                path.parent.mkdir(parents=True,exist_ok=True)
                temp = path.with_suffix(".working.npy")
                sink = np.lib.format.open_memmap(temp,mode="w+",dtype=np.float32,
                        shape=(n,len(self.obs),self.fixed_actions.shape[-1]))
            vals = np.empty((n, len(self.obs)),np.float32)
            for j in range(0, len(self.obs), 32):
                ob = self.obs[j:j+32]
                for k in range(0,n,128):
                    end = min(k+128,n)
                    if source is None:
                        key = jax.random.fold_in(jax.random.fold_in(jax.random.fold_in(self.master,kind), j),k)
                        actions = self.flow(p["modules_actor_flow"],ob,key,end-k)
                        if sink is not None:
                            sink[k:end,j:j+len(ob)] = np.asarray(actions)
                    else:
                        actions = source[k:end,j:j+len(ob)]
                    vals[k:end,j:j+len(ob)] = np.asarray(self.q(p["modules_target_critic"],ob,actions,"target_critic"))
            if sink is not None:
                sink.flush()
                del sink
                temp.replace(path)
            all_banks.append(vals.T.astype(np.float64))
        return all_banks

    def measure(self, p, directory, *, direct=False, cache=False, meta=None):
        before = time.monotonic()
        primary, check, independent, small = self.banks(p,cache)
        ref, ref_check = root(primary), root(check)
        small_roots = root(small.reshape(len(self.obs),-1,9))
        pred = np.asarray(self.v(p["modules_value"],self.obs),np.float64)
        kappa = np.mean(np.where(independent-ref[:,None] >= 0,TAU,1-TAU),axis=1)
        score_diff = independent-pred[:,None]
        zeta = -np.mean(np.where(score_diff>=0,TAU,1-TAU)*score_diff,axis=1)
        small_err = small_roots - ref[:,None]
        ranking = np.asarray(self.q(p["modules_critic"],self.obs,self.fixed_actions,"critic")).T
        sorted_q = np.sort(ranking,axis=1)
        a = dict(indices=self.indices,reference=ref,reference_check=ref_check,kappa=kappa,
                 small_bias=small_err.mean(1),small_var=small_roots.var(1),small_MSE=(small_err**2).mean(1),
                 rank_scores=ranking,action_gap=sorted_q[:,-1]-sorted_q[:,-2])
        r = self.data["rewards"][self.indices]
        # Expected pre/post projection target for the same validation transitions.
        continuation = small_roots if direct else pred[:,None]
        raw_y = r[:,None] + GAMMA * continuation
        clipped = np.clip(raw_y,*self.bounds)
        a.update(raw_target=raw_y.mean(1),clipped_target=clipped.mean(1))
        row = dict(reference_check_rms=rms(ref-ref_check),kappa_mean=float(kappa.mean()),
                   kappa_p10=float(np.quantile(kappa,.1)),small_bias_mean=float(small_err.mean()),
                   small_bias_rms=rms(a["small_bias"]),small_sd_rms=float(np.sqrt(a["small_var"].mean())),
                   small_rmse=rms(small_err),action_gap_mean=float(a["action_gap"].mean()),
                   raw_target_mean=float(raw_y.mean()),clipped_target_mean=float(clipped.mean()),
                   clip_fraction=float(np.mean(raw_y!=clipped)))
        if direct:
            # Score of the conditional mean continuation. Individual sample roots also fluctuate.
            diff = independent-small_roots.mean(1)[:,None]
            mean_target_zeta = -np.mean(np.where(diff>=0,TAU,1-TAU)*diff,axis=1)
            a["mean_direct_zeta"] = mean_target_zeta
            row.update(mean_direct_zeta_abs=float(np.abs(mean_target_zeta).mean()),
                       mean_direct_zeta_rms=rms(mean_target_zeta))
        if not direct:
            delta = pred-ref
            a.update(value=pred,delta=delta,zeta=zeta,local_prediction=zeta/kappa)
            data_obs = self.data["observations"][self.di]
            data_q = np.asarray(self.q(p["modules_target_critic"],data_obs,self.data["actions"][self.di],"target_critic"))
            u = data_q - np.asarray(self.v(p["modules_value"],data_obs))
            score = np.where(u>=0,TAU,1-TAU)*u
            grouped = np.bincount(self.strata,weights=score)/np.bincount(self.strata)
            a.update(dataset_group_scores=grouped)
            row.update(delta_rms=rms(delta),delta_signed=float(delta.mean()),
                       zeta_abs=float(np.abs(zeta).mean()),zeta_rms=rms(zeta),
                       linear_rmse=rms(delta-zeta/kappa),data_group_score_rms=rms(grouped),
                       data_expectile_loss=float(np.mean(score*u)))
        assert all(np.isfinite(x).all() for x in a.values())
        atomic(directory/'states.npz',a,'npz')
        row.update(meta or {})
        row.update(task=self.task,seed=self.seed,states=len(ref),tau=TAU,gamma=GAMMA,
                   banks=list(BANK_SIZE),state_split='validation, nonterminal next observations',
                   proposal='checkpoint behavior flow',seconds=time.monotonic()-before)
        atomic(directory/'metrics.json',row)
        return row


def archived(task,seed,sources=None):
    first,_,dims = archive(task,seed,'A',800000)
    probe=Probe(task,seed,template(task,seed,first,dims))
    probe.anchor(first['state']['base']['agent']['network']['params']['modules_actor_flow'])
    for step in ((800000,) if GAMMA==.995 else (800000,900000,1000000)):
        for arm in (sources if sources is not None else (('A',) if GAMMA==.995 else ('A','B'))):
            out=ART/'diagnostics'/f'{arm}_{task}_s{seed}'/str(step)
            if (out/'metrics.json').is_file(): continue
            raw,path,_=archive(task,seed,arm,step)
            p=raw['state']['base']['agent']['network']['params']
            row=probe.measure(p,out,cache=(step==800000 and arm=='A'),
                         meta=dict(archive=arm,step=step,checkpoint_sha256=sha(path)))
            print(arm,task,seed,step,row['delta_rms'],row['zeta_rms'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('task',choices=TASKS);ap.add_argument('seed',type=int)
    ap.add_argument('--source',choices=('A','B'))
    args=ap.parse_args(); archived(args.task,args.seed,(args.source,) if args.source else None)
