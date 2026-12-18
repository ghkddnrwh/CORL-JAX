# 다른 서버에서 FEQ 대조군 A·B의 seed 2·3 실행하기

기존 seed 0·1 실험과 같은 학습기와 평가기를 사용한다. OGBench default 10환경 × γ 두 값(0.995, 0.999) × A/B × 학습 seed 2·3 = **80회 학습**이다. 각 run을 1M 업데이트까지 학습하고 800K, 900K, 1M에서 Lean과 MDN actor를 각각 50 episode로 평가한다. 완료 기준은 **학습 80개, 평가 JSON 480개**다.

| 방법 | V의 expectile 회귀에 쓰는 행동 | Q의 bootstrap |
|---|---|---|
| A · Dataset-V | replay의 현재 상태와 짝지어진 데이터 행동 하나를 target Q로 평가 | 학습한 V(s′) |
| B · Flow-V9 | replay의 현재 상태마다 behavior flow에서 행동 9개를 뽑아 target Q로 평가하고 비대칭 제곱 손실을 평균 | 학습한 V(s′) |

B도 replay 상태 수는 A와 같다. 두 방법 모두 기존 width-512 recipe를 그대로 사용한다. Lean은 Flow 후보 9개 중 Q가 가장 높은 행동을 고르고, actor 평가는 같은 학습 run의 MDN을 사용한다. 기존 FEQ나 seed 0·1의 체크포인트를 복사할 필요 없이 새 seed로 시작한다.

## 1. 서버 준비

Linux 서버에서 이 문서와 연구 코드가 포함된 **같은 Git 커밋**을 checkout하고 저장소 루트로 이동한다. 원 서버와 호환되는 NVIDIA 드라이버, CUDA 지원 JAX, MuJoCo/EGL, default 10개 OGBench 데이터셋(또는 최초 다운로드가 가능한 네트워크와 쓰기 가능한 캐시)이 필요하다. 기존 서버의 `ogbench` conda 환경을 복제하면 버전 차이를 줄일 수 있다. 예를 들어 원 서버에서 `conda pack -n ogbench -o ogbench.tar.gz` 한 뒤 호환되는 Linux 서버로 복사하고, 빈 디렉터리에 풀어 `source <환경경로>/bin/activate`, `conda-unpack`을 실행한다. 이미 환경이 있으면 `conda activate ogbench`로 충분하다. 기준 환경은 Python 3.10, JAX 0.4.1, jaxlib 0.4.1+cuda11.cudnn86, Flax 0.6.1, Optax 0.1.3, NumPy 1.23.1, OGBench 1.2.1이다.

환경을 활성화한 Bash에서 다음을 실행한다. 학습기와 평가기를 직접 호출하므로 기존 seed 0·1 로그와 기존 manager는 필요하지 않다.

```bash
cd "$(git rev-parse --show-toplevel)"
export OUT="$PWD/logs/archive/codex/ukjo1/error_propagation/diagnosis/feq_ab_default10_g995_g999_seed23"
mkdir -p "$OUT"
git rev-parse HEAD
python -c "import jax, ogbench; print(jax.devices('gpu'))"
pkg=utils.codex.ukjo1.error_propagation.flow_iql_research
for suffix in g995_v1 v1; do
  for stage in train evaluate; do
    python -m "$pkg.${stage}_feq_learned_v_target_${suffix}" --help >/dev/null || exit 1
  done
done
```

## 2. 실행

다음 블록은 실행기를 **로그 디렉터리**에 작성한다. 세션이 끊겨도 계속 실행하려면 tmux 안에서 실행한다. 각 worker는 지정한 γ 하나를 맡는다. 같은 출력 디렉터리와 γ를 담당하는 worker는 하나만 실행한다.

```bash
cat > "$OUT/run_gamma.sh" <<'BASH'
#!/usr/bin/env bash
set -euo pipefail
g=${1:?995 또는 999}
gpu=${2:?GPU 번호}
case "$g" in 995) suffix=g995_v1;; 999) suffix=v1;; *) exit 2;; esac
cd "$(git rev-parse --show-toplevel)"
out=$(dirname "$(realpath "$0")")
pkg=utils.codex.ukjo1.error_propagation.flow_iql_research
unset JAX_PLATFORMS JAX_PLATFORM_NAME
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 MUJOCO_GL=egl
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
cpus=$(python -c 'import os; print(",".join(map(str,sorted(os.sched_getaffinity(0))[:4])))')
for family in antmaze-large-navigate antmaze-giant-navigate humanoidmaze-medium-navigate humanoidmaze-large-navigate antsoccer-arena-navigate cube-single-play cube-double-play puzzle-3x3-play puzzle-4x4-play scene-play; do
  env_id="${family}-singletask-v0"
  for seed in 2 3; do
    for variant in data flow9; do
      recipe="g${g}_w512_v_${variant}"
      run="$out/$recipe/$env_id/seed_$seed"
      mkdir -p "$run"
      echo "gamma=$g env=$env_id seed=$seed recipe=$recipe"
      CUDA_VISIBLE_DEVICES="$gpu" XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.1 \
        python -m "$pkg.train_feq_learned_v_target_$suffix" --env "$env_id" \
          --recipe "$recipe" --seed "$seed" --steps 1000000 --output "$run" >>"$run/train.log" 2>&1
      test -s "$run/completed.json"
      for step in 800000 900000 1000000; do
        for mode in lean actor; do
          dest="$run/eval/${step}_${mode}.json"
          if [[ ! -s "$dest" ]]; then
            CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
              taskset -c "$cpus" python -m "$pkg.evaluate_feq_learned_v_target_$suffix" \
                --run "$run" --step "$step" --mode "$mode" --episodes 50 --output "$dest" >>"$run/eval.log" 2>&1
          fi
        done
      done
    done
  done
done
BASH
```

GPU 2장(물리 번호 0, 1)이면 아래 두 worker를 동시에 실행한다. 1장이면 두 명령을 각각 `bash "$OUT/run_gamma.sh" 995 0`, `bash "$OUT/run_gamma.sh" 999 0` 순서로 실행한다. 예시는 GPU당 한 worker로 학습 후 CPU 평가를 마치고 다음 학습을 시작한다.

```bash
bash "$OUT/run_gamma.sh" 995 0 >"$OUT/worker995.log" 2>&1 & p995=$!
bash "$OUT/run_gamma.sh" 999 1 >"$OUT/worker999.log" 2>&1 & p999=$!
wait "$p995"; s995=$?
wait "$p999"; s999=$?
echo "worker exits: 995=$s995 999=$s999"
```

중단된 경우 해당 γ 명령을 다시 실행한다. 학습기는 config와 소스 해시를 대조하고 완료 run을 건너뛰며, 부분 학습은 최근 100K 간격의 체크포인트에서 재개한다. 재개·평가 시 저장소의 절대 경로와 소스 버전을 유지한다. 오류는 해당 run의 `train.log` 또는 `eval.log`에서 확인한다.

## 3. 검증 및 집계

아래 블록은 환경·recipe·seed별로 6개 평가가 모두 있는지 검사하고, 배포 방식별 성공률을 퍼센트로 출력한다. 먼저 각 학습 seed 안에서 세 체크포인트를 동일 가중 평균하고, 그다음 seed 2·3의 평균과 표본 표준편차를 계산한다. `summary_seed23.csv`에는 환경·γ·대조군·배포 방식별 80행이 생긴다. 기존 seed 0·1과 합칠 때도 네 seed의 개별 last-3 점수를 사용한다.

```bash
python - <<'PY'
import csv, json, os, statistics as st
from pathlib import Path
from utils.codex.ukjo1.error_propagation.flow_iql_research.default_gamma_pair_n9_v1 import FAMILIES

root = Path(os.environ["OUT"])
rows = []
for g in (995, 999):
    for variant in ("data", "flow9"):
        recipe = f"g{g}_w512_v_{variant}"
        for _, env in FAMILIES:
            for mode in ("lean", "actor"):
                scores = []
                for seed in (2, 3):
                    run = root / recipe / env / f"seed_{seed}"
                    assert (run / "completed.json").is_file(), run
                    points = []
                    for step in (800000, 900000, 1000000):
                        path = run / "eval" / f"{step}_{mode}.json"
                        r = json.loads(path.read_text())
                        assert (r["environment"], r["recipe"], r["training_seed"], r["step"], r["policy_mode"]) == (env, recipe, seed, step, mode), path
                        assert r["n_episodes"] == len(r["episode_successes"]) == 50 and r["first_episode_seed"] == 42, path
                        assert abs(st.mean(r["episode_successes"]) - r["success_rate"]) < 1e-12, path
                        points.append(100 * r["success_rate"])
                    scores.append(st.mean(points))
                rows.append([g / 1000, recipe, env, mode, *scores, st.mean(scores), st.stdev(scores)])
assert len(rows) == 80
with (root / "summary_seed23.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["gamma","recipe","env","mode","seed2_pct","seed3_pct","mean_pct","sample_sd_pp"])
    writer.writerows(rows)
print(root / "summary_seed23.csv")
PY
```
