#!/usr/bin/env bash
# Unattended end-to-end run:  record every task (normal RGB-D) -> train ONE RGB-only and ONE RGB-D policy on the normal data
# of ALL tasks together (a generalist: the instruction says which task) -> offline eval -> closed-loop eval of both models on
# every task under normal AND low_contrast (zero-shot) -> summary per task.
# Two conda envs, activated per stage: the Isaac env records and evaluates in simulation, the training env trains and serves.
# Resumable: every finished stage writes logs/pipeline/<stage>.done and a re-run skips those. Nothing is deleted or redone
# on its own: to redo a stage remove its .done file (and its data / run directory).
#
#   export OMNI_KIT_ACCEPT_EULA=YES                 # your decision: the Omniverse EULA (the script refuses to start without it)
#   tmux new -s pipe                                # then inside tmux (detach: Ctrl-b d, reattach: tmux attach -t pipe)
#   GPU=<n> SCENARIOS="pick_place_camo open_drawer" bash scripts/run_pipeline.sh 2>&1 | tee -a logs/pipeline.log
#   (without tmux:  GPU=<n> SCENARIOS=... bash scripts/run_detached.sh pipeline bash scripts/run_pipeline.sh)
#
# What is trained: ONLY normal-condition data. The low_contrast recordings are a small VALIDATION set (offline diagnostic);
# they never enter training. Low contrast is tested zero-shot in closed loop.
# Settings (environment variables; defaults in brackets):
#   SCENARIOS (required) one or more of pick_place | pick_place_camo | open_drawer | open_drawer_bar | open_drawer_knob | pick_place_wall | pick_largest, space-separated; every task is recorded,
#     the models train on all of them at once. SCENARIO=<one> still works (= a single-task run).
#   RIG [full] full = calibrated 1280x720 frames stored uncropped (wrist depth 7-50 cm, rest invalid), each encoder gets its
#     own letterboxed resize; square = the earlier 640x480 rig cropped to squares. Data: data/<task>_full_* (square: data/<task>_*)
#   GPU (required) the physical GPU for Isaac AND training;  ISAAC_ENV [defmvla-isaac]  TRAIN_ENV [defmvla]
#   PER TASK: WORKERS [4] x EPS [25] = training episodes (100); VAL_WORKERS [2] x VAL_EPS [10] normal validation episodes (20);
#     LC_VAL_EPS [5] per validation worker of low-contrast validation episodes (10, offline diagnostic only);
#   STEPS [10000] per model, checkpoints every SAVE_EVERY [2000]; CK_RULE [last] evaluate the final checkpoint
#     (best = the saved one with the lowest normal validation loss);
#   EXP [generalist_dtok; one task: <task>_dtok; RIG=square: ..._dtok_square] tag of the trained models
#     (a new tag retrains; recordings are reused: their stages are .done);
#   TRAIN_EXTRA [see below] train.py overrides, the same for the RGB and the RGB-D model
#     (TRAIN_EXTRA="" = the plain configs/train_*.yaml recipe)
#   EVAL_EPS [40] closed-loop episodes per (model, task, condition); PORT [6040];  DRY_RUN=1 prints the plan only.
#   Testing ONE variant against an earlier run (its recordings and baselines are reused, nothing of it is redone):
#   MODELS [rgb rgbd] the models to train and evaluate; RGB_EXTRA / RGBD_EXTRA [empty] train.py overrides for that model only;
#   EVAL_CELLS [every task x normal low_contrast] closed-loop cells as task:condition, in this order;
#   BASE_EXP [none] an earlier EXP (same SCENARIOS, recipe and seeds) that the summary compares against, paired by seed.
#   e.g. the heatmap stream on top of the generalist RGB-D model:
#     EXP=generalist_heat MODELS=rgbd RGBD_EXTRA="model.heatmap=true" BASE_EXP=generalist_dtok \
#     EVAL_CELLS="pick_place_camo:low_contrast pick_place_wall:low_contrast ..." SCENARIOS=... GPU=... bash scripts/run_pipeline.sh
# Seeds: train 0.. (worker w: +100000*w), validation 1,000,000.. (low-contrast validation uses the SAME layouts),
# closed-loop eval 2,000,000.. (identical for every model and condition, so the comparisons are paired).
# Arms, left / right split equally everywhere (sim/arms.py): a seed's parity fixes its arm (even = left), so the EVAL_EPS
# consecutive eval seeds split exactly; recording alternates the SAVED episodes per worker (even workers start left, odd
# right; exact with an even WORKERS); training samples both arms of every task equally (data.balance_arms).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"   # this checkout, even if the env has another defmVLA installed

ISAAC_ENV=${ISAAC_ENV:-defmvla-isaac}; TRAIN_ENV=${TRAIN_ENV:-defmvla}; GPU=${GPU:-}
WORKERS=${WORKERS:-4}; EPS=${EPS:-25}; VAL_WORKERS=${VAL_WORKERS:-2}; VAL_EPS=${VAL_EPS:-10}; LC_VAL_EPS=${LC_VAL_EPS:-5}
STEPS=${STEPS:-10000}; SAVE_EVERY=${SAVE_EVERY:-2000}; EVAL_EPS=${EVAL_EPS:-40}; PORT=${PORT:-6040}
read -ra TASKS <<< "${SCENARIOS:-${SCENARIO:-}}"
[ "${#TASKS[@]}" -gt 0 ] || { echo "set SCENARIOS=\"pick_place_camo open_drawer\" (one or more of pick_place pick_place_camo open_drawer open_drawer_bar open_drawer_knob pick_place_wall pick_largest)"; exit 2; }
for t in "${TASKS[@]}"; do case "$t" in pick_place|pick_place_camo|open_drawer|open_drawer_bar|open_drawer_knob|pick_place_wall|pick_largest) ;;
  *) echo "unknown task '$t' (pick_place | pick_place_camo | open_drawer | open_drawer_bar | open_drawer_knob | pick_place_wall | pick_largest)"; exit 2 ;; esac; done
[ "$(printf '%s\n' "${TASKS[@]}" | sort -u | wc -l)" = "${#TASKS[@]}" ] || { echo "a task is listed twice: ${TASKS[*]}"; exit 2; }
BASE=generalist; [ "${#TASKS[@]}" = 1 ] && BASE=${TASKS[0]}
RIG=${RIG:-full}
case "$RIG" in
  full)   EXP=${EXP:-${BASE}_dtok}; RIG_ARGS=(--cameras-yaml sim/cameras_full.yaml --square 0) ;;
  square) EXP=${EXP:-${BASE}_dtok_square}; RIG_ARGS=() ;;
  *) echo "RIG=full|square"; exit 2 ;;
esac                                    # tag of the trained models: runs/${EXP}_{rgb,rgbd}, results/closed_${EXP}_*
export CK_RULE=${CK_RULE:-last}
export MODELS=${MODELS:-rgb rgbd} RGB_EXTRA=${RGB_EXTRA:-} RGBD_EXTRA=${RGBD_EXTRA:-}
read -ra MODEL_LIST <<< "$MODELS"
for m in "${MODEL_LIST[@]}"; do case "$m" in rgb|rgbd) ;; *) echo "MODELS: rgb | rgbd, got '$m'"; exit 2 ;; esac; done
BASE_EXP=${BASE_EXP:-}
if [ -n "${EVAL_CELLS:-}" ]; then read -ra CELLS <<< "$EVAL_CELLS"
else CELLS=(); for t in "${TASKS[@]}"; do CELLS+=("$t:normal" "$t:low_contrast"); done; fi
for c in "${CELLS[@]}"; do
  t=${c%%:*}; cond=${c#*:}
  [[ " ${TASKS[*]} " == *" $t "* ]] || { echo "EVAL_CELLS: task '$t' of '$c' is not in SCENARIOS (${TASKS[*]})"; exit 2; }
  case "$cond" in normal|low_contrast) ;; *) echo "EVAL_CELLS: condition of '$c' must be normal | low_contrast"; exit 2 ;; esac
done
# entry-VLA's recipe (whole action expert, 16-step chunks, 8 executed, arm prompt) + backbone adaptation: the connector
# (image projector) trains fully, rank-16 LoRA on the attention of all 16 VLM layers (depth tokens join before the first one), both at half the lr
TRAIN_EXTRA=${TRAIN_EXTRA-train.mode=expert model.horizon=16 model.n_action_steps=8 data.arm_prompt=true model.vlm_lora_r=16 model.vlm_lora_layers=16 model.vlm_lora_dropout=0.05 train.train_connector=true train.vlm_lr_mult=0.5 train.val_every=1000 train.val_batches=64}
[ "$RIG" = full ] && TRAIN_EXTRA="$TRAIN_EXTRA model.native_resize=true model.depth_mask_invalid=true model.wrist_depth_range=[0.07,0.5]"
dp() { if [ "$RIG" = full ]; then echo "${1}_full"; else echo "$1"; fi; }   # data prefix of a task: data/$(dp task)_{normal_train,...}_w*
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo "set GPU=<number> (nvidia-smi shows which one is free)"; exit 2; }
[ $((EVAL_EPS % 2)) = 0 ] || { echo "EVAL_EPS=$EVAL_EPS: use an even number (half left, half right)"; exit 2; }
for v in WORKERS VAL_WORKERS; do [ $((${!v} % 2)) = 0 ] || echo "note: $v=${!v} is odd, so the recorded arms split off by up to one episode per task"; done
selected() { cat "runs/${EXP}_$1/selected_checkpoint.txt"; }   # written by run_experiment.sh
P=logs/pipeline; mkdir -p "$P" logs results runs data

say() { echo "[$(date '+%F %T')] $*" | tee -a "$P/progress.log"; }

if [ "${DRY_RUN:-0}" != 1 ]; then
  [ "${OMNI_KIT_ACCEPT_EULA:-}" = YES ] || { echo "Set OMNI_KIT_ACCEPT_EULA=YES yourself first (it accepts the NVIDIA Omniverse EULA; this script will not)."; exit 2; }
  CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
  # shellcheck disable=SC1091
  source "$CONDA_BASE/etc/profile.d/conda.sh" || { echo "cannot find conda"; exit 2; }
fi

in_env() { local e=$1; shift; ( conda activate "$e" && "$@" ); }

# stage NAME cmd...  : run unless done; stop the whole pipeline on failure (SOFT=1: carry on)
stage() {
  local name=$1; shift
  if [ -e "$P/$name.done" ]; then say "skip   $name (done)"; return 0; fi
  say "start  $name"
  if [ "${DRY_RUN:-0}" = 1 ]; then say "   would run: $*"; return 0; fi
  if "$@" >> "$P/$name.log" 2>&1; then touch "$P/$name.done"; say "done   $name"
  elif [ "${SOFT:-0}" = 1 ]; then touch "$P/$name.done"; say "failed $name (not fatal, see $P/$name.log)"
  else say "FAILED $name  (see $P/$name.log); fix it and re-run this script, it resumes here"; exit 1; fi
}

roots() { # roots PREFIX N  -> data/PREFIX_w0,data/PREFIX_w1,...
  local out="" w; for ((w = 0; w < $2; w++)); do out+="data/$1_w$w,"; done; echo "${out%,}"; }

all_roots() { # all_roots SPLIT N  -> the roots of that split for every task, comma-separated
  local out="" t; for t in "${TASKS[@]}"; do out+="$(roots "$(dp "$t")_$1" "$2"),"; done; echo "${out%,}"; }

record() { # record STAGE TASK OUT WORKERS EPISODES SEED0 CONDITION
  local d; for d in "data/$3"_w*; do
    [ -e "$d" ] && { echo "$d already exists but stage $1 is not marked done: remove it or 'touch $P/$1.done'"; return 1; }
  done
  DUO_GPU=$GPU in_env "$ISAAC_ENV" bash sim/collect_parallel.sh "data/$3" "$4" "$5" "$6" --condition "$7" --scenario "$2" "${RIG_ARGS[@]}"
}

offline_tasks() { # offline_tasks MODEL : action error per task on its normal AND low-contrast validation episodes
  local m=$1 args=() t w
  for t in "${TASKS[@]}"; do for ((w = 0; w < VAL_WORKERS; w++)); do
    args+=("$t/normal/$w=data/$(dp "$t")_normal_val_w$w" "$t/low_contrast/$w=data/$(dp "$t")_low_contrast_val_w$w")
  done; done
  in_env "$TRAIN_ENV" env HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GPU python scripts/eval_offline.py \
      --checkpoint "runs/${EXP}_$m/$(selected "$m")" --roots "${args[@]}" --out "results/${EXP}_offline_tasks_$m.json"
}

closed_loop() { # closed_loop MODEL : serve it once, roll it out on every task under normal and low_contrast, same seeds
  local m=$1 ck="runs/${EXP}_${1}/$(selected "$1")_deploy" slog="logs/serve_${EXP}_${1}.log" pid t cond rc=0
  [ -d "$ck" ] || { echo "missing $ck"; return 1; }
  ( conda activate "$TRAIN_ENV" && exec env HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GPU python scripts/serve_policy.py \
      --checkpoint "$ck" --port "$PORT" ) > "$slog" 2>&1 &
  pid=$!
  for _ in $(seq 1 180); do grep -q "listening" "$slog" 2>/dev/null && break; kill -0 "$pid" 2>/dev/null || break; sleep 5; done
  grep -q "listening" "$slog" || { echo "policy server did not start, see $slog"; kill "$pid" 2>/dev/null; return 1; }
  # Isaac exits 0 even when it crashes at start-up (seen: "ReferenceTime annotator not registered" while creating the
  # cameras, intermittent), so success = the result JSON exists. Up to 4 attempts per (task, condition); the episodes
  # are seeded, so a retry reproduces exactly what the first attempt would have done.
  for c in "${CELLS[@]}"; do
    t=${c%%:*}; cond=${c#*:}
    local out="results/closed_${EXP}_${m}_${t}_${cond}.json" try
    [ -s "$out" ] && continue
    for try in 1 2 3 4; do
      DUO_GPU=$GPU in_env "$ISAAC_ENV" python sim/eval_closed_loop.py --scenario "$t" --port "$PORT" --episodes "$EVAL_EPS" --seed0 2000000 \
          --condition "$cond" "${RIG_ARGS[@]}" --out "$out"
      [ -s "$out" ] && break
      echo "attempt $try for $m/$t/$cond produced no result file; retrying"; sleep 10
    done
    [ -s "$out" ] || rc=1
  done
  kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
  return $rc
}

summary() { in_env "$TRAIN_ENV" python scripts/pipeline_summary.py "$EXP" "${TASKS[@]}" ${BASE_EXP:+--base "$BASE_EXP"}; }

say "plan: TASKS=${TASKS[*]} EXP=$EXP RIG=$RIG CK_RULE=$CK_RULE extra=[$TRAIN_EXTRA] GPU=$GPU  train=normal only, $((WORKERS * EPS)) episodes per task ($WORKERS workers x $EPS), ${#TASKS[@]} task(s) in ONE model  val=normal $((VAL_WORKERS * VAL_EPS)) + low_contrast $((VAL_WORKERS * LC_VAL_EPS)) per task (diagnostic)  steps=$STEPS (ckpt every $SAVE_EVERY)  models=[${MODEL_LIST[*]}] rgb_extra=[$RGB_EXTRA] rgbd_extra=[$RGBD_EXTRA] base=[${BASE_EXP:-none}]  closed-loop=$EVAL_EPS episodes x {${MODEL_LIST[*]}} x {${CELLS[*]}}"

# 1. record every task (always RGB-D). Normal training + validation; a small low-contrast VALIDATION set (never trained on)
for t in "${TASKS[@]}"; do
  D=$(dp "$t")
  stage "rec_${D}_normal_train"     record "rec_${D}_normal_train"     "$t" "${D}_normal_train"     "$WORKERS"     "$EPS"        0       normal
  stage "rec_${D}_normal_val"       record "rec_${D}_normal_val"       "$t" "${D}_normal_val"       "$VAL_WORKERS" "$VAL_EPS"    1000000 normal
  stage "rec_${D}_low_contrast_val" record "rec_${D}_low_contrast_val" "$t" "${D}_low_contrast_val" "$VAL_WORKERS" "$LC_VAL_EPS" 1000000 low_contrast
  # look-at-the-data artefacts (never fatal)
  SOFT=1 stage "inspect_${D}_normal"       in_env "$TRAIN_ENV" python scripts/inspect_data.py --root "data/${D}_normal_train_w0"     --out "runs/inspect_${D}_normal.png"
  SOFT=1 stage "inspect_${D}_low_contrast" in_env "$TRAIN_ENV" python scripts/inspect_data.py --root "data/${D}_low_contrast_val_w0" --out "runs/inspect_${D}_low_contrast.png"
done

# 2. train ONE RGB-only and ONE RGB-D model on the normal data of all tasks (same seed / recipe), merge, offline eval
stage "train_$EXP" in_env "$TRAIN_ENV" env CUDA_VISIBLE_DEVICES=$GPU bash scripts/run_experiment.sh "$EXP" \
    "$(all_roots normal_train "$WORKERS")" "$(all_roots normal_val "$VAL_WORKERS")" "$STEPS" "train.save_every=$SAVE_EVERY" $TRAIN_EXTRA

# 2b. offline action error per task, normal and low-contrast validation (depth on / off for RGB-D)
for m in "${MODEL_LIST[@]}"; do SOFT=1 stage "offline_tasks_${EXP}_$m" offline_tasks "$m"; done

# 3. closed loop: each model on every task under normal and low_contrast, identical seeds
for m in "${MODEL_LIST[@]}"; do stage "closed_${EXP}_$m" closed_loop "$m"; done

say "ALL DONE"
[ "${DRY_RUN:-0}" = 1 ] || { summary | tee "results/summary_$EXP.txt" results/summary.txt; }
